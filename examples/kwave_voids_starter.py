"""Small k-Wave PAT validation scaffold. See accompanying README before use."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.signal import butter, sosfilt

# Rows: 750, 850 nm. Columns: HbO2, Hb. Common scaling cancels in SO2.
# Prahl: https://omlc.org/spectra/hemoglobin/summary.html
E = np.array([[518., 1405.24], [1058., 691.32]]) / 1000.
LENGTH = .024
WIDTH = .012
C0 = 1500.
DT = 50e-9
NT = 401


def coords(n):
    a = (np.arange(n) - n // 2) * LENGTH / n
    return np.meshgrid(a, a, indexing='ij')


def phantom(n, contrast=.3):
    x, y = coords(n)
    r = np.hypot(x, y)
    tumor = r < .0045
    core = r < .0035
    hb = np.zeros_like(x)
    hb[tumor] = 1.
    hb[core] = contrast
    vessel = (abs(x - .005) < .0005) & (abs(y) < .005)
    hb[vessel] = .8
    so2 = np.full_like(x, .70)
    so2[core] = .45
    so2[vessel] = .85
    chrom = np.stack([hb * so2, hb * (1-so2)], axis=-1)
    p0 = chrom @ E.T
    return p0, chrom, tumor, core


def sensor_layout(n, count=64):
    # Assign angular labels explicitly, then convert k-Wave C-order rows back.
    theta = np.arange(count) * 2*np.pi/count
    ij = np.rint(np.column_stack([np.cos(theta), np.sin(theta)])
                 * .009 / (LENGTH/n)).astype(int) + n//2
    flat = np.ravel_multi_index(ij.T, (n,n))
    if len(np.unique(flat)) != count:
        raise ValueError('Duplicate sensors: increase grid resolution or reduce count')
    mask = np.zeros((n,n), bool)
    mask[ij[:,0], ij[:,1]] = True
    order = np.searchsorted(np.flatnonzero(mask.ravel(order='C')), flat)
    return mask, order, ij


def simulate(p0, c, device):
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    n = p0.shape[0]
    grid = kWaveGrid([n,n], [LENGTH/n]*2)
    grid.setTime(NT, DT)
    medium = kWaveMedium(sound_speed=c, density=1000.)
    source = kSource()
    source.p0 = p0
    mask, order, _ = sensor_layout(n)
    sensor = kSensor(mask=mask)
    result = kspaceFirstOrder(grid, medium, source, sensor,
                             backend='python', device=device,
                             pml_inside=False, pml_size=12,
                             smooth_p0=False, quiet=True)
    p = np.asarray(result['p'])
    if p.shape != (64, NT):
        raise RuntimeError(f'Unexpected pressure shape {p.shape}; check API/order')
    return p[order]


def basis_labels(n, m):
    x,y = coords(n)
    i = np.floor((x + WIDTH/2) / WIDTH * m).astype(int)
    j = np.floor((y + WIDTH/2) / WIDTH * m).astype(int)
    valid = (i>=0)&(i<m)&(j>=0)&(j<m)
    labels = np.full((n,n), -1)
    labels[valid] = i[valid]*m+j[valid]
    return labels


def difference_matrix(m):
    rows=[]
    for i in range(m):
        for j in range(m):
            for di,dj in [(1,0),(0,1)]:
                if i+di<m and j+dj<m:
                    row=np.zeros(m*m)
                    row[i*m+j]=-1
                    row[(i+di)*m+j+dj]=1
                    rows.append(row)
    return np.array(rows)


def bandwidth(z):
    # Illustrative causal bandpass, NOT a measured detector impulse response.
    sos=butter(3, [0.08e6, 0.6e6], btype='bandpass', fs=1/DT, output='sos')
    return sosfilt(sos, z, axis=1)


def build_operator(args):
    key=f'A_v1_n64_m{args.m}_nt{NT}_dt{DT}.npy'
    path=args.cache/key
    if path.exists():
        return np.load(path)
    labels=basis_labels(64,args.m)
    columns=[]
    for k in range(args.m**2):
        print(f'operator column {k+1}/{args.m**2}', flush=True)
        columns.append(simulate((labels==k).astype(float), C0, args.device))
    A=np.stack(columns, axis=-1)
    np.save(path,A)
    return A


def clean_data(args, contrast, speed):
    path=args.cache/f'y_v1_n96_core{contrast}_c{speed}.npy'
    if path.exists():
        return np.load(path)
    p0,*_=phantom(96,contrast)
    y=np.stack([simulate(p0[...,w],speed,args.device) for w in range(2)],axis=-1)
    np.save(path,y)
    return y


def truth_on_basis(m):
    _,chrom,tumor,core=phantom(96)
    labels=basis_labels(96,m)
    truth=np.array([chrom[labels==k].mean(axis=0) for k in range(m*m)])
    # Require >=90% tumor/core occupancy to avoid boundary mixing in ROI metrics.
    roi=np.array([tumor[labels==k].mean()>=.9 for k in range(m*m)])
    core_roi=np.array([core[labels==k].mean()>=.9 for k in range(m*m)])
    so=np.divide(truth[:,0],truth.sum(axis=1),out=np.full(m*m,np.nan),where=truth.sum(axis=1)>0)
    if not roi.any() or not core_roi.any():
        raise ValueError('ROI empty; increase m')
    return roi,core_roi,so


def unmix_nnls_2d(p):
    # Exact two-variable NNLS via interior and the two boundary candidates.
    uncon=np.linalg.solve(E,p.T).T
    candidates=np.zeros((len(p),4,2))
    candidates[:,0]=np.maximum(uncon,0)
    for j in range(2):
        candidates[:,j+1,j]=np.maximum(p@E[:,j]/np.dot(E[:,j],E[:,j]),0)
    err=np.sum((candidates@E.T-p[:,None,:])**2,axis=2)
    return candidates[np.arange(len(p)),np.argmin(err,axis=1)]


def metrics(x,roi,core,true_so,threshold):
    chrom=unmix_nnls_2d(x)
    total=chrom.sum(axis=1)
    valid=(total>threshold)&np.isfinite(total)
    so=np.divide(chrom[:,0],total,out=np.full(len(total),np.nan),where=valid)
    d={}
    for name,mask in [('tumor',roi),('core',core)]:
        good=mask&valid
        for w in range(2):
            d[f'{name}_void_exact_{750+100*w}']=np.mean(x[mask,w]==0)
            d[f'{name}_void_tol_{750+100*w}']=np.mean(x[mask,w]<=1e-6)
        d[f'{name}_coverage']=np.mean(valid[mask])
        d[f'{name}_so2_bias_pp']=100*np.mean(so[good]-true_so[good]) if good.any() else np.nan
        d[f'{name}_so2_rmse_pp']=100*np.sqrt(np.mean((so[good]-true_so[good])**2)) if good.any() else np.nan
        d[f'{name}_selection_shift_pp']=100*(np.mean(true_so[good])-np.mean(true_so[mask])) if good.any() else np.nan
    return d


def run(args):
    args.cache.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    A=build_operator(args)
    D=difference_matrix(args.m)
    roi,core,true_so=truth_on_basis(args.m)
    # One-factor-at-a-time deviations from baseline. Count subsets are nested.
    cases=[('baseline',.3,1500.,64,.02,False),
           ('no_noise',.3,1500.,64,0.,False),
           ('noise_5pct',.3,1500.,64,.05,False),
           ('sensors_32',.3,1500.,32,.02,False),
           ('dim_core',.1,1500.,64,.02,False),
           ('bandwidth_unmodeled',.3,1500.,64,.02,True),
           ('bandwidth_modeled',.3,1500.,64,.02,True),
           ('speed_mismatch',.3,1530.,64,.02,False)]
    # Fixed noise standard deviation across all ablations and wavelengths.
    reference=clean_data(args,.3,1500.)
    rms=np.sqrt(np.mean(reference**2))
    rows=[]
    for name,contrast,speed,count,noise,filtered in cases:
        yclean=clean_data(args,contrast,speed)
        if filtered:
            yclean=bandwidth(yclean)
        select=np.arange(0,64,64//count)
        operator=bandwidth(A) if name=='bandwidth_modeled' else A
        mat=operator[select].reshape(-1,args.m**2)
        # Common scalar, NOT per-wavelength or per-column normalization.
        scale=np.linalg.norm(mat,'fro')/np.sqrt(args.m**2)
        B=mat/scale
        for seed in range(args.seeds):
            rng=np.random.default_rng(1000+seed)
            noisy=yclean+noise*rms*rng.standard_normal(yclean.shape)
            Y=noisy[select].reshape(-1,2)/scale
            for alpha in args.alphas:
                aug=np.vstack([B,np.sqrt(alpha)*D]) if alpha else B
                estimates=[]; statuses=[]; optimalities=[]
                for w in range(2):
                    rhs=np.r_[Y[:,w],np.zeros(len(D))] if alpha else Y[:,w]
                    fit=lsq_linear(aug,rhs,bounds=(0,np.inf),method='bvls',tol=1e-9,max_iter=2000)
                    if not fit.success:
                        raise RuntimeError(f'Non-converged solve: {name}, seed={seed}, alpha={alpha}: {fit.message}')
                    estimates.append(fit.x)
                    statuses.append(fit.status)
                    optimalities.append(fit.optimality)
                x=np.stack(estimates,axis=1)
                row=dict(case=name,seed=seed,alpha=alpha,noise_std=noise*rms,
                         min_solver_status=min(statuses),max_optimality=max(optimalities))
                row.update(metrics(x,roi,core,true_so,args.hb_threshold))
                rows.append(row)
                np.savez_compressed(args.out/f'{name}_seed{seed}_alpha{alpha:g}.npz',
                                    x=x,roi=roi,core=core,true_so2=true_so)
    df=pd.DataFrame(rows)
    df.to_csv(args.out/'trials.csv',index=False)
    values=[c for c in df if c.startswith(('tumor_','core_'))]
    df.groupby(['case','alpha'])[values].agg(['mean','std','count']).to_csv(args.out/'summary.csv')
    metadata=vars(args).copy()
    metadata={k:str(v) if isinstance(v,Path) else v for k,v in metadata.items()}
    metadata.update(E=E.tolist(),dt=DT,nt=NT,domain_m=LENGTH,reconstruction_width_m=WIDTH,
                    fine_n=96,operator_n=64,noise_reference_rms=float(rms))
    (args.out/'settings.json').write_text(json.dumps(metadata,indent=2))


def self_test():
    rng=np.random.default_rng(5)
    chrom=rng.uniform(.1,1,(20,2))
    np.testing.assert_allclose(unmix_nnls_2d(chrom@E.T),chrom,atol=1e-12)
    for n in (64,96):
        mask,order,ij=sensor_layout(n)
        assert len(order)==64 and mask.sum()==64
    assert difference_matrix(8).shape==(112,64)
    roi,core,s=truth_on_basis(8)
    assert np.isfinite(s[roi]).all()
    print('Algebra, sensor indexing, and ROI tests passed. k-Wave execution NOT tested.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--m',type=int,default=8)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=[0.,.01,.1])
    p.add_argument('--hb-threshold',type=float,default=.02)
    p.add_argument('--device',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--cache',type=Path,default=Path('kwave_cache'))
    p.add_argument('--out',type=Path,default=Path('kwave_results'))
    args=p.parse_args()
    if args.self_test: self_test()
    else: run(args)
