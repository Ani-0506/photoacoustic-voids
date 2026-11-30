import numpy as np

# Extinction coefficients (750, 850 nm) for [HbO2, Hb]
E = np.array([[518., 1405.24], [1058., 691.32]]) / 1000.

def unmix_linear_nnls(p_wavelengths):
    """
    Solves 2-variable non-negative spectral unmixing: p = E @ c.
    p_wavelengths: (N_pixels, 2)
    """
    p = np.asarray(p_wavelengths, float)
    uncon = np.linalg.solve(E, p.T).T
    candidates = np.zeros((len(p), 4, 2))
    candidates[:, 0] = np.maximum(uncon, 0)
    for j in range(2):
        candidates[:, j + 1, j] = np.maximum(p @ E[:, j] / np.dot(E[:, j], E[:, j]), 0)
    err = np.sum((candidates @ E.T - p[:, None, :]) ** 2, axis=2)
    return candidates[np.arange(len(p)), np.argmin(err, axis=1)]

def compute_so2_metrics(x_wavelengths, roi_mask, truth_so2, cutoff=0.02):
    """
    Computes valid HbT coverage, sO2 bias, and RMSE against true sO2.
    """
    chrom = unmix_linear_nnls(x_wavelengths)
    hbt = chrom.sum(axis=1)
    valid = (hbt > cutoff) & np.isfinite(hbt)
    so2 = np.full(len(hbt), np.nan)
    so2[valid] = chrom[valid, 0] / hbt[valid]

    keep = np.asarray(roi_mask, bool) & valid
    if not keep.any():
        return dict(coverage=0.0, bias_pp=np.nan, rmse_pp=np.nan)

    err = 100.0 * (so2[keep] - truth_so2[keep])
    return dict(
        coverage=float(keep.sum() / roi_mask.sum()),
        bias_pp=float(err.mean()),
        rmse_pp=float(np.sqrt(np.mean(err ** 2)))
    )
