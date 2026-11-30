import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr

def _clustered(mask2d, min_size=4):
    lab, n = ndi.label(mask2d)
    if n == 0: return np.nan
    sizes = ndi.sum(mask2d, lab, index=np.arange(1, n + 1))
    return float(sizes[sizes >= min_size].sum() / mask2d.sum())

def audit_reconstructed_frames(stack, roi, background=None, void_tol=0.0, n_null=100, seed=0):
    """
    Audits a time-series stack of reconstructed frames (Frames, H, W) for temporal flicker and voids.
    """
    stack = np.asarray(stack, float); roi = np.asarray(roi, bool)
    nf = stack.shape[0]
    void = stack <= void_tol
    p_void = void.mean(axis=0)
    mean_img = stack.mean(axis=0)
    in_roi_p = p_void[roi]

    out = {
        "n_frames": nf,
        "exact_zero_fraction_all": float((stack == 0).mean()),
        "void_fraction_roi_mean": float(void[:, roi].mean()),
        "pixels_ever_void": int((in_roi_p > 0).sum()),
        "pixels_always_void": int((in_roi_p == 1).sum()),
        "flicker_index": float(((in_roi_p > 0) & (in_roi_p < 1)).sum() / max((in_roi_p > 0).sum(), 1))
    }
    if (in_roi_p == 0).all():
        out["note"] = "No void pixels in ROI."
        return out, p_void, mean_img

    rho = spearmanr(p_void[roi], mean_img[roi])
    out["spearman_Pvoid_vs_mean_intensity"] = float(rho.statistic)
    out["spearman_p"] = float(rho.pvalue)
    return out, p_void, mean_img
