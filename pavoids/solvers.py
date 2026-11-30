import numpy as np
from scipy.optimize import nnls

def reconstruct(A_operator, sinogram, method='nnls'):
    """
    Inverts sinogram y using the acoustic operator A.
    """
    m2 = A_operator.shape[1]
    scale = np.linalg.norm(A_operator, 'fro') / np.sqrt(m2)
    B = A_operator / scale
    Y = sinogram / scale

    Q, R = np.linalg.qr(B)
    QtY = Q.T @ Y

    if method == 'nnls':
        x_rec = np.zeros(m2)
        x_rec, _ = nnls(R, QtY, maxiter=50 * m2)
        return x_rec, R, QtY
    elif method == 'bp':
        # Adjoint back-projection
        return B.T @ Y, R, QtY
    elif method == 'lstsq':
        x_ls, _, _, _ = np.linalg.lstsq(R, QtY, rcond=None)
        return x_ls, R, QtY
    else:
        raise ValueError(f"Unknown method: {method}")

def kkt_diagnostic_report(R, QtY, x, masks=None, rel_tol=1e-8):
    """
    Kuhn-Tucker optimality diagnostics on NNLS solution x.
    """
    g = R.T @ (R @ x - QtY)
    tol = rel_tol * np.linalg.norm(R.T @ QtY, np.inf)
    zero = x <= 1e-9
    pos = ~zero

    out = {
        "n_zero_total": int(zero.sum()),
        "n_zero_strictly_active": int((zero & (g > tol)).sum()),
        "n_violations": int((zero & (g < -tol)).sum() + (pos & (np.abs(g) > tol)).sum()),
        "max_gradient_pos": float(np.abs(g[pos]).max()) if pos.any() else 0.0,
    }
    x_ls, _, _, _ = np.linalg.lstsq(R, QtY, rcond=None)
    for name, mask in (masks or {}).items():
        m_arr = np.asarray(mask, bool)
        out[f"{name}_zero"] = int((zero & m_arr).sum())
        out[f"{name}_zero_active"] = int((zero & m_arr & (g > tol)).sum())
        out[f"{name}_ls_neg_and_zero"] = int((zero & m_arr & (x_ls < 0)).sum())
    return out
