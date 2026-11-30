import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
"""
Example 01: Reproducing Non-Negativity Void Diagnostics and Geometry Sweep.
"""
import numpy as np
import pandas as pd
from pavoids import generate_sensor_geometry, build_forward_operator, reconstruct, kkt_diagnostic_report, compute_so2_metrics
import kwave_voids_starter as starter

def run():
    print("--- Running pavoids simulation benchmark ---")
    m = 16
    m2 = m * m
    labels = starter.basis_labels(96, m)
    p0, _, tumor, core = starter.phantom(96, contrast=0.02)
    x_true = np.array([p0[labels == k].mean(axis=0) for k in range(m2)])
    roi_mask, core_mask, true_so2 = starter.truth_on_basis(m)

    # 1. Generate standard 270 MSOT array (64 sensors)
    msot_array = generate_sensor_geometry(geometry_type='arc', arc_deg=270, n_sensors=64)
    A, _ = build_forward_operator(msot_array, grid_size=m)

    # 2. Simulate 6-sensor sub-sampled noisy acquisition
    idx_6 = np.linspace(0, 63, 6).astype(int)
    A_6 = A.reshape(64, -1, m2)[idx_6].reshape(-1, m2)

    y_clean = A_6 @ x_true[:, 0]
    noise = 0.10 * np.std(y_clean) * np.random.randn(len(y_clean))
    y_meas = y_clean + noise

    # 3. Invert via NNLS
    x_nnls, R, QtY = reconstruct(A_6, y_meas, method='nnls')

    # 4. KKT Diagnostic Audit
    rep = kkt_diagnostic_report(R, QtY, x_nnls, masks={'core': core_mask, 'tumor': roi_mask})
    print(f"Tumor zeros: {rep['tumor_zero']} | Core zeros: {rep['core_zero']} (Strictly active: {rep['core_zero_active']})")
    print(f"KKT violations: {rep['n_violations']} (should be 0)")

if __name__ == '__main__':
    run()
