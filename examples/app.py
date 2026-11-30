"""
Interactive Photoacoustic Void Explorer & Temporal Flicker App
Run with: streamlit run examples/app.py
"""
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pavoids import generate_sensor_geometry, build_forward_operator, reconstruct, kkt_diagnostic_report
from pavoids.receiver import apply_receiver_chain
import kwave_voids_starter as starter

st.set_page_config(page_title="PA-Voids Explorer", layout="wide")
st.title("🔬 Photoacoustic Non-Negativity Void Explorer")
st.markdown("Explore how **limited-view geometry**, **sensor sparsity**, and **receiver noise** induce active-constraint void pixels in MSOT.")

# Sidebar Controls
st.sidebar.header("Transducer & Physics Parameters")
arc_deg = st.sidebar.slider("Transducer Arc Coverage (degrees)", min_value=90, max_value=360, value=270, step=15)
n_sensors = st.sidebar.select_slider("Active Elements", options=[6, 8, 16, 24, 32, 48, 64], value=16)
noise_pct = st.sidebar.slider("Acoustic Noise (%)", min_value=0, max_value=30, value=10, step=1)
contrast = st.sidebar.slider("Core-to-Rim Contrast", min_value=0.01, max_value=0.50, value=0.02, step=0.01)

# Generate Phantom & Operator
m = 16; m2 = m * m
labels = starter.basis_labels(96, m)
p0, _, tumor_mask, core_mask = starter.phantom(96, contrast=contrast)
x_true = np.array([p0[labels == k].mean(axis=0) for k in range(m2)])[:, 0]
tumor_mask, core_mask, _ = starter.truth_on_basis(m)

array = generate_sensor_geometry(geometry_type='arc', arc_deg=arc_deg, n_sensors=n_sensors)
A, _ = build_forward_operator(array, grid_size=m)

# Single-pulse Reconstruction
y_clean = A @ x_true
noise = (noise_pct / 100.0) * np.std(y_clean) * np.random.randn(len(y_clean))
y_meas = apply_receiver_chain(y_clean + noise, analog_gain_db=20.0, adc_bits=14)

x_nnls, R, QtY = reconstruct(A, y_meas, method='nnls')
x_bp, _, _ = reconstruct(A, y_meas, method='bp')
rep = kkt_diagnostic_report(R, QtY, x_nnls, masks={'core': core_mask, 'tumor': tumor_mask})

# Display Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Active Core Voids", f"{rep['core_zero_active']} / {core_mask.sum()}")
col2.metric("Total Tumor Voids", f"{rep['tumor_zero']}")
col3.metric("Array Condition (κ)", f"{np.linalg.cond(R):.1f}")
col4.metric("KKT Violations", f"{rep['n_violations']}")

# Plot Static Comparison
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].imshow(x_true.reshape(m, m).T, origin='lower', cmap='inferno')
ax[0].contour(core_mask.reshape(m, m).T, levels=[0.5], colors='cyan')
ax[0].set_title("Ground Truth Absorption")

ax[1].imshow(x_bp.reshape(m, m).T, origin='lower', cmap='inferno')
ax[1].contour(core_mask.reshape(m, m).T, levels=[0.5], colors='cyan')
ax[1].set_title("Analytical Back-Projection (BP)")

ax[2].imshow(x_nnls.reshape(m, m).T, origin='lower', cmap='inferno')
ax[2].contour(core_mask.reshape(m, m).T, levels=[0.5], colors='cyan')
ax[2].set_title("Non-Negative Model-Based (NNLS)")
st.pyplot(fig)

# Temporal Flicker Video Generator
st.subheader("🎥 Temporal Pulse-Train Flicker")
if st.button("Simulate 20-Pulse Video"):
    with st.spinner("Simulating consecutive laser pulses..."):
        frames = []
        for s in range(20):
            n_s = (noise_pct / 100.0) * np.std(y_clean) * np.random.default_rng(s).standard_normal(len(y_clean))
            rec, _, _ = reconstruct(A, y_clean + n_s, method='nnls')
            frames.append((rec <= 1e-6).reshape(m, m).T)
        
        gif_fig, gif_ax = plt.subplots(figsize=(5, 5))
        im = gif_ax.imshow(frames[0], origin='lower', cmap='binary', vmin=0, vmax=1)
        gif_ax.contour(core_mask.reshape(m, m).T, levels=[0.5], colors='cyan')
        gif_ax.axis('off')
        
        def upd(i):
            im.set_data(frames[i])
            gif_ax.set_title(f"Active Zeros (Laser Pulse {i+1}/20)")
            return [im]
        
        anim = FuncAnimation(gif_fig, upd, frames=20, interval=250)
        anim.save("flicker.gif", writer=PillowWriter(fps=4))
        st.image("flicker.gif", caption="Temporal Void Flicker Across Laser Pulses")
