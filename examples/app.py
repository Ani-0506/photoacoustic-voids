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
st.title("Photoacoustic Non-Negativity Void Explorer :D")
st.markdown("Explore how **limited-view geometry**, **sensor sparsity**, and **receiver noise** induce active-constraint void pixels in MSOT.")
with st.expander("heyy, you're new here? let's start with the basics", expanded=False):
    st.markdown("""
### 1. What is photoacoustic imaging (MSOT)?
A short laser pulse hits tissue. Blood absorbs the light, warms up very slightly,
and expands, which makes a tiny ultrasound wave. Detectors around the body
record these sound waves, and a computer **reconstructs** an image of where the
light was absorbed. Because oxygenated and deoxygenated blood absorb different
colours of light, images at several wavelengths give an estimate of
**oxygen saturation (SO₂)**, which is useful in tumours.

### 2. What is reconstruction?
The detectors record sound, not a picture. Reconstruction is the maths that turns
the recorded signals back into an image. It is an "inverse problem":
we know the result (signals) and want to find the cause (absorption map).

### 3. Why can pixels become exactly zero?
Absorption cannot be negative, so some reconstruction methods force every pixel
to be ≥ 0. This is called a **non-negativity constraint**.
When the data are noisy or incomplete, the best-fitting answer for some pixels
would be *below zero*. The constraint stops them at **exactly 0**.
These are the **"void" pixels** (black squares in the NNLS panel).
A void means "the algorithm ran into the wall", not "there is no blood here".

### 4. Why might voids matter for oxygenation?
SO₂ is calculated from a *ratio* of absorption at different wavelengths.
If a pixel is forced to 0 at one wavelength, the ratio can be wrong
or undefined, which can bias the oxygenation estimate.
""")

with st.expander("Glossary of the terms on this page"):
    st.markdown("""
- **Back-projection (BP):** a simple, fast reconstruction. It can give negative values and a noisy, streaky image.
- **NNLS (non-negative least squares):** a model-based reconstruction that finds the best fit *while forbidding negative values*.
- **Transducer arc:** how much of a circle around the body the detectors cover. A smaller arc means a "limited view", so some directions are never recorded.
- **Active elements:** the number of detectors. Fewer detectors means less data.
- **Noise (%):** random error added to the signals, as a percentage of their typical size.
- **Core-to-rim contrast:** how different the tumour core's absorption is from the rim. Low contrast makes the core harder to see.
- **Core:** the central region of the simulated tumour. Your ROI.
- **Active constraint:** a pixel held at exactly 0 because the non-negativity rule is pushing on it.
- **KKT conditions:** (Karush–Kuhn–Tucker) a mathematical checklist that a constrained solution must pass to count as truly optimal. In plain terms: *every pixel at zero should be zero because the data wanted it lower, and every other pixel should be at its best-fit value*.
- **KKT violations:** how many pixels fail that checklist. **0 means the solver did its job correctly.** It does *not* mean the image is right.
- **Array condition (κ):** a number describing how sensitive the reconstruction is to noise. Large values (hundreds or more) mean small errors in the data can cause big changes in the image.
""")

with st.expander("🔎 How to read the four numbers and three images"):
    st.markdown("""
- **Active Core Voids:** void pixels inside the tumour core, out of all core pixels.
- **Total Tumor Voids:** void pixels anywhere in the tumour region.
- **Array Condition (κ):** higher means a less stable setup.
- **KKT Violations:** should be 0 if the solver converged.
- **Ground truth:** the true simulated absorption map.
- **BP:** the simple reconstruction. Look for negative or noisy regions.
- **NNLS:** the non-negative reconstruction. Black pixels are voids.

**Try this:** set elements to 6 and arc to 90°, then slowly increase them.
Watch the void count and κ change.
""")

st.caption("Educational simulation on a small 16×16 grid. Not validated on real MSOT data. Not for clinical use.")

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
