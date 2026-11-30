# pavoids: Photoacoustic Non-Negativity Void Diagnostics

An open-source, system-agnostic Python package for analyzing, diagnosing, and modeling non-negativity-induced void artifacts in photoacoustic tomography (PAT/MSOT) reconstructions and their impact on functional oximetry ($sO_2$).

## Core Capabilities
- **System-Agnostic Geometries:** Configurable sensor layouts (full $360^\circ$ ring, $270^\circ$ standard MSOT, $180^\circ$ hemispherical, limited-view arcs down to $90^\circ$, and linear probes) with arbitrary element density.
- **Hardware Receiver Modeling:** Front-end analog pre-amplification gain (dB), thermal pre-ADC noise, rail clipping, and ADC bit-depth quantization (10–16 bit).
- **Kuhn-Tucker Optimality Auditing:** Diagnostic verification separating unconstrained negative clipping from active constrained redistribution.
- **Learned Inversion Diagnostics:** Testing deep neural network (DeepMB-style) models for void suppression and training-prior hallucination against raw RF data consistency.
- **In Vivo Time-Series Frame Auditing:** Analyzing real repeated-frame acquisitions for temporal flicker and signal-dependent dropout.

## Installation
```bash
git clone https://github.com/<your-username>/photoacoustic-voids.git
cd photoacoustic-voids
pip install -e .
```

## Quickstart
```python
from pavoids import generate_sensor_geometry, build_forward_operator, reconstruct, kkt_diagnostic_report

# 1. Define geometry
array = generate_sensor_geometry(geometry_type='arc', arc_deg=270, n_sensors=64)
A, _ = build_forward_operator(array, grid_size=16)

# 2. Invert sinogram with non-negative least squares
x_rec, R, QtY = reconstruct(A, sinogram, method='nnls')

# 3. Audit active KKT constraints
report = kkt_diagnostic_report(R, QtY, x_rec)
print("Active zero constraints:", report['n_zero_strictly_active'])
```
