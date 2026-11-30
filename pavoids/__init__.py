"""
pavoids: Open-source, system-agnostic toolkit for diagnosing and modeling
non-negativity-induced void artifacts in photoacoustic tomography (PAT/MSOT).
"""

__version__ = "0.1.0"

from .geometry import generate_sensor_geometry, SensorArray
from .forward import build_forward_operator
from .receiver import apply_receiver_chain
from .solvers import reconstruct, kkt_diagnostic_report
from .unmixing import unmix_linear_nnls, compute_so2_metrics
from .diagnostics import audit_reconstructed_frames
