import numpy as np

class SensorArray:
    """Represents a 2D ultrasound transducer array."""
    def __init__(self, coords, angles_deg=None, geometry_type='arc'):
        self.coords = np.asarray(coords, dtype=np.float64)
        self.angles_deg = angles_deg
        self.geometry_type = geometry_type
        self.n_sensors = self.coords.shape[0]

def generate_sensor_geometry(
    geometry_type='arc',
    radius=0.030,
    arc_deg=270.0,
    n_sensors=64,
    center_deg=0.0,
    line_length=0.030,
    line_center=(0.0, 0.030),
    line_normal=(0.0, -1.0),
    custom_coords=None
):
    """
    Generates 2D Cartesian transducer coordinates for arbitrary PAT geometries.
    """
    if geometry_type in ['arc', 'ring', 'circular']:
        span = float(np.clip(arc_deg, 1.0, 360.0))
        if span >= 360.0:
            angles_deg = np.linspace(0.0, 360.0, n_sensors, endpoint=False)
        else:
            half_span = span / 2.0
            angles_deg = np.linspace(center_deg - half_span, center_deg + half_span, n_sensors, endpoint=True)
        angles_rad = np.deg2rad(angles_deg)
        x = radius * np.cos(angles_rad)
        y = radius * np.sin(angles_rad)
        coords = np.column_stack([x, y])
        return SensorArray(coords, angles_deg, geometry_type='arc')

    elif geometry_type == 'linear':
        norm = np.array(line_normal, dtype=float)
        norm /= np.linalg.norm(norm)
        tangent = np.array([-norm[1], norm[0]])
        s = np.linspace(-line_length / 2.0, line_length / 2.0, n_sensors)
        coords = np.array(line_center) + np.outer(s, tangent)
        return SensorArray(coords, None, geometry_type='linear')

    elif geometry_type == 'custom':
        coords = np.asarray(custom_coords, dtype=float)
        return SensorArray(coords, None, geometry_type='custom')
    else:
        raise ValueError(f"Unsupported geometry_type: '{geometry_type}'")
