import numpy as np

def build_forward_operator(sensor_array, grid_size=16, fov=0.012, c=1500.0, dt=5e-8, n_time=401, f0=1.5e6):
    """
    Builds discrete acoustic Green's function forward operator matrix A (y = A @ x).
    """
    m = grid_size
    m2 = m * m
    sensor_coords = sensor_array.coords
    n_sensors = sensor_coords.shape[0]

    # Pixel grid centers
    x_1d = (np.arange(m) - (m - 1) / 2.0) * (fov / m)
    xx, yy = np.meshgrid(x_1d, x_1d, indexing='ij')
    pixel_coords = np.column_stack([xx.ravel(), yy.ravel()])

    # Distances & arrival times
    diff = sensor_coords[:, np.newaxis, :] - pixel_coords[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    t_arrival = dist / c
    t_vec = np.arange(n_time) * dt

    sigma = 1.0 / (2.0 * np.pi * f0)
    A = np.zeros((n_sensors, n_time, m2), dtype=np.float32)

    for s in range(n_sensors):
        for p in range(m2):
            tau = t_vec - t_arrival[s, p]
            wave = - (tau / (sigma**3 * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (tau / sigma)**2)
            A[s, :, p] = wave / np.sqrt(dist[s, p])

    norm_factor = np.linalg.norm(A) / np.sqrt(n_sensors * n_time)
    A /= norm_factor
    return A.reshape(n_sensors * n_time, m2), (xx, yy)
