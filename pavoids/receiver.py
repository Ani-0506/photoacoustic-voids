import numpy as np

def apply_receiver_chain(
    rf_data,
    analog_gain_db=20.0,
    v_max=1.0,
    adc_bits=14,
    thermal_noise_sd=0.002,
    tgc_alpha=0.0,
    c=1500.0,
    dt=5e-8,
    seed=None
):
    """
    Simulates analog frontend gain, thermal pre-ADC noise, rail clipping, and ADC quantization.
    """
    rng = np.random.default_rng(seed)
    data = np.asarray(rf_data, dtype=np.float64)

    # 1. Analog gain
    linear_gain = 10.0 ** (analog_gain_db / 20.0)
    sig_amplified = data * linear_gain

    # 2. Time-Gain Compensation (TGC)
    if tgc_alpha > 0.0:
        n_samples = data.shape[-1]
        t = np.arange(n_samples) * dt
        depth = (c * t) / 2.0
        sig_amplified = sig_amplified * np.exp(tgc_alpha * depth)

    # 3. Pre-ADC Thermal Noise
    if thermal_noise_sd > 0.0:
        sig_amplified = sig_amplified + rng.normal(0.0, thermal_noise_sd, size=sig_amplified.shape)

    # 4. Rail clipping
    sig_clipped = np.clip(sig_amplified, -v_max, v_max)

    # 5. ADC Quantization
    if adc_bits is not None and adc_bits > 0:
        n_levels = 2 ** adc_bits
        q_step = (2.0 * v_max) / n_levels
        quantized = np.round(sig_clipped / q_step) * q_step
    else:
        quantized = sig_clipped

    # 6. Revert gain scaling to return input-calibrated pressure
    return quantized / linear_gain
