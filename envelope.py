from __future__ import annotations

from typing import Any

import numpy as np


NS_PER_S = 1e9


def hz_to_rad_per_ns(freq_hz: float) -> float:
    return 2.0 * np.pi * freq_hz / NS_PER_S


def sample_period_ns(awg_sample_rate_hz: float) -> float:
    if awg_sample_rate_hz <= 0.0:
        raise ValueError("awg_sample_rate_hz must be positive.")
    return NS_PER_S / awg_sample_rate_hz


def sampled_time_axis_ns(
    duration_ns: float,
    awg_sample_rate_hz: float,
) -> tuple[np.ndarray, float]:
    if duration_ns <= 0.0:
        raise ValueError("duration_ns must be positive.")
    tau_ns = sample_period_ns(awg_sample_rate_hz)
    num_samples = max(1, int(round(duration_ns / tau_ns)))
    time_ns = np.arange(num_samples, dtype=np.float64) * tau_ns
    return time_ns, tau_ns


def _build_envelope_result(
    time_ns: np.ndarray,
    tau_ns: float,
    duration_ns: float,
    awg_sample_rate_hz: float,
    values: np.ndarray,
) -> dict[str, Any]:
    return {
        "time_ns": time_ns,
        "tau_ns": tau_ns,
        "duration_ns": duration_ns,
        "awg_sample_rate_hz": awg_sample_rate_hz,
        "values": values.astype(np.float64),
    }


def _gaussian_kernel(sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0.0:
        return np.asarray([1.0], dtype=np.float64)
    radius = max(1, int(np.ceil(4.0 * sigma_samples)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_samples) ** 2)
    kernel /= kernel.sum()
    return kernel


def _smooth_signal(values: np.ndarray, tau_ns: float, smooth_sigma_ns: float) -> np.ndarray:
    if smooth_sigma_ns <= 0.0:
        return np.asarray(values, dtype=np.float64).copy()
    sigma_samples = smooth_sigma_ns / tau_ns
    kernel = _gaussian_kernel(sigma_samples)
    return np.convolve(np.asarray(values, dtype=np.float64), kernel, mode="same")


def gaussian_envelope(
    duration_ns: float,
    amplitude: float,
    sigma_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    center_ns: float | None = None,
) -> dict[str, Any]:
    if sigma_ns <= 0.0:
        raise ValueError("sigma_ns must be positive.")

    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    if center_ns is None:
        center_ns = 0.5 * (time_ns[0] + time_ns[-1])

    values = amplitude * np.exp(-0.5 * ((time_ns - center_ns) / sigma_ns) ** 2)
    return _build_envelope_result(time_ns, tau_ns, duration_ns, awg_sample_rate_hz, values)


def square_envelope(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
) -> dict[str, Any]:
    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    values = np.full(time_ns.size, amplitude, dtype=np.float64)
    return _build_envelope_result(time_ns, tau_ns, duration_ns, awg_sample_rate_hz, values)


def flat_top_gaussian_envelope(
    duration_ns: float,
    amplitude: float,
    flat_width_ns: float,
    edge_sigma_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    center_ns: float | None = None,
) -> dict[str, Any]:
    if flat_width_ns < 0.0:
        raise ValueError("flat_width_ns must be non-negative.")
    if edge_sigma_ns <= 0.0:
        raise ValueError("edge_sigma_ns must be positive.")

    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    if center_ns is None:
        center_ns = 0.5 * (time_ns[0] + time_ns[-1])

    edge_distance_ns = np.maximum(np.abs(time_ns - center_ns) - 0.5 * flat_width_ns, 0.0)
    values = amplitude * np.exp(-0.5 * (edge_distance_ns / edge_sigma_ns) ** 2)
    return _build_envelope_result(time_ns, tau_ns, duration_ns, awg_sample_rate_hz, values)


def sinusoidal_envelope(
    duration_ns: float,
    amplitude: float,
    num_cycles: int = 1,
    awg_sample_rate_hz: float = 1.8e9,
) -> dict[str, Any]:
    if int(num_cycles) != num_cycles or num_cycles <= 0:
        raise ValueError("num_cycles must be a positive integer.")
    num_cycles = int(num_cycles)

    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    if time_ns.size == 1:
        normalized = np.asarray([0.0], dtype=np.float64)
    else:
        normalized = (time_ns - time_ns[0]) / (time_ns[-1] - time_ns[0])
    values = amplitude * np.sin(2.0 * np.pi * float(num_cycles) * normalized)
    return _build_envelope_result(time_ns, tau_ns, duration_ns, awg_sample_rate_hz, values)


def _random_knot_time_axis(
    time_ns: np.ndarray,
    knot_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if knot_count < 2:
        raise ValueError("knot_count must be at least 2.")
    if time_ns.size == 1:
        return np.asarray([time_ns[0]], dtype=np.float64)

    interior_count = max(0, knot_count - 2)
    if interior_count == 0:
        return np.asarray([time_ns[0], time_ns[-1]], dtype=np.float64)

    base_positions = np.linspace(time_ns[0], time_ns[-1], knot_count, dtype=np.float64)
    step = base_positions[1] - base_positions[0]
    jitter = rng.uniform(-0.4 * step, 0.4 * step, size=interior_count)
    interior = base_positions[1:-1] + jitter
    return np.concatenate(([time_ns[0]], interior, [time_ns[-1]])).astype(np.float64)


def smooth_random_envelope(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    num_knots: int = 6,
    smooth_sigma_ns: float = 1.0,
    random_seed: int | None = None,
) -> dict[str, Any]:
    if num_knots < 2:
        raise ValueError("num_knots must be at least 2.")
    if smooth_sigma_ns < 0.0:
        raise ValueError("smooth_sigma_ns must be non-negative.")

    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    rng = np.random.default_rng(random_seed)
    knot_count = min(num_knots, time_ns.size)
    knot_time_ns = _random_knot_time_axis(time_ns, knot_count, rng)
    max_abs_amplitude = abs(amplitude)
    knot_values = rng.uniform(-max_abs_amplitude, max_abs_amplitude, size=knot_count)

    values = np.interp(time_ns, knot_time_ns, knot_values)
    values = _smooth_signal(values, tau_ns, smooth_sigma_ns)
    return _build_envelope_result(time_ns, tau_ns, duration_ns, awg_sample_rate_hz, values)


def independent_random_envelopes(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    num_knots: int = 6,
    smooth_sigma_ns: float = 1.0,
    random_seed: int | None = None,
    v_max: float = 5.0,
) -> dict[str, Any]:
    if num_knots < 2:
        raise ValueError("num_knots must be at least 2.")
    if smooth_sigma_ns < 0.0:
        raise ValueError("smooth_sigma_ns must be non-negative.")
    if v_max <= 0.0:
        raise ValueError("v_max must be positive.")

    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    rng = np.random.default_rng(random_seed)
    knot_count = min(num_knots, time_ns.size)
    knot_time_ns = _random_knot_time_axis(time_ns, knot_count, rng)

    max_abs_amplitude = min(abs(amplitude), abs(v_max))
    i_knot_values = rng.uniform(-max_abs_amplitude, max_abs_amplitude, size=knot_count)
    q_knot_values = rng.uniform(-max_abs_amplitude, max_abs_amplitude, size=knot_count)

    i_values = np.interp(time_ns, knot_time_ns, i_knot_values)
    q_values = np.interp(time_ns, knot_time_ns, q_knot_values)

    i_values = _smooth_signal(i_values, tau_ns, smooth_sigma_ns)
    q_values = _smooth_signal(q_values, tau_ns, smooth_sigma_ns)

    return {
        "time_ns": time_ns,
        "tau_ns": tau_ns,
        "duration_ns": duration_ns,
        "awg_sample_rate_hz": awg_sample_rate_hz,
        "knot_time_ns": knot_time_ns,
        "i_values": i_values.astype(np.float64),
        "q_values": q_values.astype(np.float64),
        "i_knot_values": i_knot_values.astype(np.float64),
        "q_knot_values": q_knot_values.astype(np.float64),
        "v_max": float(v_max),
    }


def drag_envelope(
    base_envelope: np.ndarray,
    tau_ns: float,
    drag_alpha: float = 0.0,
) -> np.ndarray:
    if drag_alpha == 0.0:
        return np.zeros_like(base_envelope, dtype=np.float64)
    derivative = np.gradient(np.asarray(base_envelope, dtype=np.float64), tau_ns)
    return drag_alpha * derivative


def _validate_iq_pulse_dict(pulse: dict[str, Any]) -> dict[str, Any]:
    required_keys = ("time_ns", "tau_ns", "i_envelope", "q_envelope", "omega_if_hz", "phase")
    missing_keys = [key for key in required_keys if key not in pulse]
    if missing_keys:
        missing = ", ".join(missing_keys)
        raise ValueError(f"Pulse dictionary is missing required keys: {missing}.")

    time_ns = np.asarray(pulse["time_ns"], dtype=np.float64)
    i_envelope = np.asarray(pulse["i_envelope"], dtype=np.float64)
    q_envelope = np.asarray(pulse["q_envelope"], dtype=np.float64)
    if time_ns.ndim != 1:
        raise ValueError("pulse['time_ns'] must be one-dimensional.")
    if i_envelope.shape != time_ns.shape or q_envelope.shape != time_ns.shape:
        raise ValueError("pulse envelopes must match pulse['time_ns'] shape.")

    tau_ns = float(pulse["tau_ns"])
    if tau_ns <= 0.0:
        raise ValueError("pulse['tau_ns'] must be positive.")

    awg_sample_rate_hz = float(pulse.get("awg_sample_rate_hz", NS_PER_S / tau_ns))
    return {
        "time_ns": time_ns,
        "tau_ns": tau_ns,
        "i_envelope": i_envelope,
        "q_envelope": q_envelope,
        "omega_if_hz": float(pulse["omega_if_hz"]),
        "phase": float(pulse["phase"]),
        "awg_sample_rate_hz": awg_sample_rate_hz,
        "metadata": dict(pulse),
    }


def awg_iq_from_envelopes(
    time_ns: np.ndarray,
    i_envelope: np.ndarray,
    q_envelope: np.ndarray | None = None,
    tau_ns: float | None = None,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    # All pulse families use the same baseband-I/Q convention:
    # i_envelope and q_envelope are the quadratures before IF mixing.
    time_ns = np.asarray(time_ns, dtype=np.float64)
    i_envelope = np.asarray(i_envelope, dtype=np.float64)
    if q_envelope is None:
        q_envelope = np.zeros_like(i_envelope, dtype=np.float64)
    else:
        q_envelope = np.asarray(q_envelope, dtype=np.float64)

    if time_ns.ndim != 1:
        raise ValueError("time_ns must be one-dimensional.")
    if i_envelope.shape != time_ns.shape or q_envelope.shape != time_ns.shape:
        raise ValueError("time_ns, i_envelope, and q_envelope must have the same shape.")

    if tau_ns is None:
        if time_ns.size < 2:
            raise ValueError("tau_ns must be provided when only one AWG sample is present.")
        tau_ns = float(time_ns[1] - time_ns[0])

    omega_if = hz_to_rad_per_ns(omega_if_hz)
    phase_trace = omega_if * time_ns + phase

    cosine = np.cos(phase_trace)
    sine = np.sin(phase_trace)
    si = i_envelope * cosine - q_envelope * sine
    sq = -(i_envelope * sine + q_envelope * cosine)

    return {
        "time_ns": time_ns,
        "tau_ns": float(tau_ns),
        "duration_ns": float(time_ns.size * tau_ns),
        "awg_sample_rate_hz": NS_PER_S / float(tau_ns),
        "i_envelope": i_envelope,
        "q_envelope": q_envelope,
        "SI": si,
        "SQ": sq,
        "omega_if_hz": omega_if_hz,
        "phase": phase,
        "pulse_sequence_segments": [
            {
                "time_ns": time_ns.copy(),
                "tau_ns": float(tau_ns),
                "duration_ns": float(time_ns.size * tau_ns),
                "awg_sample_rate_hz": NS_PER_S / float(tau_ns),
                "i_envelope": i_envelope.copy(),
                "q_envelope": q_envelope.copy(),
                "omega_if_hz": omega_if_hz,
                "phase": phase,
            }
        ],
    }


def buffer_iq_pulse(
    duration_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    env = square_envelope(
        duration_ns=duration_ns,
        amplitude=0.0,
        awg_sample_rate_hz=awg_sample_rate_hz,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=np.zeros_like(env["values"]),
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def concatenate_iq_pulses(
    pulses: list[dict[str, Any]],
) -> dict[str, Any]:
    if not pulses:
        raise ValueError("pulses must contain at least one pulse dictionary.")

    flat_pulses: list[dict[str, Any]] = []
    for pulse in pulses:
        nested_segments = pulse.get("pulse_sequence_segments")
        if nested_segments is None:
            flat_pulses.append(pulse)
        else:
            flat_pulses.extend(list(nested_segments))

    validated = [_validate_iq_pulse_dict(pulse) for pulse in flat_pulses]
    reference_tau_ns = validated[0]["tau_ns"]
    reference_omega_if_hz = validated[0]["omega_if_hz"]
    reference_awg_sample_rate_hz = validated[0]["awg_sample_rate_hz"]

    i_segments: list[np.ndarray] = []
    q_segments: list[np.ndarray] = []
    si_segments: list[np.ndarray] = []
    sq_segments: list[np.ndarray] = []
    segment_records: list[dict[str, Any]] = []
    atomic_segments: list[dict[str, Any]] = []
    elapsed_ns = 0.0

    for entry in validated:
        if not np.isclose(entry["tau_ns"], reference_tau_ns):
            raise ValueError("All pulses in a sequence must share the same tau_ns.")
        if not np.isclose(entry["omega_if_hz"], reference_omega_if_hz):
            raise ValueError("All pulses in a sequence must share the same omega_if_hz.")
        if not np.isclose(entry["awg_sample_rate_hz"], reference_awg_sample_rate_hz):
            raise ValueError("All pulses in a sequence must share the same awg_sample_rate_hz.")

        global_time_ns = elapsed_ns + entry["time_ns"]
        segment = awg_iq_from_envelopes(
            time_ns=global_time_ns,
            i_envelope=entry["i_envelope"],
            q_envelope=entry["q_envelope"],
            tau_ns=entry["tau_ns"],
            omega_if_hz=entry["omega_if_hz"],
            phase=entry["phase"],
        )
        sample_count = int(entry["time_ns"].size)

        i_segments.append(entry["i_envelope"])
        q_segments.append(entry["q_envelope"])
        si_segments.append(np.asarray(segment["SI"], dtype=np.float64))
        sq_segments.append(np.asarray(segment["SQ"], dtype=np.float64))
        segment_records.append(
            {
                "start_time_ns": float(elapsed_ns),
                "sample_count": sample_count,
                "duration_ns": float(sample_count * entry["tau_ns"]),
                "phase": entry["phase"],
                "omega_if_hz": entry["omega_if_hz"],
            }
        )
        atomic_segments.append(
            {
                "time_ns": entry["time_ns"].copy(),
                "tau_ns": float(entry["tau_ns"]),
                "duration_ns": float(sample_count * entry["tau_ns"]),
                "awg_sample_rate_hz": float(entry["awg_sample_rate_hz"]),
                "i_envelope": entry["i_envelope"].copy(),
                "q_envelope": entry["q_envelope"].copy(),
                "omega_if_hz": float(entry["omega_if_hz"]),
                "phase": float(entry["phase"]),
            }
        )
        elapsed_ns += sample_count * entry["tau_ns"]

    total_sample_count = sum(int(segment.size) for segment in i_segments)
    combined_time_ns = np.arange(total_sample_count, dtype=np.float64) * reference_tau_ns
    return {
        "time_ns": combined_time_ns,
        "tau_ns": float(reference_tau_ns),
        "duration_ns": float(total_sample_count * reference_tau_ns),
        "awg_sample_rate_hz": float(reference_awg_sample_rate_hz),
        "i_envelope": np.concatenate(i_segments),
        "q_envelope": np.concatenate(q_segments),
        "SI": np.concatenate(si_segments),
        "SQ": np.concatenate(sq_segments),
        "omega_if_hz": float(reference_omega_if_hz),
        "phase": 0.0,
        "segments": segment_records,
        "pulse_sequence_segments": atomic_segments,
    }


def gaussian_iq_pulse(
    duration_ns: float,
    amplitude: float,
    sigma_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
    drag_alpha: float = 0.0,
) -> dict[str, Any]:
    if drag_alpha != 0.0:
        raise ValueError(
            "gaussian_iq_pulse defines a pure Gaussian IQ pulse. "
            "Use gaussian_drag_iq_pulse(...) for a DRAG pulse."
        )

    env = gaussian_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        sigma_ns=sigma_ns,
        awg_sample_rate_hz=awg_sample_rate_hz,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=np.zeros_like(env["values"]),
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def gaussian_drag_iq_pulse(
    duration_ns: float,
    amplitude: float,
    sigma_ns: float,
    drag_alpha: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    env = gaussian_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        sigma_ns=sigma_ns,
        awg_sample_rate_hz=awg_sample_rate_hz,
    )
    drag_values = drag_envelope(
        env["values"],
        tau_ns=env["tau_ns"],
        drag_alpha=drag_alpha,
    )
    pulse = awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=drag_values,
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )
    pulse["base_envelope"] = env["values"]
    pulse["drag_component"] = drag_values
    return pulse


def square_iq_pulse(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    env = square_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        awg_sample_rate_hz=awg_sample_rate_hz,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=np.zeros_like(env["values"]),
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def flat_top_gaussian_iq_pulse(
    duration_ns: float,
    amplitude: float,
    flat_width_ns: float,
    edge_sigma_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    env = flat_top_gaussian_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        flat_width_ns=flat_width_ns,
        edge_sigma_ns=edge_sigma_ns,
        awg_sample_rate_hz=awg_sample_rate_hz,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=np.zeros_like(env["values"]),
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def sinusoidal_iq_pulse(
    duration_ns: float,
    amplitude: float,
    num_cycles: int = 1,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    env = sinusoidal_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        num_cycles=num_cycles,
        awg_sample_rate_hz=awg_sample_rate_hz,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=np.zeros_like(env["values"]),
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def smooth_random_iq_pulse(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
    num_knots: int = 6,
    smooth_sigma_ns: float = 1.0,
    random_seed: int | None = None,
) -> dict[str, Any]:
    env = smooth_random_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        awg_sample_rate_hz=awg_sample_rate_hz,
        num_knots=num_knots,
        smooth_sigma_ns=smooth_sigma_ns,
        random_seed=random_seed,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=np.zeros_like(env["values"]),
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def independent_random_iq_pulse(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
    num_knots: int = 6,
    smooth_sigma_ns: float = 1.0,
    random_seed: int | None = None,
    v_max: float = 5.0,
) -> dict[str, Any]:
    env = independent_random_envelopes(
        duration_ns=duration_ns,
        amplitude=amplitude,
        awg_sample_rate_hz=awg_sample_rate_hz,
        num_knots=num_knots,
        smooth_sigma_ns=smooth_sigma_ns,
        random_seed=random_seed,
        v_max=v_max,
    )
    pulse = awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["i_values"],
        q_envelope=env["q_values"],
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )
    pulse["knot_time_ns"] = env["knot_time_ns"]
    pulse["i_knot_values"] = env["i_knot_values"]
    pulse["q_knot_values"] = env["q_knot_values"]
    pulse["v_max"] = env["v_max"]
    return pulse


__all__ = [
    "NS_PER_S",
    "awg_iq_from_envelopes",
    "buffer_iq_pulse",
    "concatenate_iq_pulses",
    "drag_envelope",
    "flat_top_gaussian_envelope",
    "flat_top_gaussian_iq_pulse",
    "gaussian_drag_iq_pulse",
    "gaussian_envelope",
    "gaussian_iq_pulse",
    "hz_to_rad_per_ns",
    "independent_random_envelopes",
    "independent_random_iq_pulse",
    "sample_period_ns",
    "sampled_time_axis_ns",
    "sinusoidal_envelope",
    "sinusoidal_iq_pulse",
    "smooth_random_envelope",
    "smooth_random_iq_pulse",
    "square_envelope",
    "square_iq_pulse",
]
