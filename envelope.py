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


def sampled_time_axis_ns(duration_ns: float, awg_sample_rate_hz: float) -> tuple[np.ndarray, float]:
    if duration_ns <= 0.0:
        raise ValueError("duration_ns must be positive.")
    tau_ns = sample_period_ns(awg_sample_rate_hz)
    num_samples = max(1, int(round(duration_ns / tau_ns)))
    time_ns = np.arange(num_samples, dtype=np.float64) * tau_ns
    return time_ns, tau_ns


def gaussian_envelope(
    duration_ns: float,
    amplitude: float,
    sigma_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    center_ns: float | None = None,
    zero_pad_ns: float = 0.0,
) -> dict[str, Any]:
    if sigma_ns <= 0.0:
        raise ValueError("sigma_ns must be positive.")
    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    if center_ns is None:
        center_ns = 0.5 * (time_ns[0] + time_ns[-1])
    envelope = amplitude * np.exp(-0.5 * ((time_ns - center_ns) / sigma_ns) ** 2)
    if zero_pad_ns > 0.0:
        left_mask = time_ns < zero_pad_ns
        right_mask = time_ns > (time_ns[-1] - zero_pad_ns)
        envelope[left_mask | right_mask] = 0.0
    return {
        "time_ns": time_ns,
        "tau_ns": tau_ns,
        "duration_ns": duration_ns,
        "awg_sample_rate_hz": awg_sample_rate_hz,
        "values": envelope,
    }


def square_envelope(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    zero_pad_ns: float = 0.0,
) -> dict[str, Any]:
    time_ns, tau_ns = sampled_time_axis_ns(duration_ns, awg_sample_rate_hz)
    envelope = np.full(time_ns.size, amplitude, dtype=np.float64)
    if zero_pad_ns > 0.0:
        left_mask = time_ns < zero_pad_ns
        right_mask = time_ns > (time_ns[-1] - zero_pad_ns)
        envelope[left_mask | right_mask] = 0.0
    return {
        "time_ns": time_ns,
        "tau_ns": tau_ns,
        "duration_ns": duration_ns,
        "awg_sample_rate_hz": awg_sample_rate_hz,
        "values": envelope,
    }


def drag_envelope(
    base_envelope: np.ndarray,
    tau_ns: float,
    drag_alpha: float = 0.0,
) -> np.ndarray:
    if drag_alpha == 0.0:
        return np.zeros_like(base_envelope)
    derivative = np.gradient(base_envelope.astype(np.float64), tau_ns)
    return drag_alpha * derivative


def awg_iq_from_envelopes(
    time_ns: np.ndarray,
    i_envelope: np.ndarray,
    q_envelope: np.ndarray | None = None,
    tau_ns: float | None = None,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
) -> dict[str, Any]:
    time_ns = np.asarray(time_ns, dtype=np.float64)
    i_envelope = np.asarray(i_envelope, dtype=np.float64)
    if q_envelope is None:
        q_envelope = i_envelope.copy()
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

    si = i_envelope * np.cos(phase_trace)
    sq = -q_envelope * np.sin(phase_trace)

    return {
        "time_ns": time_ns,
        "tau_ns": float(tau_ns),
        "duration_ns": float(time_ns.size * tau_ns),
        "i_envelope": i_envelope,
        "q_envelope": q_envelope,
        "SI": si,
        "SQ": sq,
        "omega_if_hz": omega_if_hz,
        "phase": phase,
    }


def gaussian_iq_pulse(
    duration_ns: float,
    amplitude: float,
    sigma_ns: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
    zero_pad_ns: float = 0.0,
    drag_alpha: float = 0.0,
) -> dict[str, Any]:
    i_env = gaussian_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        sigma_ns=sigma_ns,
        awg_sample_rate_hz=awg_sample_rate_hz,
        zero_pad_ns=zero_pad_ns,
    )
    q_values = i_env["values"] + drag_envelope(
        i_env["values"],
        tau_ns=i_env["tau_ns"],
        drag_alpha=drag_alpha,
    )
    return awg_iq_from_envelopes(
        time_ns=i_env["time_ns"],
        i_envelope=i_env["values"],
        q_envelope=q_values,
        tau_ns=i_env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )


def square_iq_pulse(
    duration_ns: float,
    amplitude: float,
    awg_sample_rate_hz: float = 1.8e9,
    omega_if_hz: float = 100e6,
    phase: float = 0.0,
    zero_pad_ns: float = 0.0,
) -> dict[str, Any]:
    env = square_envelope(
        duration_ns=duration_ns,
        amplitude=amplitude,
        awg_sample_rate_hz=awg_sample_rate_hz,
        zero_pad_ns=zero_pad_ns,
    )
    return awg_iq_from_envelopes(
        time_ns=env["time_ns"],
        i_envelope=env["values"],
        q_envelope=env["values"],
        tau_ns=env["tau_ns"],
        omega_if_hz=omega_if_hz,
        phase=phase,
    )
