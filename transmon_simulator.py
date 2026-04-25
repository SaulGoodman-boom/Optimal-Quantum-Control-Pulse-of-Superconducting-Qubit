from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np

from envelope import buffer_iq_pulse, concatenate_iq_pulses, gaussian_drag_iq_pulse

jax.config.update("jax_enable_x64", True)


NS_PER_S = 1e9
INIT_STATE_LABELS = ("z0", "z1", "x+", "x-", "y+", "y-")
MEASURE_BASIS_LABELS = ("X", "Y", "Z")
BASIS_STATE_LABELS = {
    "X": ("x+", "x-"),
    "Y": ("y+", "y-"),
    "Z": ("z0", "z1"),
}


@dataclass(slots=True)
class ReferenceGateSet:
    gate_duration_ns: float = 20.0
    sigma_ns: float = 2.5
    pi_amplitude: float = 0.375
    pi_drag_alpha: float = -0.3333
    pi_virtual_z_phase_rad: float = 1.745329
    pi_2_amplitude: float = 0.192105
    pi_2_drag_alpha: float = -1.1578947
    pi_2_virtual_z_phase_rad: float = -0.34906
    x_phase_rad: float = 0.0
    omega_if_hz: float = 91843915.9152193
    tbuffer_ns: float = 2.0


def hz_to_rad_per_ns(freq_hz: float) -> float:
    return 2.0 * np.pi * freq_hz / NS_PER_S


def ghz_to_rad_per_ns(freq_ghz: float) -> float:
    return 2.0 * np.pi * freq_ghz


@dataclass(slots=True)
class TransmonParameters:
    levels: int = 5
    charge_cutoff: int = 15
    ej_over_ec: float = 110.0
    omega_q_ghz: float = 6.298
    omega_lo_ghz: float = 6.198
    awg_sample_rate_hz: float = 1.8e9
    lo_points_per_period: int = 16
    t1_us: float = 300.0
    t2_us: float = 300.0
    random_seed: int | None = None
    reference_gate_set: ReferenceGateSet | None = None


def _infer_ec_rad_per_ns(omega_q_rad_per_ns: float, ej_over_ec: float) -> float:
    if ej_over_ec <= 0.0:
        raise ValueError("ej_over_ec must be positive.")
    return omega_q_rad_per_ns / (np.sqrt(8.0 * ej_over_ec) - 1.0)


def _diagonalize_transmon_charge_hamiltonian(params: TransmonParameters) -> dict[str, Any]:
    ec = _infer_ec_rad_per_ns(
        ghz_to_rad_per_ns(params.omega_q_ghz),
        params.ej_over_ec,
    )
    ej = params.ej_over_ec * ec

    charge_indices = np.arange(
        -params.charge_cutoff,
        params.charge_cutoff + 1,
        dtype=np.float64,
    )
    dim_charge = charge_indices.size

    n_charge = np.diag(charge_indices.astype(np.complex128))
    shift = np.zeros((dim_charge, dim_charge), dtype=np.complex128)
    shift += np.diag(np.ones(dim_charge - 1, dtype=np.complex128), k=1)
    shift += np.diag(np.ones(dim_charge - 1, dtype=np.complex128), k=-1)
    cos_phi = 0.5 * shift

    h_charge = 4.0 * ec * (n_charge @ n_charge) - ej * cos_phi
    evals, evecs = np.linalg.eigh(h_charge)
    order = np.argsort(evals.real)
    evals = evals[order].real
    evecs = evecs[:, order]

    if evals.size < 2:
        raise ValueError("Need at least two eigenvalues to determine the 0->1 transition.")

    omega_01_hz = float((evals[1] - evals[0]) / (2.0 * np.pi) * NS_PER_S)
    return {
        "evals": evals,
        "evecs": evecs,
        "n_charge": n_charge,
        "omega_01_hz": omega_01_hz,
    }


def resonant_if_hz(params: TransmonParameters | None = None) -> float:
    resolved_params = params or TransmonParameters()
    diagonalization = _diagonalize_transmon_charge_hamiltonian(resolved_params)
    transition_hz = float(diagonalization["omega_01_hz"])
    lo_hz = resolved_params.omega_lo_ghz * NS_PER_S
    return float(transition_hz - lo_hz)


class TransmonReadoutSimulator:
    """
    Superconducting transmon simulator using dynamiqs for master-equation solves.

    This module follows the modeling choices discussed in the paper:
    - five-level transmon
    - no RWA
    - drive through the charge operator
    - AWG I/Q samples modeled as zero-order-hold signals
    - continuous LO carrier resolved on a finer internal grid
    - Lindblad master equation with T1/T2 noise solved by dynamiqs

    Notes:
    - The external SI/SQ inputs only represent the target pulse under study.
    - The simulator always starts from |0>, then internally applies:
      prep pulse + buffer + target pulse + buffer + analysis pulse.
    - Prep / analysis pulses are synthesized from init_state and measure_basis
      using the current ReferenceGateSet, and final readout is always performed
      in the computational Z basis with an additional leakage bucket.
    """

    def __init__(self, params: TransmonParameters | None = None) -> None:
        self.params = params or TransmonParameters()
        self.rng = np.random.default_rng(self.params.random_seed)
        self._model = self._build_model()

    def simulate_readout(
        self,
        SI: list[float] | None = None,
        SQ: list[float] | None = None,
        tau_ns: float | None = None,
        v_max: float = 5.0,
        shotN: int = 1024,
        init_state: str = "z0",
        measure_basis: str = "Z",
        pulse: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if v_max <= 0.0:
            raise ValueError("v_max must be positive.")
        if shotN <= 0:
            raise ValueError("shotN must be a positive integer.")

        normalized_init_state = self._normalize_init_state(init_state)
        normalized_measure_basis = self._normalize_measure_basis(measure_basis)

        if pulse is not None:
            target_pulse = self._validated_target_pulse(pulse, v_max=v_max, tau_ns=tau_ns)
            experiment_sequence = self._compose_experiment_sequence(
                target_pulse=target_pulse,
                init_state=normalized_init_state,
                measure_basis=normalized_measure_basis,
            )
            drive = self._build_drive_waveforms(
                np.asarray(experiment_sequence["pulse"]["SI"], dtype=np.float64),
                np.asarray(experiment_sequence["pulse"]["SQ"], dtype=np.float64),
                target_pulse["tau_ns"],
            )
            target_si_awg = np.asarray(target_pulse["SI"], dtype=np.float64)
            target_sq_awg = np.asarray(target_pulse["SQ"], dtype=np.float64)
            target_awg_samples = int(target_si_awg.size)
            prep_awg_samples = experiment_sequence["prep_awg_samples"]
            pre_target_buffer_awg_samples = experiment_sequence["pre_target_buffer_awg_samples"]
            post_target_buffer_awg_samples = experiment_sequence["post_target_buffer_awg_samples"]
            analysis_awg_samples = experiment_sequence["analysis_awg_samples"]
        else:
            if SI is None or SQ is None:
                raise ValueError("Either pulse or both SI and SQ must be provided.")
            if len(SI) != len(SQ):
                raise ValueError("SI and SQ must have the same length.")
            if not SI:
                raise ValueError("SI and SQ must be non-empty lists.")
            if tau_ns is None:
                tau_ns = self._default_tau_ns()
            if tau_ns <= 0.0:
                raise ValueError("tau_ns must be positive.")
            if normalized_init_state != "z0" or normalized_measure_basis != "Z":
                raise ValueError(
                    "Full sequence semantics with init_state/measure_basis require a pulse "
                    "dictionary from envelope.py so the target segment can be remixed on the "
                    "global time axis."
                )

            target_si_awg = np.asarray(SI, dtype=np.float64)
            target_sq_awg = np.asarray(SQ, dtype=np.float64)
            if np.any(np.abs(target_si_awg) > v_max):
                raise ValueError("SI contains values outside the allowed range [-v_max, v_max].")
            if np.any(np.abs(target_sq_awg) > v_max):
                raise ValueError("SQ contains values outside the allowed range [-v_max, v_max].")

            drive = self._build_drive_waveforms(target_si_awg, target_sq_awg, tau_ns)
            target_awg_samples = int(target_si_awg.size)
            prep_awg_samples = 0
            pre_target_buffer_awg_samples = 0
            post_target_buffer_awg_samples = 0
            analysis_awg_samples = 0

        rho0 = self._initial_density_matrix("z0")
        rho_final = self._solve_master_equation(drive["omega"], drive["dt_ns"], rho0)

        ideal_pops = self._z_basis_populations(rho_final)
        shot_pops = self._sample_readout(ideal_pops, shotN)
        basis_state_0_label, basis_state_1_label = BASIS_STATE_LABELS[normalized_measure_basis]

        return {
            "init_state": normalized_init_state,
            "measure_basis": normalized_measure_basis,
            "basis_state_0_label": basis_state_0_label,
            "basis_state_1_label": basis_state_1_label,
            "basis_p0": shot_pops[0],
            "basis_p1": shot_pops[1],
            "basis_pleak": shot_pops[2],
            "ideal_basis_p0": ideal_pops[0],
            "ideal_basis_p1": ideal_pops[1],
            "ideal_basis_pleak": ideal_pops[2],
            "prep_awg_samples": prep_awg_samples,
            "pre_target_buffer_awg_samples": pre_target_buffer_awg_samples,
            "post_target_buffer_awg_samples": post_target_buffer_awg_samples,
            "target_awg_samples": target_awg_samples,
            "analysis_awg_samples": analysis_awg_samples,
            "target_SI_awg": target_si_awg,
            "target_SQ_awg": target_sq_awg,
            "time_ns": drive["time_ns"],
            "omega_drive": drive["omega"],
            "awg_time_ns": drive["awg_time_ns"],
            "SI_awg": drive["si_awg"],
            "SQ_awg": drive["sq_awg"],
            "si_hold": drive["si_hold"],
            "sq_hold": drive["sq_hold"],
            "rho_final": rho_final,
        }

    def _build_model(self) -> dict[str, Any]:
        diagonalization = _diagonalize_transmon_charge_hamiltonian(self.params)
        evals = diagonalization["evals"]
        evecs = diagonalization["evecs"]
        n_charge = diagonalization["n_charge"]

        levels = self.params.levels
        basis = evecs[:, :levels]
        evals = evals[:levels] - evals[0]

        h0 = np.diag(evals.astype(np.complex128))
        n_op = basis.conj().T @ n_charge @ basis

        b_op = np.zeros((levels, levels), dtype=np.complex128)
        for level in range(1, levels):
            b_op[level - 1, level] = np.sqrt(level)

        number_op = b_op.conj().T @ b_op

        gamma_relax = 1.0 / (self.params.t1_us * 1e3)
        gamma_phi = max(0.0, 1.0 / (self.params.t2_us * 1e3) - gamma_relax / 2.0)

        collapse_ops = [
            np.sqrt(gamma_relax) * b_op,
            np.sqrt(2.0 * gamma_phi) * number_op,
        ]

        return {
            "h0": h0,
            "n_op": n_op,
            "collapse_0": collapse_ops[0],
            "collapse_1": collapse_ops[1],
            "h0_q": dq.asqarray(jnp.asarray(h0)),
            "n_op_q": dq.asqarray(jnp.asarray(n_op)),
            "collapse_q": [dq.asqarray(jnp.asarray(op)) for op in collapse_ops],
        }

    def _build_drive_waveforms(
        self,
        si: np.ndarray,
        sq: np.ndarray,
        tau_ns: float,
    ) -> dict[str, np.ndarray]:
        substeps = self._lo_substeps_per_awg_pixel(tau_ns)
        dt_ns = tau_ns / substeps

        si_hold = np.repeat(si, substeps)
        sq_hold = np.repeat(sq, substeps)

        time_ns = np.arange(si_hold.size, dtype=np.float64) * dt_ns
        awg_time_ns = np.arange(si.size, dtype=np.float64) * tau_ns
        omega_lo = ghz_to_rad_per_ns(self.params.omega_lo_ghz)
        omega = si_hold * np.cos(omega_lo * time_ns) + sq_hold * np.sin(
            omega_lo * time_ns
        )

        return {
            "dt_ns": float(dt_ns),
            "time_ns": time_ns,
            "awg_time_ns": awg_time_ns,
            "si_awg": si,
            "sq_awg": sq,
            "si_hold": si_hold,
            "sq_hold": sq_hold,
            "omega": omega.astype(np.float64),
        }

    def _solve_master_equation(
        self,
        omega_drive: np.ndarray,
        dt_ns: float,
        rho0: np.ndarray,
    ) -> np.ndarray:
        times = np.arange(omega_drive.size + 1, dtype=np.float64) * dt_ns
        hamiltonian = self._model["h0_q"] + dq.pwc(
            jnp.asarray(times),
            jnp.asarray(omega_drive),
            self._model["n_op_q"],
        )
        result = dq.mesolve(
            H=hamiltonian,
            jump_ops=self._model["collapse_q"],
            rho0=dq.asqarray(jnp.asarray(rho0)),
            tsave=jnp.asarray([times[0], times[-1]]),
            options=dq.Options(save_states=False, progress_meter=False),
        )
        rho = np.asarray(result.final_state.to_jax())
        return self._sanitize_density_matrix(rho)

    def _initial_density_matrix(self, init_state: str) -> np.ndarray:
        if init_state != "z0":
            raise ValueError(
                "Internal density-matrix initialization now assumes fixed |0> start. "
                "Preparation is handled by prep pulses."
            )

        if self.params.levels < 2:
            raise ValueError("levels must be at least 2 to define the computational subspace.")

        rho0 = np.zeros((self.params.levels, self.params.levels), dtype=np.complex128)
        rho0[0, 0] = 1.0
        return rho0

    def _z_basis_populations(self, rho_final: np.ndarray) -> np.ndarray:
        diagonal = np.clip(np.real(np.diag(rho_final)), 0.0, None).astype(np.float64)
        total_population = diagonal.sum()
        if not np.isfinite(total_population) or total_population <= 0.0:
            raise RuntimeError("Final-state populations are invalid.")
        diagonal /= total_population

        basis_p0 = diagonal[0] if diagonal.size > 0 else 0.0
        basis_p1 = diagonal[1] if diagonal.size > 1 else 0.0
        basis_pleak = float(np.clip(diagonal[2:].sum(), 0.0, 1.0))

        probabilities = np.asarray([basis_p0, basis_p1, basis_pleak], dtype=np.float64)
        probabilities = np.clip(probabilities, 0.0, None)
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0.0:
            raise RuntimeError("Final-state basis probabilities are invalid.")
        probabilities /= probabilities.sum()
        return probabilities

    def _compose_experiment_sequence(
        self,
        target_pulse: dict[str, Any],
        init_state: str,
        measure_basis: str,
    ) -> dict[str, Any]:
        gate_set = self._reference_gate_set()
        target_omega_if_hz = float(target_pulse["omega_if_hz"])
        if not np.isclose(target_omega_if_hz, gate_set.omega_if_hz):
            raise ValueError(
                "Target pulse omega_if_hz must match ReferenceGateSet.omega_if_hz "
                "for globally remixed pulse sequences."
            )
        target_awg_sample_rate_hz = float(target_pulse["awg_sample_rate_hz"])
        target_tau_ns = float(target_pulse["tau_ns"])

        prep_gate_name = self._prep_gate_name(init_state)
        analysis_gate_name = self._analysis_gate_name(measure_basis)

        buffer_pulse = self._buffer_pulse(
            tbuffer_ns=gate_set.tbuffer_ns,
            awg_sample_rate_hz=target_awg_sample_rate_hz,
            omega_if_hz=gate_set.omega_if_hz,
            phase=0.0,
        )
        pulse_segments: list[dict[str, Any]] = []
        reference_frame_phase_rad = 0.0

        prep_pulse = self._reference_gate_pulse(
            prep_gate_name,
            gate_set,
            awg_sample_rate_hz=target_awg_sample_rate_hz,
            frame_phase_rad=reference_frame_phase_rad,
        )
        prep_awg_samples = int(prep_pulse["SI"].size)
        pre_target_buffer_awg_samples = 0
        if prep_awg_samples > 0:
            pulse_segments.append(prep_pulse)
            reference_frame_phase_rad += self._gate_virtual_z_phase(prep_gate_name, gate_set)
            pre_target_buffer_awg_samples = int(buffer_pulse["SI"].size)
            if pre_target_buffer_awg_samples > 0:
                pulse_segments.append(buffer_pulse)

        pulse_segments.extend(self._target_pulse_segments(target_pulse))

        post_target_buffer_awg_samples = 0
        if analysis_gate_name is not None:
            post_target_buffer_awg_samples = int(buffer_pulse["SI"].size)
            if post_target_buffer_awg_samples > 0:
                pulse_segments.append(buffer_pulse)

        analysis_pulse = self._reference_gate_pulse(
            analysis_gate_name,
            gate_set,
            awg_sample_rate_hz=target_awg_sample_rate_hz,
            frame_phase_rad=reference_frame_phase_rad,
        )
        analysis_awg_samples = int(analysis_pulse["SI"].size)
        if analysis_awg_samples > 0:
            pulse_segments.append(analysis_pulse)

        sequence_pulse = concatenate_iq_pulses(pulse_segments)
        if not np.isclose(sequence_pulse["tau_ns"], target_tau_ns):
            raise RuntimeError("Sequence pulse tau_ns drifted during pulse concatenation.")

        return {
            "pulse": sequence_pulse,
            "prep_awg_samples": prep_awg_samples,
            "pre_target_buffer_awg_samples": pre_target_buffer_awg_samples,
            "post_target_buffer_awg_samples": post_target_buffer_awg_samples,
            "analysis_awg_samples": analysis_awg_samples,
        }

    def _reference_gate_set(self) -> ReferenceGateSet:
        return self.params.reference_gate_set or ReferenceGateSet()

    def _prep_gate_name(self, init_state: str) -> str | None:
        mapping = {
            "z0": None,
            "z1": "x_pi",
            "x+": "y_pi_2",
            "x-": "y_minus_pi_2",
            "y+": "x_minus_pi_2",
            "y-": "x_pi_2",
        }
        return mapping[init_state]

    def _analysis_gate_name(self, measure_basis: str) -> str | None:
        mapping = {
            "Z": None,
            "X": "y_minus_pi_2",
            "Y": "x_pi_2",
        }
        return mapping[measure_basis]

    def _reference_gate_pulse(
        self,
        gate_name: str | None,
        gate_set: ReferenceGateSet,
        awg_sample_rate_hz: float,
        frame_phase_rad: float = 0.0,
    ) -> dict[str, Any]:
        if gate_name is None:
            return self._empty_pulse()

        amplitude, drag_alpha, phase = self._gate_parameters(gate_name, gate_set, frame_phase_rad)

        return gaussian_drag_iq_pulse(
            duration_ns=gate_set.gate_duration_ns,
            amplitude=amplitude,
            sigma_ns=gate_set.sigma_ns,
            drag_alpha=drag_alpha,
            awg_sample_rate_hz=awg_sample_rate_hz,
            omega_if_hz=gate_set.omega_if_hz,
            phase=phase,
        )

    @staticmethod
    def _gate_parameters(
        gate_name: str,
        gate_set: ReferenceGateSet,
        frame_phase_rad: float = 0.0,
    ) -> tuple[float, float, float]:
        gate_table = {
            "x_pi": (
                gate_set.pi_amplitude,
                gate_set.pi_drag_alpha,
                gate_set.x_phase_rad + frame_phase_rad,
            ),
            "x_pi_2": (
                gate_set.pi_2_amplitude,
                gate_set.pi_2_drag_alpha,
                gate_set.x_phase_rad + frame_phase_rad,
            ),
            "x_minus_pi_2": (
                gate_set.pi_2_amplitude,
                gate_set.pi_2_drag_alpha,
                gate_set.x_phase_rad + frame_phase_rad + np.pi,
            ),
            "y_pi": (
                gate_set.pi_amplitude,
                gate_set.pi_drag_alpha,
                gate_set.x_phase_rad + frame_phase_rad + np.pi / 2.0,
            ),
            "y_pi_2": (
                gate_set.pi_2_amplitude,
                gate_set.pi_2_drag_alpha,
                gate_set.x_phase_rad + frame_phase_rad + np.pi / 2.0,
            ),
            "y_minus_pi_2": (
                gate_set.pi_2_amplitude,
                gate_set.pi_2_drag_alpha,
                gate_set.x_phase_rad + frame_phase_rad + 3.0 * np.pi / 2.0,
            ),
        }
        if gate_name not in gate_table:
            raise ValueError(f"Unsupported reference gate '{gate_name}'.")
        return gate_table[gate_name]

    @staticmethod
    def _gate_virtual_z_phase(
        gate_name: str | None,
        gate_set: ReferenceGateSet,
    ) -> float:
        if gate_name is None:
            return 0.0
        if gate_name in {"x_pi", "y_pi"}:
            return float(gate_set.pi_virtual_z_phase_rad)
        if gate_name in {"x_pi_2", "x_minus_pi_2", "y_pi_2", "y_minus_pi_2"}:
            return float(gate_set.pi_2_virtual_z_phase_rad)
        raise ValueError(f"Unsupported reference gate '{gate_name}'.")

    @staticmethod
    def _buffer_pulse(
        tbuffer_ns: float,
        awg_sample_rate_hz: float,
        omega_if_hz: float,
        phase: float,
    ) -> dict[str, Any]:
        if tbuffer_ns <= 0.0:
            return TransmonReadoutSimulator._empty_pulse()
        return buffer_iq_pulse(
            duration_ns=tbuffer_ns,
            awg_sample_rate_hz=awg_sample_rate_hz,
            omega_if_hz=omega_if_hz,
            phase=phase,
        )

    @staticmethod
    def _empty_pulse() -> dict[str, Any]:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "time_ns": empty,
            "tau_ns": 1.0,
            "duration_ns": 0.0,
            "awg_sample_rate_hz": NS_PER_S,
            "i_envelope": empty,
            "q_envelope": empty,
            "SI": empty,
            "SQ": empty,
            "omega_if_hz": 0.0,
            "phase": 0.0,
        }

    @staticmethod
    def _validated_target_pulse(
        pulse: dict[str, Any],
        v_max: float,
        tau_ns: float | None,
    ) -> dict[str, Any]:
        required_keys = (
            "SI",
            "SQ",
            "tau_ns",
            "time_ns",
            "i_envelope",
            "q_envelope",
            "awg_sample_rate_hz",
            "omega_if_hz",
            "phase",
        )
        missing_keys = [key for key in required_keys if key not in pulse]
        if missing_keys:
            missing = ", ".join(missing_keys)
            raise ValueError(
                f"Target pulse is missing required keys for global sequence remixing: {missing}."
            )

        target_tau_ns = float(pulse["tau_ns"])
        if tau_ns is not None and not np.isclose(target_tau_ns, tau_ns):
            raise ValueError("pulse['tau_ns'] does not match the explicitly provided tau_ns.")
        if target_tau_ns <= 0.0:
            raise ValueError("pulse['tau_ns'] must be positive.")

        target_si = np.asarray(pulse["SI"], dtype=np.float64)
        target_sq = np.asarray(pulse["SQ"], dtype=np.float64)
        target_time_ns = np.asarray(pulse["time_ns"], dtype=np.float64)
        target_i_envelope = np.asarray(pulse["i_envelope"], dtype=np.float64)
        target_q_envelope = np.asarray(pulse["q_envelope"], dtype=np.float64)
        if target_si.shape != target_sq.shape:
            raise ValueError("pulse['SI'] and pulse['SQ'] must have the same shape.")
        if target_si.ndim != 1 or target_si.size == 0:
            raise ValueError("pulse['SI'] and pulse['SQ'] must be non-empty one-dimensional arrays.")
        if (
            target_time_ns.shape != target_si.shape
            or target_i_envelope.shape != target_si.shape
            or target_q_envelope.shape != target_si.shape
        ):
            raise ValueError(
                "pulse['time_ns'], pulse['i_envelope'], pulse['q_envelope'], pulse['SI'], "
                "and pulse['SQ'] must all have the same shape."
            )
        if np.any(np.abs(target_si) > v_max):
            raise ValueError("pulse['SI'] contains values outside the allowed range [-v_max, v_max].")
        if np.any(np.abs(target_sq) > v_max):
            raise ValueError("pulse['SQ'] contains values outside the allowed range [-v_max, v_max].")

        return {
            "time_ns": target_time_ns,
            "tau_ns": target_tau_ns,
            "duration_ns": float(pulse.get("duration_ns", target_si.size * target_tau_ns)),
            "awg_sample_rate_hz": float(pulse["awg_sample_rate_hz"]),
            "i_envelope": target_i_envelope,
            "q_envelope": target_q_envelope,
            "SI": target_si,
            "SQ": target_sq,
            "omega_if_hz": float(pulse["omega_if_hz"]),
            "phase": float(pulse["phase"]),
            "pulse_sequence_segments": pulse.get("pulse_sequence_segments"),
        }

    @staticmethod
    def _target_pulse_segments(target_pulse: dict[str, Any]) -> list[dict[str, Any]]:
        nested_segments = target_pulse.get("pulse_sequence_segments")
        if nested_segments is None:
            return [target_pulse]
        return list(nested_segments)

    @staticmethod
    def _normalize_init_state(init_state: str) -> str:
        normalized = init_state.strip().lower()
        aliases = {
            "z0": "z0",
            "z1": "z1",
            "x+": "x+",
            "x-": "x-",
            "y+": "y+",
            "y-": "y-",
        }
        if normalized not in aliases:
            supported = ", ".join(INIT_STATE_LABELS)
            raise ValueError(
                f"Unsupported init_state '{init_state}'. Supported labels: {supported}."
            )
        return aliases[normalized]

    @staticmethod
    def _normalize_measure_basis(measure_basis: str) -> str:
        normalized = measure_basis.strip().upper()
        if normalized not in MEASURE_BASIS_LABELS:
            supported = ", ".join(MEASURE_BASIS_LABELS)
            raise ValueError(
                f"Unsupported measure_basis '{measure_basis}'. Supported labels: {supported}."
            )
        return normalized

    @staticmethod
    def _sanitize_density_matrix(rho: np.ndarray) -> np.ndarray:
        rho = 0.5 * (rho + rho.conj().T)
        trace = np.trace(rho).real
        if np.isclose(trace, 0.0):
            raise RuntimeError("Density matrix trace vanished during integration.")
        rho = rho / trace
        return rho

    def _sample_readout(self, probabilities: np.ndarray, shotN: int) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        probabilities = np.clip(probabilities, 0.0, None)
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0.0:
            raise RuntimeError("Sampling probabilities are invalid.")
        probabilities /= probabilities.sum()
        counts = self.rng.multinomial(shotN, probabilities)
        return counts.astype(np.float64) / float(shotN)

    def _default_tau_ns(self) -> float:
        if self.params.awg_sample_rate_hz <= 0.0:
            raise ValueError("awg_sample_rate_hz must be positive.")
        return NS_PER_S / self.params.awg_sample_rate_hz

    def _lo_substeps_per_awg_pixel(self, tau_ns: float) -> int:
        if self.params.lo_points_per_period <= 0:
            raise ValueError("lo_points_per_period must be a positive integer.")
        lo_period_ns = 1.0 / self.params.omega_lo_ghz
        dt_target_ns = lo_period_ns / self.params.lo_points_per_period
        return max(1, int(np.ceil(tau_ns / dt_target_ns)))


def simulate_transmon_readout(
    SI: list[float] | None = None,
    SQ: list[float] | None = None,
    tau_ns: float | None = None,
    v_max: float = 5.0,
    shotN: int = 1024,
    params: TransmonParameters | None = None,
    init_state: str = "z0",
    measure_basis: str = "Z",
    pulse: dict[str, Any] | None = None,
) -> dict[str, Any]:
    simulator = TransmonReadoutSimulator(params=params)
    return simulator.simulate_readout(
        pulse=pulse,
        SI=SI,
        SQ=SQ,
        tau_ns=tau_ns,
        v_max=v_max,
        shotN=shotN,
        init_state=init_state,
        measure_basis=measure_basis,
    )
