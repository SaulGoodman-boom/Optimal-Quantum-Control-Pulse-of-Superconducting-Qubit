from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import dynamiqs as dq
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


NS_PER_S = 1e9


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
    - SI/SQ inputs are treated exactly as requested by the user: their values
      are inserted directly into Omega_1(t).
    - The finite-shot readout returns empirical averages p0, p1, pleak after
      multinomial sampling with `shotN` repetitions.
    """

    def __init__(self, params: TransmonParameters | None = None) -> None:
        self.params = params or TransmonParameters()
        self.rng = np.random.default_rng(self.params.random_seed)
        self._model = self._build_model()

    def simulate_readout(
        self,
        SI: list[float],
        SQ: list[float],
        tau_ns: float | None = None,
        v_max: float = 5.0,
        shotN: int = 1024,
    ) -> dict[str, Any]:
        if len(SI) != len(SQ):
            raise ValueError("SI and SQ must have the same length.")
        if not SI:
            raise ValueError("SI and SQ must be non-empty lists.")
        if v_max <= 0.0:
            raise ValueError("v_max must be positive.")
        if shotN <= 0:
            raise ValueError("shotN must be a positive integer.")
        if tau_ns is None:
            tau_ns = self._default_tau_ns()
        if tau_ns <= 0.0:
            raise ValueError("tau_ns must be positive.")

        si = np.asarray(SI, dtype=np.float64)
        sq = np.asarray(SQ, dtype=np.float64)
        if np.any(np.abs(si) > v_max):
            raise ValueError("SI contains values outside the allowed range [-v_max, v_max].")
        if np.any(np.abs(sq) > v_max):
            raise ValueError("SQ contains values outside the allowed range [-v_max, v_max].")

        drive = self._build_drive_waveforms(si, sq, tau_ns)
        rho_final = self._solve_master_equation(drive["omega"], drive["dt_ns"])

        ideal_pops = self._final_populations(rho_final)
        shot_pops = self._sample_readout(ideal_pops, shotN)

        return {
            "p0": shot_pops[0],
            "p1": shot_pops[1],
            "pleak": shot_pops[2],
            "ideal_p0": ideal_pops[0],
            "ideal_p1": ideal_pops[1],
            "ideal_pleak": ideal_pops[2],
            "time_ns": drive["time_ns"],
            "omega_drive": drive["omega"],
            "awg_time_ns": drive["awg_time_ns"],
            "SI_awg": drive["si_awg"],
            "SQ_awg": drive["sq_awg"],
            "si_hold": drive["si_hold"],
            "sq_hold": drive["sq_hold"],
            # Backward-compatible aliases retained for existing notebook cells.
            "si_smooth": drive["si_hold"],
            "sq_smooth": drive["sq_hold"],
            "rho_final": rho_final,
        }

    def _build_model(self) -> dict[str, Any]:
        ec = self._infer_ec_rad_per_ns(
            ghz_to_rad_per_ns(self.params.omega_q_ghz),
            self.params.ej_over_ec,
        )
        ej = self.params.ej_over_ec * ec

        charge_indices = np.arange(
            -self.params.charge_cutoff,
            self.params.charge_cutoff + 1,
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

        rho0 = np.zeros((levels, levels), dtype=np.complex128)
        rho0[0, 0] = 1.0

        return {
            "h0": h0,
            "n_op": n_op,
            "collapse_0": collapse_ops[0],
            "collapse_1": collapse_ops[1],
            "rho0": rho0,
            "h0_q": dq.asqarray(jnp.asarray(h0)),
            "n_op_q": dq.asqarray(jnp.asarray(n_op)),
            "collapse_q": [dq.asqarray(jnp.asarray(op)) for op in collapse_ops],
            "rho0_q": dq.asqarray(jnp.asarray(rho0)),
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
            rho0=self._model["rho0_q"],
            tsave=jnp.asarray([times[0], times[-1]]),
            options=dq.Options(save_states=False, progress_meter=False),
        )
        rho = np.asarray(result.final_state.to_jax())
        return self._sanitize_density_matrix(rho)

    @staticmethod
    def _sanitize_density_matrix(rho: np.ndarray) -> np.ndarray:
        rho = 0.5 * (rho + rho.conj().T)
        trace = np.trace(rho).real
        if np.isclose(trace, 0.0):
            raise RuntimeError("Density matrix trace vanished during integration.")
        rho = rho / trace
        return rho

    @staticmethod
    def _final_populations(rho_final: np.ndarray) -> np.ndarray:
        diagonal = np.clip(np.real(np.diag(rho_final)), 0.0, None).astype(np.float64)
        total_population = diagonal.sum()
        if not np.isfinite(total_population) or total_population <= 0.0:
            raise RuntimeError("Final-state populations are invalid.")
        diagonal /= total_population

        p0 = diagonal[0] if diagonal.size > 0 else 0.0
        p1 = diagonal[1] if diagonal.size > 1 else 0.0
        pleak = float(np.clip(diagonal[2:].sum(), 0.0, 1.0))

        probabilities = np.asarray([p0, p1, pleak], dtype=np.float64)
        probabilities = np.clip(probabilities, 0.0, None)
        probabilities /= probabilities.sum()
        return probabilities

    def _sample_readout(self, probabilities: np.ndarray, shotN: int) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=np.float64)
        probabilities = np.clip(probabilities, 0.0, None)
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0.0:
            raise RuntimeError("Sampling probabilities are invalid.")
        probabilities /= probabilities.sum()
        counts = self.rng.multinomial(shotN, probabilities)
        return counts.astype(np.float64) / float(shotN)

    @staticmethod
    def _infer_ec_rad_per_ns(omega_q_rad_per_ns: float, ej_over_ec: float) -> float:
        if ej_over_ec <= 0.0:
            raise ValueError("ej_over_ec must be positive.")
        return omega_q_rad_per_ns / (np.sqrt(8.0 * ej_over_ec) - 1.0)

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
    SI: list[float],
    SQ: list[float],
    tau_ns: float | None = None,
    v_max: float = 5.0,
    shotN: int = 1024,
    params: TransmonParameters | None = None,
) -> dict[str, Any]:
    simulator = TransmonReadoutSimulator(params=params)
    return simulator.simulate_readout(
        SI=SI,
        SQ=SQ,
        tau_ns=tau_ns,
        v_max=v_max,
        shotN=shotN,
    )
