from __future__ import annotations

from typing import Any

from transmon_simulator import TransmonParameters, simulate_transmon_readout


def simulate_awg_pulse(
    pulse: dict[str, Any],
    shotN: int = 4096,
    v_max: float = 5.0,
    params: TransmonParameters | None = None,
    init_state: str = "z0",
    measure_basis: str = "Z",
) -> dict[str, Any]:
    """
    Simulate the transmon readout produced by an AWG pulse dictionary.

    The input `pulse` is expected to follow the structure returned by
    `envelope.py`, notably containing the pulse envelopes and mixed `SI`/`SQ`.
    """

    return simulate_transmon_readout(
        pulse=pulse,
        v_max=v_max,
        shotN=shotN,
        params=params,
        init_state=init_state,
        measure_basis=measure_basis,
    )


__all__ = ["simulate_awg_pulse"]
