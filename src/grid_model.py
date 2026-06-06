"""
grid_model.py — Continental European Grid Frequency Dynamics Simulator
=======================================================================
Implements the reduced-order power system frequency model (single-machine
equivalent) using the swing equation with governor/droop response.

Physical model
--------------
The swing equation governs the rate of change of frequency (ROCOF):

    2H * df/dt = P_mech(t) - P_load(t) - D*(f(t) - f₀)

where:
    H     = system inertia constant [seconds]
    f     = system frequency [Hz]
    f₀    = nominal frequency [Hz] = 50 Hz
    P_mech = total mechanical power from generators [pu on system base]
    P_load = total electrical load [pu]
    D     = load damping coefficient [pu/Hz] (frequency-dependent load)

Primary frequency response (governor/droop):
    dP_mech/dt = (ΔP_ref - (f - f₀)/(R*f₀) - P_mech) / T_g

where:
    R     = governor droop [pu/pu, dimensionless]
    T_g   = governor time constant [seconds]
    ΔP_ref = reference power setpoint change (AGC/LFC)

Initial ROCOF (analytic, before governor acts):
    ROCOF₀ = -ΔP * f₀ / (2*H)    [Hz/s]

For CE grid: H=6s, f₀=50Hz, ΔP=0.10pu → ROCOF₀ = -0.417 Hz/s

Continental European Grid Parameters (ENTSO-E, 2019-2023)
----------------------------------------------------------
Total installed capacity: ~500 GW
System inertia H: 5–7 seconds (declining with more inverter-based generation)
Reference value used: H = 6.0 s (ENTSO-E Frequency Stability Assessment 2022)
Droop R: 0.04 (4% — standard European setting per ENTSO-E policy)
Governor time constant T_g: 0.1–0.5 s (thermal), 0.01–0.1 s (hydro)
Load damping D: 1.0–2.0 pu (1.5 used as CE average)
Maximum credible loss (N-1): 3,000 MW = 0.006 pu on 500 GW base

EN 50160 frequency limits for CE synchronous area:
    Normal operation (99.5% of 10-second intervals per week):
        47.5 Hz ≤ f ≤ 51.5 Hz
    Extended range: 47.0 Hz minimum (under-frequency load shedding)
    ROCOF thresholds for protection:
        Stage 1: |ROCOF| > 0.5 Hz/s → alert
        Stage 2: |ROCOF| > 1.0 Hz/s → islanding protection

References
----------
ENTSO-E (2022). Continental Europe Frequency Stability Assessment.
https://eepublicdownloads.entsoe.eu/clean-documents/

Kundur, P. (1994). Power System Stability and Control. McGraw-Hill.
Chapter 11: Frequency and Voltage Regulation.

Anderson, P.M. & Fouad, A.A. (2003). Power System Control and Stability.
IEEE Press / Wiley.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from scipy.integrate import solve_ivp


@dataclass
class GridParameters:
    """Power system frequency response parameters (single-machine equivalent)."""
    H: float = 6.0          # Inertia constant [s]. CE 2022: 5.5–7.0 s
    D: float = 1.5          # Load damping [pu/pu]. CE typical: 1.0–2.0
    R: float = 0.04         # Governor droop [pu/pu]. CE standard: 4%
    T_g: float = 0.20       # Governor time constant [s]. Thermal: 0.1–0.5 s
    f0: float = 50.0        # Nominal frequency [Hz]
    S_base_GW: float = 500.0  # System base power [GW] (CE synchronous area ≈ 500 GW)

    # Frequency limits (EN 50160 / ENTSO-E)
    f_normal_low:  float = 49.8   # Normal deadband lower [Hz]
    f_normal_high: float = 50.2   # Normal deadband upper [Hz]
    f_alert_low:   float = 49.0   # Alert range lower [Hz]
    f_alert_high:  float = 51.0   # Alert range upper [Hz]
    f_emergency_low: float = 47.5  # Emergency lower (UFLS threshold) [Hz]
    f_emergency_high: float = 51.5 # Emergency upper [Hz]

    rocof_alert_hz_s: float = 0.5   # ROCOF alert threshold [Hz/s]
    rocof_protection_hz_s: float = 1.0  # ROCOF protection trip threshold [Hz/s]


# Default CE grid parameters
CE_GRID = GridParameters()

# Serbia / Balkans specifics (ENTSO-E CE synchronous area)
# Serbia is part of the CE area; RES2 region with thermal/hydro mix
SERBIA_GRID = GridParameters(
    H=5.8,    # Slightly lower H: Serbia has significant thermal units but lower total inertia
    D=1.3,
    R=0.04,
    T_g=0.25,
    f0=50.0,
    S_base_GW=500.0,  # Still CE base
)


@dataclass
class DisturbanceEvent:
    """A power imbalance event (generation loss or load step)."""
    t_start: float       # Event start time [s]
    delta_P_pu: float    # Power imbalance [pu on S_base] (negative = gen loss)
    duration_s: float = np.inf   # How long disturbance lasts (inf = permanent)
    label: str = "event"

    @property
    def delta_P_MW(self) -> float:
        """Power imbalance in MW (CE base 500 GW)."""
        return self.delta_P_pu * 500_000.0


@dataclass
class SimulationResult:
    """Output of a frequency response simulation."""
    time_s: np.ndarray          # Time axis [s]
    frequency_hz: np.ndarray    # System frequency [Hz]
    rocof_hz_s: np.ndarray      # Rate of change of frequency [Hz/s]
    P_mech_pu: np.ndarray       # Mechanical power [pu]
    P_load_pu: np.ndarray       # Load power [pu]
    events: List[DisturbanceEvent]
    params: GridParameters

    @property
    def frequency_nadir_hz(self) -> float:
        """Minimum frequency reached [Hz]."""
        return float(np.min(self.frequency_hz))

    @property
    def nadir_time_s(self) -> float:
        """Time of frequency nadir [s]."""
        return float(self.time_s[np.argmin(self.frequency_hz)])

    @property
    def max_rocof_hz_s(self) -> float:
        """Maximum |ROCOF| observed [Hz/s]."""
        return float(np.max(np.abs(self.rocof_hz_s)))

    @property
    def initial_rocof_hz_s(self) -> float:
        """Initial ROCOF immediately after first disturbance [Hz/s]."""
        if not self.events:
            return 0.0
        t0 = self.events[0].t_start
        # ROCOF in the first 0.5 seconds after event
        mask = (self.time_s > t0) & (self.time_s < t0 + 0.5)
        if not np.any(mask):
            return 0.0
        return float(np.mean(self.rocof_hz_s[mask]))

    def steady_state_frequency_hz(self, window_s: float = 5.0) -> float:
        """Steady-state frequency after all governors have responded [Hz]."""
        return float(np.mean(self.frequency_hz[-int(window_s / (self.time_s[1]-self.time_s[0])):]))


def simulate_frequency_response(
    events: List[DisturbanceEvent],
    params: GridParameters = CE_GRID,
    t_start: float = 0.0,
    t_end: float = 120.0,
    dt: float = 0.01,
    add_noise: bool = True,
    noise_std_mHz: float = 10.0,
    seed: int = 42,
) -> SimulationResult:
    """
    Simulate grid frequency dynamics using the swing equation with governor.

    State vector: [f, P_mech]
    - f:      system frequency [Hz]
    - P_mech: total mechanical power [pu]

    ODE system:
        df/dt     = (P_mech - P_load(t) - D*(f - f0)) * f0 / (2*H)
        dPm/dt    = (P_ref(t) - (f-f0)/(R*f0) - P_mech) / T_g

    Parameters
    ----------
    events : list of DisturbanceEvent
        Power imbalance events to simulate.
    params : GridParameters
        System parameters.
    t_start, t_end : float
        Simulation window [s].
    dt : float
        Output time resolution [s]. ODE solver uses adaptive step.
    add_noise : bool
        Add stochastic load fluctuation (Gaussian, std = noise_std_mHz).
    noise_std_mHz : float
        Frequency noise standard deviation [mHz]. CE typical: 10–30 mHz.
    seed : int

    Returns
    -------
    SimulationResult
    """
    rng = np.random.default_rng(seed)

    def P_load_at_t(t: float) -> float:
        """Total load power at time t [pu], including event disturbances."""
        P = 1.0  # Nominal load = 1.0 pu
        for ev in events:
            if t >= ev.t_start:
                if t < ev.t_start + ev.duration_s:
                    if ev.delta_P_pu < 0:  # generation loss → load exceeds generation
                        P += abs(ev.delta_P_pu)
                    # If load loss: not handled here (separate from gen loss)
        return P

    def P_gen_ref_at_t(t: float) -> float:
        """Reference generation setpoint at time t [pu]."""
        P = 1.0
        for ev in events:
            if t >= ev.t_start:
                if t < ev.t_start + ev.duration_s:
                    if ev.delta_P_pu < 0:
                        P -= abs(ev.delta_P_pu)  # generator tripped
        return P

    def swing_eq(t: float, y: np.ndarray) -> np.ndarray:
        f, P_mech = y[0], y[1]
        P_load = P_load_at_t(t)
        P_ref  = P_gen_ref_at_t(t)
        delta_f = f - params.f0

        # Swing equation
        df_dt = (P_mech - P_load - params.D * delta_f / params.f0) * params.f0 / (2 * params.H)

        # Governor response (first-order droop)
        governor_correction = -delta_f / (params.R * params.f0)
        dPm_dt = (P_ref + governor_correction - P_mech) / params.T_g

        return [df_dt, dPm_dt]

    # Initial conditions: steady state
    y0 = [params.f0, 1.0]

    # Solve ODE
    t_eval = np.arange(t_start, t_end, dt)
    sol = solve_ivp(
        swing_eq,
        t_span=(t_start, t_end),
        y0=y0,
        t_eval=t_eval,
        method='RK45',
        rtol=1e-6,
        atol=1e-8,
    )

    f_sim = sol.y[0]
    Pm_sim = sol.y[1]
    t_sim = sol.t

    # Add stochastic frequency fluctuation (ambient load noise)
    if add_noise and noise_std_mHz > 0:
        noise = rng.normal(0, noise_std_mHz * 1e-3, len(f_sim))
        # Smooth noise: don't add instantaneous jumps to the ODE output
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, 0.5, btype='low', fs=1/dt, output='sos')
        noise = sosfiltfilt(sos, noise)
        f_sim = f_sim + noise

    # Compute ROCOF from finite difference
    rocof = np.gradient(f_sim, t_sim)

    # Build P_load array
    P_load_arr = np.array([P_load_at_t(t) for t in t_sim])

    return SimulationResult(
        time_s=t_sim,
        frequency_hz=f_sim,
        rocof_hz_s=rocof,
        P_mech_pu=Pm_sim,
        P_load_pu=P_load_arr,
        events=events,
        params=params,
    )


# ── Standard CE disturbance scenarios ────────────────────────────────────────

def scenario_n1_loss(
    loss_MW: float = 1000.0,
    params: GridParameters = CE_GRID,
    t_end: float = 120.0,
    seed: int = 42,
) -> SimulationResult:
    """
    N-1 contingency: sudden loss of a large generator.
    CE maximum credible loss (N-1 criterion): ~3,000 MW.

    Parameters
    ----------
    loss_MW : float  Generator loss [MW]. CE N-1 max ≈ 3,000 MW.
    """
    delta_pu = -loss_MW / (params.S_base_GW * 1000)
    events = [DisturbanceEvent(t_start=10.0, delta_P_pu=delta_pu,
                                label=f"Gen loss {loss_MW:.0f} MW")]
    return simulate_frequency_response(events, params, t_end=t_end, seed=seed)


def scenario_normal_operation(
    duration_s: float = 300.0,
    params: GridParameters = CE_GRID,
    seed: int = 42,
) -> SimulationResult:
    """
    Normal grid operation: no disturbances, stochastic load fluctuation only.
    Frequency should stay within ±200 mHz most of the time (EN 50160 normal range).
    """
    return simulate_frequency_response([], params, t_end=duration_s,
                                        noise_std_mHz=25.0, seed=seed)


def scenario_frequency_deviation_sequence(
    params: GridParameters = CE_GRID,
    seed: int = 42,
) -> SimulationResult:
    """
    Multi-event scenario: moderate load steps and recovery.
    Models typical daily grid operation with secondary frequency regulation.
    """
    events = [
        DisturbanceEvent(t_start=30.0,  delta_P_pu=-0.004, duration_s=15.0,
                          label="Load step +2 GW"),
        DisturbanceEvent(t_start=80.0,  delta_P_pu=-0.003, duration_s=20.0,
                          label="Gen ramp down 1.5 GW"),
    ]
    return simulate_frequency_response(events, params, t_end=200.0, seed=seed)
