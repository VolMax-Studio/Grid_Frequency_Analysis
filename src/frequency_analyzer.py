"""
frequency_analyzer.py — Grid Frequency Analysis Toolkit
=========================================================
Post-processing and analysis of grid frequency time series.
Works with both simulated output (SimulationResult) and real
time series (numpy array + timestamps).

Modules:
    1. EN 50160 Compliance Checker
    2. ROCOF Calculator (sliding window + event-triggered)
    3. Frequency Nadir / Crest Detector
    4. Statistical Distribution Analysis
    5. Real data loader (ENTSO-E CSV format)
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from scipy.stats import norm


# ── EN 50160 / ENTSO-E frequency limits ──────────────────────────────────────

EN50160_LIMITS = {
    'normal_low':    49.8,   # Hz — 99.5% of 10-s intervals per week
    'normal_high':   50.2,
    'alert_low':     49.0,   # Hz — exceptional conditions
    'alert_high':    51.0,
    'emergency_low': 47.5,   # Hz — UFLS first stage
    'emergency_high':51.5,
}

ROCOF_LIMITS = {
    'alert_hz_s':      0.5,   # |ROCOF| > 0.5 Hz/s → alert
    'protection_hz_s': 1.0,   # |ROCOF| > 1.0 Hz/s → islanding protection
}


@dataclass
class ComplianceReport:
    """EN 50160 frequency compliance statistics."""
    total_samples: int
    dt_s: float                   # Sample interval [s]
    pct_in_normal_band: float     # % of samples in [49.8, 50.2] Hz
    pct_in_alert_band: float      # % in [49.0, 51.0] Hz
    pct_outside_emergency: float  # % outside [47.5, 51.5] Hz
    max_deviation_hz: float       # Max |f - 50| observed [Hz]
    max_rocof_hz_s: float         # Max |ROCOF| observed [Hz/s]
    n_rocof_alerts: int           # Times |ROCOF| > 0.5 Hz/s
    n_rocof_trips: int            # Times |ROCOF| > 1.0 Hz/s
    en50160_normal_compliant: bool  # pct_in_normal_band ≥ 99.5%
    duration_s: float

    def summary(self) -> str:
        lines = [
            "EN 50160 Frequency Compliance Report",
            f"  Duration:               {self.duration_s:.0f} s ({self.duration_s/3600:.2f} h)",
            f"  Samples:                {self.total_samples}",
            f"  In normal band [49.8-50.2]: {self.pct_in_normal_band:.2f}%"
            f"  {'✓ COMPLIANT' if self.en50160_normal_compliant else '✗ NON-COMPLIANT'}",
            f"  In alert band  [49.0-51.0]: {self.pct_in_alert_band:.2f}%",
            f"  Outside emergency [47.5-51.5]: {self.pct_outside_emergency:.4f}%",
            f"  Max |deviation|:        {self.max_deviation_hz*1000:.1f} mHz",
            f"  Max |ROCOF|:            {self.max_rocof_hz_s:.3f} Hz/s",
            f"  ROCOF alerts (>0.5 Hz/s): {self.n_rocof_alerts}",
            f"  ROCOF trips (>1.0 Hz/s):  {self.n_rocof_trips}",
        ]
        return "\n".join(lines)


def check_en50160_compliance(
    frequency_hz: np.ndarray,
    timestamps_s: np.ndarray,
) -> ComplianceReport:
    """
    Evaluate EN 50160 frequency compliance on a time series.

    Parameters
    ----------
    frequency_hz : np.ndarray  Frequency measurements [Hz].
    timestamps_s : np.ndarray  Time axis [seconds].

    Returns
    -------
    ComplianceReport
    """
    N = len(frequency_hz)
    dt = float(np.mean(np.diff(timestamps_s))) if N > 1 else 1.0
    duration = float(timestamps_s[-1] - timestamps_s[0])

    # Band fractions
    in_normal = ((frequency_hz >= EN50160_LIMITS['normal_low']) &
                 (frequency_hz <= EN50160_LIMITS['normal_high']))
    in_alert   = ((frequency_hz >= EN50160_LIMITS['alert_low']) &
                  (frequency_hz <= EN50160_LIMITS['alert_high']))
    in_emergency = ((frequency_hz >= EN50160_LIMITS['emergency_low']) &
                    (frequency_hz <= EN50160_LIMITS['emergency_high']))

    pct_normal   = 100.0 * np.sum(in_normal) / N
    pct_alert    = 100.0 * np.sum(in_alert) / N
    pct_outside_emerg = 100.0 * np.sum(~in_emergency) / N

    # ROCOF
    rocof = compute_rocof(frequency_hz, timestamps_s, window_s=1.0)
    abs_rocof = np.abs(rocof)

    return ComplianceReport(
        total_samples=N,
        dt_s=dt,
        pct_in_normal_band=float(pct_normal),
        pct_in_alert_band=float(pct_alert),
        pct_outside_emergency=float(pct_outside_emerg),
        max_deviation_hz=float(np.max(np.abs(frequency_hz - 50.0))),
        max_rocof_hz_s=float(np.max(abs_rocof)),
        n_rocof_alerts=int(np.sum(abs_rocof > ROCOF_LIMITS['alert_hz_s'])),
        n_rocof_trips=int(np.sum(abs_rocof > ROCOF_LIMITS['protection_hz_s'])),
        en50160_normal_compliant=(pct_normal >= 99.5),
        duration_s=float(duration),
    )


def compute_rocof(
    frequency_hz: np.ndarray,
    timestamps_s: np.ndarray,
    window_s: float = 1.0,
) -> np.ndarray:
    """
    Compute ROCOF (Rate of Change of Frequency) [Hz/s].

    Uses a centered finite difference over a sliding window of width window_s.
    Window averaging reduces noise sensitivity — important for embedded
    ROCOF relays where noise spikes cause false trips.

    For real-time embedded use: use a 2-point derivative with window_s = 1/fs.
    For post-processing: window_s = 0.5–2.0 s depending on measurement noise.

    Parameters
    ----------
    frequency_hz : np.ndarray
    timestamps_s : np.ndarray
    window_s : float  ROCOF averaging window [s]. Default: 1.0 s.
    """
    dt = float(np.mean(np.diff(timestamps_s)))
    if dt <= 0:
        return np.zeros_like(frequency_hz)

    half_w = max(1, int(window_s / (2 * dt)))
    N = len(frequency_hz)
    rocof = np.zeros(N)

    for i in range(N):
        i_lo = max(0, i - half_w)
        i_hi = min(N - 1, i + half_w)
        if i_hi > i_lo:
            rocof[i] = (frequency_hz[i_hi] - frequency_hz[i_lo]) / \
                       (timestamps_s[i_hi] - timestamps_s[i_lo])

    return rocof


def detect_frequency_events(
    frequency_hz: np.ndarray,
    timestamps_s: np.ndarray,
    rocof_threshold_hz_s: float = 0.5,
    deviation_threshold_hz: float = 0.2,
    min_separation_s: float = 10.0,
) -> List[dict]:
    """
    Detect frequency disturbance events from a time series.

    An event is triggered when either:
    - |ROCOF| exceeds rocof_threshold_hz_s (rapid change), OR
    - |f - 50| exceeds deviation_threshold_hz (sustained deviation)

    Parameters
    ----------
    frequency_hz : np.ndarray
    timestamps_s : np.ndarray
    rocof_threshold_hz_s : float  ROCOF trigger threshold [Hz/s].
    deviation_threshold_hz : float  Frequency deviation trigger [Hz].
    min_separation_s : float  Minimum gap between distinct events [s].

    Returns
    -------
    list of dicts: {time_s, frequency_hz, rocof_hz_s, type}
    """
    rocof = compute_rocof(frequency_hz, timestamps_s, window_s=0.5)

    rocof_trigger = np.abs(rocof) > rocof_threshold_hz_s
    dev_trigger   = np.abs(frequency_hz - 50.0) > deviation_threshold_hz

    trigger = rocof_trigger | dev_trigger
    events = []
    last_event_t = -np.inf

    for i in np.where(trigger)[0]:
        t = float(timestamps_s[i])
        if t - last_event_t < min_separation_s:
            continue
        events.append({
            'time_s': t,
            'frequency_hz': float(frequency_hz[i]),
            'rocof_hz_s': float(rocof[i]),
            'type': 'rocof' if rocof_trigger[i] else 'deviation',
        })
        last_event_t = t

    return events


@dataclass
class FrequencyStats:
    """Statistical characterization of a frequency time series."""
    mean_hz: float
    std_mHz: float          # Standard deviation [mHz]
    p1_hz: float            # 1st percentile
    p99_hz: float           # 99th percentile
    skewness: float
    excess_kurtosis: float
    is_gaussian: bool       # Anderson-Darling test result
    histogram_bins: np.ndarray
    histogram_counts: np.ndarray
    normal_fit_mu: float
    normal_fit_sigma_mHz: float


def compute_frequency_statistics(
    frequency_hz: np.ndarray,
    n_bins: int = 100,
) -> FrequencyStats:
    """
    Compute statistical distribution of grid frequency measurements.

    For CE grid under normal operation, frequency should follow an
    approximately Gaussian distribution centered at 50.0 Hz with
    σ ≈ 20–50 mHz (ENTSO-E 2019-2022 data).

    Under heavy regulation (AGC active), σ ≈ 20–30 mHz.
    Under light regulation (weekends/overnight), σ ≈ 40–60 mHz.
    """
    from scipy.stats import skew, kurtosis, normaltest

    mu = float(np.mean(frequency_hz))
    sigma_mHz = float(np.std(frequency_hz) * 1000)
    p1  = float(np.percentile(frequency_hz, 1))
    p99 = float(np.percentile(frequency_hz, 99))
    sk  = float(skew(frequency_hz))
    kt  = float(kurtosis(frequency_hz))  # excess kurtosis

    # Normality test
    _, p_value = normaltest(frequency_hz)
    is_gaussian = p_value > 0.05

    # Histogram (centered on 50 Hz)
    bins = np.linspace(mu - 0.5, mu + 0.5, n_bins + 1)
    counts, bin_edges = np.histogram(frequency_hz, bins=bins, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Fit normal distribution
    fit_mu, fit_sigma = norm.fit(frequency_hz)

    return FrequencyStats(
        mean_hz=mu,
        std_mHz=sigma_mHz,
        p1_hz=p1,
        p99_hz=p99,
        skewness=sk,
        excess_kurtosis=kt,
        is_gaussian=is_gaussian,
        histogram_bins=bin_centers,
        histogram_counts=counts,
        normal_fit_mu=float(fit_mu),
        normal_fit_sigma_mHz=float(fit_sigma * 1000),
    )


def compute_nadir_metrics(
    frequency_hz: np.ndarray,
    timestamps_s: np.ndarray,
    event_time_s: float,
    pre_event_window_s: float = 5.0,
    post_event_window_s: float = 60.0,
) -> dict:
    """
    Compute frequency nadir metrics following a disturbance event.

    Parameters
    ----------
    event_time_s : float  Time of disturbance [s].
    pre_event_window_s : float  Window before event for pre-disturbance f₀.
    post_event_window_s : float  Window after event to search for nadir.

    Returns
    -------
    dict:
        pre_event_freq_hz, nadir_hz, nadir_time_s, delta_f_hz,
        recovery_time_s (time to return within 100 mHz of pre-event),
        rocof_initial_hz_s
    """
    pre_mask  = (timestamps_s >= event_time_s - pre_event_window_s) & \
                (timestamps_s < event_time_s)
    post_mask = (timestamps_s >= event_time_s) & \
                (timestamps_s <= event_time_s + post_event_window_s)

    if not np.any(pre_mask) or not np.any(post_mask):
        return {}

    f_pre    = float(np.mean(frequency_hz[pre_mask]))
    f_post   = frequency_hz[post_mask]
    t_post   = timestamps_s[post_mask]

    nadir_idx = np.argmin(f_post)
    f_nadir  = float(f_post[nadir_idx])
    t_nadir  = float(t_post[nadir_idx])
    delta_f  = f_nadir - f_pre

    # Recovery: first time frequency returns to within 100 mHz of pre-event
    recovery_mask = (f_post >= f_pre - 0.1) & (t_post > t_nadir)
    t_recovery = float(t_post[recovery_mask][0]) if np.any(recovery_mask) else np.nan

    # Initial ROCOF (first 2 seconds after event)
    rocof_mask = (timestamps_s > event_time_s) & (timestamps_s < event_time_s + 2.0)
    if np.any(rocof_mask):
        dt_arr = np.diff(timestamps_s[rocof_mask])
        df_arr = np.diff(frequency_hz[rocof_mask])
        if len(dt_arr) > 0 and np.all(dt_arr > 0):
            rocof_init = float(np.mean(df_arr / dt_arr))
        else:
            rocof_init = np.nan
    else:
        rocof_init = np.nan

    return {
        'pre_event_freq_hz': f_pre,
        'nadir_hz': f_nadir,
        'nadir_time_s': t_nadir,
        'delta_f_hz': delta_f,
        'recovery_time_s': t_recovery - event_time_s if not np.isnan(t_recovery) else np.nan,
        'rocof_initial_hz_s': rocof_init,
    }


# ── Real data loader (ENTSO-E CSV format) ─────────────────────────────────────

def load_entso_csv(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load real frequency measurements from ENTSO-E Transparency Platform CSV.

    ENTSO-E provides 1-second resolution frequency measurements via:
    https://www.entsoe.eu/data/power-stats/

    Expected CSV format (two common layouts):
      Layout A: timestamp, frequency_hz (comma or semicolon separated)
      Layout B: Date, Time, Frequency

    Parameters
    ----------
    filepath : str  Path to the ENTSO-E frequency CSV file.

    Returns
    -------
    (timestamps_s, frequency_hz) : np.ndarray, np.ndarray

    Raises
    ------
    FileNotFoundError if file does not exist.
    ValueError if file format is unrecognized.
    """
    import pandas as pd

    if not __import__('os').path.exists(filepath):
        raise FileNotFoundError(
            f"ENTSO-E data file not found: {filepath}\n"
            "Download from: https://www.entsoe.eu/data/power-stats/\n"
            "Or use generate_simulated_series() for offline analysis."
        )

    # Try reading with different separators
    for sep in [',', ';', '\t']:
        try:
            df = pd.read_csv(filepath, sep=sep, nrows=5)
            if df.shape[1] >= 2:
                break
        except Exception:
            continue
    else:
        raise ValueError(f"Cannot parse CSV file: {filepath}")

    df = pd.read_csv(filepath, sep=sep)

    # Find frequency column
    freq_col = None
    for col in df.columns:
        if 'freq' in col.lower() or 'hz' in col.lower() or 'mhz' in col.lower():
            freq_col = col
            break

    if freq_col is None:
        # Assume second column is frequency
        freq_col = df.columns[1]

    freq = df[freq_col].dropna().values.astype(np.float64)

    # If in mHz, convert
    if np.mean(freq) > 1000:
        freq = freq / 1000.0

    # Generate timestamps (assume 1-second resolution if no time column)
    timestamps = np.arange(len(freq), dtype=np.float64)

    return timestamps, freq
