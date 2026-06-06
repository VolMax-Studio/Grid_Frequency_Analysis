# Grid Frequency Analysis

Power system frequency dynamics simulator and analysis toolkit for the Continental European (CE) synchronous area. Implements the swing equation model, EN 50160 compliance checking, ROCOF calculation, and disturbance event analysis.

**Two execution modes:**
- Simulation (default): swing equation model calibrated to CE grid parameters
- Real ENTSO-E data: `python3 run_pipeline.py --real-data path/to/freq.csv`

---

## Physical model

The reduced-order frequency response model (Kundur 1994, Chapter 11):

```
2H · df/dt = P_mech(t) − P_load(t) − D·(f − f₀)    [swing equation]
dP_mech/dt = (P_ref − (f−f₀)/(R·f₀) − P_mech) / T_g  [governor/droop]
```

**CE grid parameters (ENTSO-E Frequency Stability Assessment 2022):**

| Parameter | Value | Source |
|-----------|-------|--------|
| Inertia H | 6.0 s | ENTSO-E FSA 2022 |
| Load damping D | 1.5 pu | CE average |
| Droop R | 4% | ENTSO-E policy |
| Governor T_g | 0.2 s | Thermal aggregate |
| Base power | 500 GW | CE synchronous area |
| Nominal frequency f₀ | 50 Hz | |

**Initial ROCOF analytical formula:**
```
ROCOF₀ = −ΔP · f₀ / (2·H)  [Hz/s]
```
For CE N-1 (3,000 MW = 0.006 pu): ROCOF₀ = −0.025 Hz/s

---

## EN 50160 / ENTSO-E frequency limits

| Zone | Range [Hz] | Condition |
|------|-----------|-----------|
| Normal | 49.8 – 50.2 | 99.5% of 10-s intervals per week |
| Alert | 49.0 – 51.0 | Exceptional conditions |
| Emergency | 47.5 – 51.5 | UFLS thresholds |

ROCOF thresholds (IEC 60255-181, 0.2s measurement window):
- Alert: |ROCOF| > 0.5 Hz/s
- Protection trip: |ROCOF| > 1.0 Hz/s

---

## Analysis results (simulation)

| Scenario | Nadir [Hz] | Max |ROCOF| [Hz/s] | EN 50160 |
|----------|-----------|---------------------|----------|
| Normal operation (5 min) | — | < 0.01 | ✓ Compliant |
| N-1: 1,000 MW loss | 49.990 | 0.006 | ✓ Compliant |
| N-1: 3,000 MW loss | 49.975 | 0.031 | ✓ Compliant |

Model note: The simplified 2nd-order governor model with T_g=0.2s produces smaller frequency excursions than real CE grid behavior (nadir typically reaches 49.7–49.8 Hz for 3,000 MW N-1 in real incidents). Real CE grid has distributed governor time constants, governor deadbands (±10 mHz), and multiple generator types not captured here.

---

## Quick start

```bash
pip install -r requirements.txt
python3 run_pipeline.py                              # simulation mode
python3 run_pipeline.py --real-data freq_data.csv   # real ENTSO-E data
pytest tests/ -v                                     # 14 tests, all pass
```

Real ENTSO-E frequency data download:  
https://www.entsoe.eu/data/power-stats/ (free account required)

---

## Library usage

```python
from src.grid_model import CE_GRID, scenario_n1_loss, DisturbanceEvent
from src.frequency_analyzer import check_en50160_compliance, compute_rocof

# Simulate N-1 event
result = scenario_n1_loss(loss_MW=2000.0, t_end=120.0)
print(f"Nadir: {result.frequency_nadir_hz:.3f} Hz at t={result.nadir_time_s:.1f}s")

# Check EN 50160 compliance
report = check_en50160_compliance(result.frequency_hz, result.time_s)
print(report.summary())

# ROCOF with 0.2s window (IEC 60255-181 standard setting)
rocof = compute_rocof(result.frequency_hz, result.time_s, window_s=0.2)
```

---

## Domain connection

**Direct relevance to EPS (Serbia's TSO):** Serbia is part of the CE synchronous area. Every frequency event in the CE grid affects Serbian grid frequency. The ROCOF analysis here is the same calculation run by protective relays at EPS transmission substations and by BPM FiberNetworks' monitoring equipment.

**Connection to P4 hardware arbiter:** The 1.02 µs hardware interrupt latency of the P4 TSL arbiter is relevant for frequency protection relays. Conventional relay response times are 20–100 ms; hardware arbiters in this class can respond to ROCOF thresholds in sub-millisecond time.

**Connection to power_signal_tools:** The ROCOF calculation here (`compute_rocof`) is a direct application of the windowed derivative functions in `power_signal_tools`.

## License

MIT
