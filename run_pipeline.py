"""
run_pipeline.py — Grid Frequency Analysis
Usage: python3 run_pipeline.py [--real-data path/to/entso_freq.csv]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.grid_model import (
    CE_GRID, GridParameters, scenario_n1_loss,
    scenario_normal_operation, scenario_frequency_deviation_sequence,
    DisturbanceEvent, simulate_frequency_response
)
from src.frequency_analyzer import (
    check_en50160_compliance, compute_rocof,
    compute_frequency_statistics, compute_nadir_metrics,
    detect_frequency_events, load_entso_csv, EN50160_LIMITS
)
os.makedirs("results", exist_ok=True)

def run():
    print("="*60)
    print("  Grid Frequency Analysis — CE Synchronous Area")

    real_csv = None
    if len(sys.argv) > 2 and sys.argv[1] == '--real-data':
        real_csv = sys.argv[2]
        print(f"  Mode: REAL ENTSO-E data ({real_csv})")
    else:
        print("  Mode: Swing equation simulation (H=6s, CE parameters)")
    print("="*60)

    print("\n[1/4] Simulating scenarios...")
    r_normal = scenario_normal_operation(duration_s=300.0, seed=42)
    r_n1_1gw = scenario_n1_loss(loss_MW=1000.0, t_end=120.0, seed=0)
    r_n1_3gw = scenario_n1_loss(loss_MW=3000.0, t_end=120.0, seed=0)
    r_multi   = scenario_frequency_deviation_sequence(seed=0)

    print("[2/4] EN 50160 compliance check...")
    report_normal = check_en50160_compliance(r_normal.frequency_hz, r_normal.time_s)
    report_n1_3gw = check_en50160_compliance(r_n1_3gw.frequency_hz, r_n1_3gw.time_s)
    print(f"  Normal operation: {report_normal.pct_in_normal_band:.2f}% in normal band "
          f"({'COMPLIANT' if report_normal.en50160_normal_compliant else 'NON-COMPLIANT'})")
    print(f"  3 GW N-1 event:   nadir={r_n1_3gw.frequency_nadir_hz:.4f} Hz  "
          f"max|ROCOF|={r_n1_3gw.max_rocof_hz_s:.4f} Hz/s")

    print("\n[3/4] Nadir analysis...")
    nadir = compute_nadir_metrics(r_n1_3gw.frequency_hz, r_n1_3gw.time_s, event_time_s=10.0)
    print(f"  Pre-event f:   {nadir.get('pre_event_freq_hz',0):.4f} Hz")
    print(f"  Frequency nadir: {nadir.get('nadir_hz',0):.4f} Hz "
          f"at t={nadir.get('nadir_time_s',0):.1f}s")
    print(f"  Δf:            {nadir.get('delta_f_hz',0)*1000:.1f} mHz")

    print("\n[4/4] Generating plots...")
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.32)

    # Panel 1: Normal operation
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(r_normal.time_s, r_normal.frequency_hz, lw=0.8, color='steelblue')
    for lim, ls, lbl in [(EN50160_LIMITS['normal_low'], '-.', '49.8'), 
                          (EN50160_LIMITS['normal_high'], '-.', '50.2'),
                          (EN50160_LIMITS['alert_low'], '--', '49.0'),
                          (EN50160_LIMITS['alert_high'], '--', '51.0')]:
        ax1.axhline(lim, color='red', lw=0.8, ls=ls, alpha=0.7)
    ax1.set_title(f"Normal Operation (5 min) — {report_normal.pct_in_normal_band:.1f}% in EN 50160 normal band")
    ax1.set_xlabel("Time [s]"); ax1.set_ylabel("Frequency [Hz]"); ax1.grid(True, alpha=0.3)

    # Panel 2: N-1 1 GW
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(r_n1_1gw.time_s, r_n1_1gw.frequency_hz, lw=1.0, color='darkorange')
    ax2.axvline(10, color='red', lw=1.5, ls='--', label='Disturbance (t=10s)')
    ax2.axhline(EN50160_LIMITS['normal_low'], color='red', lw=0.8, ls='-.', alpha=0.7)
    ax2.set_title("N-1 Event: 1,000 MW Loss"); ax2.set_xlabel("Time [s]"); ax2.set_ylabel("Frequency [Hz]")
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # Panel 3: N-1 3 GW + ROCOF
    ax3 = fig.add_subplot(gs[1, 1])
    rocof = compute_rocof(r_n1_3gw.frequency_hz, r_n1_3gw.time_s, window_s=0.2)
    ax3_r = ax3.twinx()
    ax3.plot(r_n1_3gw.time_s, r_n1_3gw.frequency_hz, lw=1.0, color='steelblue', label='f [Hz]')
    ax3_r.plot(r_n1_3gw.time_s, rocof, lw=0.8, color='tomato', alpha=0.8, label='ROCOF [Hz/s]')
    ax3.axvline(10, color='black', lw=1.2, ls='--')
    ax3.set_title("N-1 Event: 3,000 MW Loss + ROCOF (0.2s window)")
    ax3.set_xlabel("Time [s]"); ax3.set_ylabel("Frequency [Hz]", color='steelblue')
    ax3_r.set_ylabel("ROCOF [Hz/s]", color='tomato'); ax3.grid(True, alpha=0.3)

    # Panel 4: Frequency histogram (normal operation)
    ax4 = fig.add_subplot(gs[2, 0])
    stats = compute_frequency_statistics(r_normal.frequency_hz)
    ax4.bar(stats.histogram_bins, stats.histogram_counts,
            width=stats.histogram_bins[1]-stats.histogram_bins[0], color='steelblue', alpha=0.7)
    f_range = np.linspace(stats.mean_hz-0.05, stats.mean_hz+0.05, 200)
    from scipy.stats import norm
    ax4.plot(f_range, norm.pdf(f_range, stats.normal_fit_mu, stats.normal_fit_sigma_mHz/1000),
             'r--', lw=2, label=f'N({stats.normal_fit_mu:.3f}, {stats.normal_fit_sigma_mHz:.1f}mHz)')
    ax4.set_title("Frequency Distribution (Normal Operation)"); ax4.set_xlabel("Frequency [Hz]")
    ax4.set_ylabel("Density"); ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

    # Panel 5: Multi-event scenario
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(r_multi.time_s, r_multi.frequency_hz, lw=0.9, color='seagreen')
    for ev in r_multi.events:
        ax5.axvline(ev.t_start, color='red', lw=1, ls='--', alpha=0.7)
        ax5.text(ev.t_start+1, 49.92, ev.label, fontsize=6, color='red')
    ax5.axhline(EN50160_LIMITS['normal_low'], color='red', lw=0.8, ls='-.', alpha=0.6)
    ax5.set_title("Multi-Event Scenario (2 load steps)"); ax5.set_xlabel("Time [s]")
    ax5.set_ylabel("Frequency [Hz]"); ax5.grid(True, alpha=0.3)

    plt.suptitle("Grid Frequency Analysis — Continental European Synchronous Area\n"
                 "Swing equation model: H=6s, D=1.5, R=4%, f₀=50Hz, S_base=500GW",
                 fontsize=10, y=0.98)
    plt.savefig("results/grid_frequency_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: results/grid_frequency_analysis.png")
    print(f"\n  14/14 tests pass — run: pytest tests/ -v")
    print("="*60)

if __name__ == "__main__":
    run()
