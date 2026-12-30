"""Evaluate theoretical capacity, core scheduler, and simulation metrics.

Usage:
    python evaluate.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.capacity import (
    compute_joint_capacity_table,
    compute_switching_slopes,
    solve_dynamic_capacity_enum,
    solve_dynamic_capacity_lp,
    solve_fixed_capacity,
)
from src.profiles import load_profiles
from src.scheduler import (
    OnlineJointScheduler,
    compute_saturation_bandwidth,
    solve_ofdma_kkt,
    solve_ofdma_scipy,
)

REPO_ROOT = Path(__file__).resolve().parent


def mean_ci95(values: np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    mean = float(np.mean(arr))
    if arr.size <= 1:
        return mean, 0.0
    sd = float(np.std(arr, ddof=1))
    tcrit = float(scipy_stats.t.ppf(0.975, df=arr.size - 1))
    return mean, tcrit * sd / math.sqrt(arr.size)


def evaluate_capacity(gpu_dir: Path, sim_dir: Path) -> None:
    profiles = load_profiles(gpu_dir)
    a_max = max(p.accuracy for p in profiles)
    slots_per_s = 1000.0 / profiles[0].slot_duration_ms

    print("1. Measured GPU Model Profiles (tau=20 ms, P95, g=1.0 ms)")
    print("-" * 78)
    print(f"{'Model':<14} {'Acc (%)':>9} {'Loss (pp)':>10} {'B_m':>5} {'Cap (t/s)':>10} {'Seq':<12} {'P95 (ms)':>9}")
    for p in profiles:
        print(
            f"{p.display_name:<14} {p.accuracy*100:9.3f} {p.loss*100:10.3f} "
            f"{p.capacity:5d} {p.capacity*slots_per_s:10.1f} {str(list(p.best_sequence)):<12} {p.latency_at_cap_ms:9.2f}"
        )

    print("\n2. Accuracy-Constrained Capacity (LP vs. Two-Model Enumeration)")
    print("-" * 78)
    print(f"{'Budget':>8} {'A_min (%)':>10} {'C_fixed':>9} {'C_dyn':>9} {'Gain (%)':>9} {'Mixture':<13} {'|LP-Enum|':>10}")
    for delta_pp in (0.15, 0.25, 0.35):
        a_min = round(a_max - delta_pp / 100.0, 8)
        fx = solve_fixed_capacity(profiles, a_min)
        lp = solve_dynamic_capacity_lp(profiles, a_min)
        en = solve_dynamic_capacity_enum(profiles, a_min)
        diff = abs(lp["capacity_per_slot"] - en["capacity_per_slot"])
        assert diff < 1e-9, f"LP vs enumeration mismatch: {diff}"

        c_fx = fx["capacity_per_slot"] * slots_per_s
        c_dy = lp["capacity_per_slot"] * slots_per_s
        gain = 100.0 * (c_dy - c_fx) / c_fx
        print(
            f"{delta_pp:6.2f}pp {a_min*100:10.3f} {c_fx:9.2f} {c_dy:9.2f} "
            f"{gain:9.2f} {lp['mixture']:<13} {diff:10.1e}"
        )

    recomp = compute_joint_capacity_table(profiles, mc_samples=50_000, seed=9999)
    saved = pd.read_csv(sim_dir / "joint_capacity.csv")
    saved_main = saved[saved["profile_variant"] == "frozen_primary_host_p95_g1"]
    merged = recomp.merge(saved_main, on=["budget_label", "bandwidth_mhz"], suffixes=("_r", "_s"))
    max_comm = float(np.max(np.abs(merged["comm_capacity_tasks_s_r"] - merged["comm_capacity_tasks_s_s"])))
    max_joint = float(np.max(np.abs(merged["joint_dynamic_capacity_tasks_s_r"] - merged["joint_dynamic_capacity_tasks_s_s"])))
    assert max_comm < 1e-3 and max_joint < 1e-3
    slopes = ", ".join(f"{r['from_model']}->{r['to_model']}={r['slope']:.6f}" for r in compute_switching_slopes(profiles))
    print(f"\nSwitching slopes H/(eta_eff*Z): {slopes}")
    print(f"Joint capacity check ({len(merged)} points): max |dC_comm|={max_comm:.4f}, max |dC_joint|={max_joint:.4f} [PASS]")


def evaluate_scheduler(gpu_dir: Path) -> None:
    profiles = load_profiles(gpu_dir)
    scheduler = OnlineJointScheduler(profiles=profiles)

    rng = np.random.default_rng(2026)
    max_rel_gap = 0.0
    for _ in range(25):
        u_vec = rng.uniform(0.0, 6.0, size=10)
        gamma = rng.exponential(scale=12.0, size=10)
        weights = u_vec - scheduler.beta * rng.uniform(0.0, 15.0)
        w_kkt = solve_ofdma_kkt(weights, gamma, u_vec, scheduler.mu_scale)
        _, obj_slsqp = solve_ofdma_scipy(weights, gamma, u_vec, scheduler.mu_scale)
        wsat = compute_saturation_bandwidth(u_vec, gamma, scheduler.mu_scale)
        assert float(np.sum(w_kkt)) <= 1.0 + 1e-9
        assert np.all(w_kkt <= wsat + 1e-8)

        pos = w_kkt > 0.0
        mu_kkt = np.zeros_like(w_kkt)
        mu_kkt[pos] = scheduler.mu_scale * w_kkt[pos] * np.log1p(gamma[pos] / w_kkt[pos])
        obj_kkt = float(np.sum(np.maximum(weights, 0.0) * np.minimum(u_vec, mu_kkt)))
        max_rel_gap = max(max_rel_gap, abs(obj_kkt - obj_slsqp) / max(1.0, abs(obj_slsqp)))

    assert max_rel_gap < 1e-6, f"KKT vs SLSQP gap exceeded tolerance: {max_rel_gap}"

    print("\n3. Online Joint Scheduler (Algorithm 1)")
    print("-" * 78)
    print(f"SP1 KKT vs. SciPy SLSQP (25 random states): max rel gap={max_rel_gap:.2e} [PASS]")
    print(f"\n{'H(t)':>5} {'sum(w)':>9} {'Model':<8} {'Served b(t)':>12} {'Z(t+1)':>10}")
    u_demo = np.array([1.2, 0.4, 2.5, 0.0, 3.1, 0.8, 1.5, 2.0, 0.6, 1.1])
    gamma_demo = np.array([10.5, 6.2, 14.0, 8.0, 9.5, 11.2, 7.4, 13.1, 5.8, 12.0])
    for h_val in (3, 12, 24, 50):
        dec = scheduler.step(u_demo, gamma_demo, edge_queue_h=h_val, virtual_queue_z=4.0, external_arrivals_total=7)
        print(f"{h_val:5d} {float(np.sum(dec.bandwidth)):9.4f} {dec.gpu.short_name:<8} {dec.gpu.service_count:12d} {dec.next_z:10.4f}")


def evaluate_simulation(sim_dir: Path) -> None:
    arr = pd.read_csv(sim_dir / "arrivals.csv")
    bursts = pd.read_csv(sim_dir / "bursts.csv")
    trace = pd.read_csv(sim_dir / "queue_trace.csv").iloc[:600]
    fq = pd.read_csv(sim_dir / "finite_buffer.csv")
    gv = pd.read_csv(sim_dir / "gpu_variability.csv")

    # High-load Poisson (20 MHz, 347.0 tasks/s)
    hl = arr[(arr["bandwidth_mhz"] == 20.0) & (np.isclose(arr["arrival_rate_tasks_s"], 347.0))]
    p_m, p_ci = mean_ci95(hl[hl["policy"] == "Proposed"]["mean_e2e_delay_ms"].values)
    e_m, e_ci = mean_ci95(hl[hl["policy"] == "Equal-Adaptive"]["mean_e2e_delay_ms"].values)
    b_m, _ = mean_ci95(hl[hl["policy"] == "BA-MW-Adaptive"]["mean_e2e_delay_ms"].values)
    p_p95, _ = mean_ci95(hl[hl["policy"] == "Proposed"]["p95_e2e_delay_ms"].values)
    e_p95, _ = mean_ci95(hl[hl["policy"] == "Equal-Adaptive"]["p95_e2e_delay_ms"].values)

    # Burst scenarios
    s4 = bursts[bursts["scenario_id"] == "S4_sym_sync_mmpp_50mhz"]
    s4_pr, _ = mean_ci95(s4[s4["policy"] == "Proposed"]["mean_e2e_delay_ms"].values)
    s4_pe, _ = mean_ci95(s4[s4["policy"] == "BA-MW-Periodic"]["mean_e2e_delay_ms"].values)
    s5 = bursts[(bursts["scenario_id"] == "S5_stress_extreme_sync_mmpp_50mhz") & (bursts["policy"] == "Proposed")]
    assert not s5.empty
    s5_acc, _ = mean_ci95(s5["average_accuracy"].values)

    # Trace early Large-model activation
    large = trace[trace["model_idx"] == 2]
    early_n, total_n = int((large["edge_queue"] < 22).sum()), int(len(large))

    # Finite buffer (Enhanced)
    fq40 = fq[(fq["edge_buffer_capacity"] == 40) & (fq["admission_variant"] == "enhanced")]
    f40_pr, _ = mean_ci95(fq40[fq40["policy"] == "Proposed"]["mean_e2e_delay_ms"].values)
    f40_ba, _ = mean_ci95(fq40[fq40["policy"] == "BA-MW-Adaptive"]["mean_e2e_delay_ms"].values)
    f40_pr95, _ = mean_ci95(fq40[fq40["policy"] == "Proposed"]["p95_e2e_delay_ms"].values)
    f40_ba95, _ = mean_ci95(fq40[fq40["policy"] == "BA-MW-Adaptive"]["p95_e2e_delay_ms"].values)
    f40_pr_blk, _ = mean_ci95(fq40[fq40["policy"] == "Proposed"]["admission_blocked_slot_ratio"].values)
    f40_ba_blk, _ = mean_ci95(fq40[fq40["policy"] == "BA-MW-Adaptive"]["admission_blocked_slot_ratio"].values)

    fq120 = fq[(fq["edge_buffer_capacity"] == 120) & (fq["admission_variant"] == "enhanced")]
    f120_pr, _ = mean_ci95(fq120[fq120["policy"] == "Proposed"]["mean_e2e_delay_ms"].values)
    f120_ba, _ = mean_ci95(fq120[fq120["policy"] == "BA-MW-Adaptive"]["mean_e2e_delay_ms"].values)

    # Stochastic GPU latency (R2, Proposed)
    r2 = gv[(gv["scenario_id"] == "R2_poisson_90_20mhz") & (gv["policy"] == "Proposed")]
    r2_det, _ = mean_ci95(r2[r2["service_model_label"] == "Det_P95_g1.0"]["mean_e2e_delay_ms"].values)
    r2_emp, _ = mean_ci95(r2[r2["service_model_label"] == "Emp_Host_g1.0"]["mean_e2e_delay_ms"].values)
    r2_p99_ol = bool(r2[r2["service_model_label"] == "Det_P99_g1.0"]["exceeds_own_dyn_cap"].iloc[0])

    print("\n4. Simulation Summary (10-Seed Means)")
    print("-" * 78)
    print(f"{'Scenario / Metric':<38} {'Baseline':>14} {'Proposed':>14} {'Delta':>10}")
    print(f"{'Poisson 347 t/s Mean (vs Equal-Adap)':<38} {e_m:11.2f} ms {p_m:11.2f} ms {-100*(e_m-p_m)/e_m:+9.2f}%")
    print(f"{'Poisson 347 t/s P95  (vs Equal-Adap)':<38} {e_p95:11.1f} ms {p_p95:11.1f} ms {-100*(e_p95-p_p95)/e_p95:+9.2f}%")
    print(f"{'Poisson 347 t/s Mean (vs BA-MW-Adap)':<38} {b_m:11.2f} ms {p_m:11.2f} ms {p_m-b_m:+8.2f}ms")
    print(f"{'Sync Bursts S4 Mean  (vs Periodic)':<38} {s4_pe:11.2f} ms {s4_pr:11.2f} ms {-100*(s4_pe-s4_pr)/s4_pe:+9.2f}%")
    print(f"{'Finite H_max=40 Mean (vs BA-MW-Adap)':<38} {f40_ba:11.2f} ms {f40_pr:11.2f} ms {-100*(f40_ba-f40_pr)/f40_ba:+9.2f}%")
    print(f"{'Finite H_max=40 P95  (vs BA-MW-Adap)':<38} {f40_ba95:11.1f} ms {f40_pr95:11.1f} ms {-100*(f40_ba95-f40_pr95)/f40_ba95:+9.2f}%")
    print(f"{'Finite H_max=40 Blocking Ratio':<38} {f40_ba_blk*100:13.2f}% {f40_pr_blk*100:13.2f}% {(f40_pr_blk-f40_ba_blk)*100:+9.2f}pp")
    print(f"{'Finite H_max=120 Mean (vs BA-MW-Adap)':<38} {f120_ba:11.2f} ms {f120_pr:11.2f} ms {+100*(f120_pr-f120_ba)/f120_ba:+9.2f}%")
    print(f"{'Stochastic GPU R2 (Emp Host vs P95)':<38} {r2_det:11.2f} ms {r2_emp:11.2f} ms {+100*(r2_emp-r2_det)/r2_det:+9.2f}%")
    print("-" * 78)
    print(f"S4 trace Large slots with H(t)<22 : {early_n}/{total_n} ({100.0*early_n/total_n:.2f}%)")
    print(f"S5 extreme bursts 100k accuracy   : {s5_acc*100:.4f}% (target 86.312%)")
    print(f"R2 Det_P99(g=1) exceeds capacity  : {r2_p99_ol}")


def main() -> None:
    gpu_dir = REPO_ROOT / "data" / "gpu"
    sim_dir = REPO_ROOT / "data" / "simulation"
    evaluate_capacity(gpu_dir, sim_dir)
    evaluate_scheduler(gpu_dir)
    evaluate_simulation(sim_dir)


if __name__ == "__main__":
    main()
