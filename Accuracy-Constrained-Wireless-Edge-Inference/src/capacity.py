"""Accuracy-constrained computational, wireless, and joint capacity analysis."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from src.profiles import ModelProfile

LN2 = math.log(2.0)


def kb_to_bits(task_size_kb: float) -> float:
    """Convert decimal kilobytes (1 KB = 1,000 bytes) to bits."""
    return float(task_size_kb) * 1000.0 * 8.0


def solve_fixed_capacity(profiles: Sequence[ModelProfile], accuracy_target: float) -> Dict[str, Any]:
    """Fixed-model computational capacity C_fixed(A_min) = max{B_m : a_m >= A_min}."""
    feasible = [p for p in profiles if p.accuracy >= accuracy_target - 1e-12 and p.capacity > 0]
    if not feasible:
        return {"feasible": False, "model": "INFEASIBLE", "capacity_per_slot": 0.0, "accuracy": math.nan}
    best = max(feasible, key=lambda p: (p.capacity, p.accuracy, -p.latency_at_cap_ms))
    return {
        "feasible": True,
        "model": best.short_name,
        "model_id": best.model_id,
        "capacity_per_slot": float(best.capacity),
        "accuracy": float(best.accuracy),
    }


def solve_dynamic_capacity_lp(profiles: Sequence[ModelProfile], accuracy_target: float) -> Dict[str, Any]:
    """Dynamic computational capacity C_dyn(A_min) via linear programming."""
    n = len(profiles)
    caps = np.array([float(p.capacity) for p in profiles], dtype=np.float64)
    accs = np.array([float(p.accuracy) for p in profiles], dtype=np.float64)

    if not any(p.capacity > 0 and p.accuracy >= accuracy_target - 1e-12 for p in profiles):
        return {
            "feasible": False,
            "capacity_per_slot": 0.0,
            "accuracy": math.nan,
            "slot_ratios": {p.short_name: 0.0 for p in profiles},
            "mixture": "INFEASIBLE",
        }

    res = linprog(
        c=-caps,
        A_ub=np.array([-(caps * (accs - accuracy_target))], dtype=np.float64),
        b_ub=np.array([0.0], dtype=np.float64),
        A_eq=np.ones((1, n), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        bounds=[(0.0, 1.0)] * n,
        method="highs",
    )
    if not res.success or res.x is None:
        return {
            "feasible": False,
            "capacity_per_slot": 0.0,
            "accuracy": math.nan,
            "slot_ratios": {p.short_name: 0.0 for p in profiles},
            "mixture": "INFEASIBLE",
        }

    theta = np.clip(res.x, 0.0, 1.0)
    theta[theta < 1e-11] = 0.0
    if theta.sum() > 0.0:
        theta /= theta.sum()

    c_dyn = float(np.dot(theta, caps))
    task_r = (theta * caps) / c_dyn if c_dyn > 0.0 else np.zeros(n, dtype=np.float64)
    mixture = "+".join(p.short_name for i, p in enumerate(profiles) if theta[i] > 1e-7)
    return {
        "feasible": True,
        "capacity_per_slot": c_dyn,
        "accuracy": float(np.dot(task_r, accs)) if c_dyn > 0.0 else math.nan,
        "slot_ratios": {p.short_name: float(theta[i]) for i, p in enumerate(profiles)},
        "mixture": mixture or "NONE",
    }


def solve_dynamic_capacity_enum(profiles: Sequence[ModelProfile], accuracy_target: float) -> Dict[str, Any]:
    """Exact 1- and 2-model extreme-point enumeration cross-checking the LP solution."""
    n = len(profiles)
    caps = np.array([float(p.capacity) for p in profiles], dtype=np.float64)
    accs = np.array([float(p.accuracy) for p in profiles], dtype=np.float64)
    contrib = caps * (accs - accuracy_target)

    best_cap = -1.0
    best_theta: Optional[np.ndarray] = None

    for i in range(n):
        if caps[i] > 0.0 and accs[i] >= accuracy_target - 1e-12 and caps[i] > best_cap:
            best_cap = float(caps[i])
            best_theta = np.eye(n, dtype=np.float64)[i]

    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = contrib[i], contrib[j]
            if (ci > 0.0 and cj < 0.0) or (ci < 0.0 and cj > 0.0):
                th_i = float(np.clip(-cj / (ci - cj), 0.0, 1.0))
                th_j = 1.0 - th_i
                cap_val = th_i * caps[i] + th_j * caps[j]
                if cap_val > best_cap:
                    best_cap = float(cap_val)
                    th = np.zeros(n, dtype=np.float64)
                    th[i], th[j] = th_i, th_j
                    best_theta = th

    if best_theta is None or best_cap <= 0.0:
        return {"feasible": False, "capacity_per_slot": 0.0, "accuracy": math.nan, "mixture": "INFEASIBLE"}

    task_r = (best_theta * caps) / best_cap
    mixture = "+".join(p.short_name for i, p in enumerate(profiles) if best_theta[i] > 1e-7)
    return {
        "feasible": True,
        "capacity_per_slot": best_cap,
        "accuracy": float(np.dot(task_r, accs)),
        "mixture": mixture,
    }


def compute_switching_slopes(profiles: Sequence[ModelProfile]) -> List[Dict[str, Any]]:
    """Saturated switching slopes H / (eta_eff * Z) = (B_j*l_j - B_i*l_i) / (B_j - B_i)."""
    ordered = sorted(profiles, key=lambda p: p.accuracy, reverse=True)
    rows: List[Dict[str, Any]] = []
    for i in range(len(ordered) - 1):
        hi, lo = ordered[i], ordered[i + 1]
        if lo.capacity > hi.capacity:
            slope = (lo.capacity * lo.loss - hi.capacity * hi.loss) / (lo.capacity - hi.capacity)
            rows.append({"from_model": hi.short_name, "to_model": lo.short_name, "slope": round(slope, 8)})
    return rows


def estimate_wireless_capacity(
    bandwidth_mhz: float,
    task_size_kb: float = 50.0,
    num_users: int = 10,
    distance_m: float = 100.0,
    tx_power_dbm: float = 23.0,
    noise_psd_dbm_hz: float = -174.0,
    noise_figure_db: float = 7.0,
    pathloss_ref_db: float = 43.3,
    pathloss_exp: float = 3.0,
    mc_samples: int = 50_000,
    seed: int = 9999,
) -> float:
    """Monte Carlo estimate of symmetric OFDMA wireless capacity C_comm (tasks/s)."""
    rng = np.random.default_rng(int(seed))
    pl_db = float(pathloss_ref_db) + 10.0 * float(pathloss_exp) * math.log10(float(distance_m))
    h_gain = rng.exponential(scale=1.0, size=(int(mc_samples), int(num_users))) * (10.0 ** (-pl_db / 10.0))

    p_w = 10.0 ** ((float(tx_power_dbm) - 30.0) / 10.0)
    w_hz = float(bandwidth_mhz) * 1e6
    n0_eff = 10.0 ** ((float(noise_psd_dbm_hz) + float(noise_figure_db) - 30.0) / 10.0)
    gamma = (p_w / (w_hz * n0_eff)) * h_gain

    r_sum_bps = w_hz * (np.log1p(np.sum(gamma, axis=1)) / LN2)
    return round(float(np.mean(r_sum_bps) / kb_to_bits(task_size_kb)), 4)


def classify_regime(c_comm: float, c_fixed: float, c_dyn: float) -> str:
    """Classify joint stability bottleneck regime."""
    if c_comm <= c_fixed + 1e-9:
        return "comm_limited"
    if c_comm < c_dyn - 1e-9:
        return "competitive"
    return "compute_limited"


def compute_joint_capacity_table(
    profiles: Sequence[ModelProfile],
    bandwidths_mhz: Sequence[float] = (5.0, 10.0, 20.0, 50.0, 100.0),
    budgets_pp: Sequence[float] = (0.15, 0.25, 0.35),
    task_size_kb: float = 50.0,
    num_users: int = 10,
    distance_m: float = 100.0,
    mc_samples: int = 50_000,
    seed: int = 9999,
) -> pd.DataFrame:
    """Compute wireless, computational, and joint capacities across bandwidths and budgets."""
    slots_per_s = 1000.0 / profiles[0].slot_duration_ms
    a_max = max(p.accuracy for p in profiles)

    comm_map = {
        float(bw): estimate_wireless_capacity(
            bandwidth_mhz=float(bw),
            task_size_kb=task_size_kb,
            num_users=num_users,
            distance_m=distance_m,
            mc_samples=mc_samples,
            seed=seed,
        )
        for bw in bandwidths_mhz
    }

    rows: List[Dict[str, Any]] = []
    for delta_pp in budgets_pp:
        a_min = round(a_max - float(delta_pp) / 100.0, 8)
        fx = solve_fixed_capacity(profiles, a_min)
        lp = solve_dynamic_capacity_lp(profiles, a_min)
        en = solve_dynamic_capacity_enum(profiles, a_min)
        if abs(lp["capacity_per_slot"] - en["capacity_per_slot"]) > 1e-6:
            raise AssertionError(f"LP and enumeration diverged at delta_a={delta_pp} pp")

        c_fx_s = fx["capacity_per_slot"] * slots_per_s
        c_dy_s = lp["capacity_per_slot"] * slots_per_s
        for bw in bandwidths_mhz:
            c_comm = comm_map[float(bw)]
            cj_fx = min(c_comm, c_fx_s)
            cj_dy = min(c_comm, c_dy_s)
            rows.append(
                {
                    "budget_label": f"{delta_pp:.2f}pp",
                    "degradation_budget_pp": float(delta_pp),
                    "accuracy_target": a_min,
                    "bandwidth_mhz": float(bw),
                    "comm_capacity_tasks_s": c_comm,
                    "fixed_compute_capacity_tasks_s": round(c_fx_s, 4),
                    "dynamic_compute_capacity_tasks_s": round(c_dy_s, 4),
                    "joint_fixed_capacity_tasks_s": round(cj_fx, 4),
                    "joint_dynamic_capacity_tasks_s": round(cj_dy, 4),
                    "joint_gain_pct": round(100.0 * (cj_dy - cj_fx) / cj_fx, 2) if cj_fx > 0 else math.nan,
                    "optimal_mixture": lp["mixture"],
                    "regime": classify_regime(c_comm, c_fx_s, c_dy_s),
                }
            )
    return pd.DataFrame(rows)
