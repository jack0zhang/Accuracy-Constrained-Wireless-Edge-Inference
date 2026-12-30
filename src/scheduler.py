"""Online joint wireless OFDMA and GPU inference scheduler (Algorithm 1)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from src.profiles import ModelProfile

LN2 = math.log(2.0)


def _marginal_utility(x: float) -> float:
    return math.log1p(x) - x / (1.0 + x)


def _invert_marginal_utility(y: float) -> float:
    """Invert f(x) = ln(1 + x) - x / (1 + x) = y > 0 via Newton steps in t = ln(1 + x)."""
    if y <= 1e-15:
        return math.sqrt(2.0 * max(y, 1e-30))
    t = math.sqrt(2.0 * y) + y / 3.0 if y < 0.5 else (y + 1.0)
    if t > 700.0:
        return math.inf
    for _ in range(4):
        em = math.exp(-t) if t < 700.0 else 0.0
        dt = (t - 1.0 + em - y) / max(1.0 - em, 1e-15)
        t = max(t - dt, 1e-15)
        if abs(dt) <= 1e-13 * max(1.0, t):
            break
    return math.inf if t > 700.0 else math.expm1(t)


def compute_saturation_bandwidth_scalar(u_k: float, gamma_k: float, mu_scale: float) -> float:
    """Smallest w_sat in [0, 1] satisfying mu_scale * w * ln(1 + gamma_k / w) = u_k."""
    if u_k <= 1e-15 or gamma_k <= 0.0 or mu_scale <= 0.0:
        return 0.0
    y_target = u_k / mu_scale
    max_val = math.log1p(gamma_k)
    if y_target >= max_val - 1e-15:
        return 1.0

    w_lo, w_hi = 1e-15, 1.0
    w = min(0.999999, max(1e-12, y_target / max_val))
    for _ in range(25):
        x = gamma_k / w
        err = w * math.log1p(x) - y_target
        if abs(err) <= 1e-13 * max(1.0, y_target):
            break
        if err < 0.0:
            w_lo = w
        else:
            w_hi = w
        deriv = _marginal_utility(x)
        w_cand = (w - err / deriv) if deriv > 1e-18 else 0.5 * (w_lo + w_hi)
        w = w_cand if (w_lo < w_cand < w_hi) else 0.5 * (w_lo + w_hi)
        if (w_hi - w_lo) <= 1e-14:
            break
    return min(1.0, max(0.0, w))


def compute_saturation_bandwidth(u_backlog: np.ndarray, gamma: np.ndarray, mu_scale: float) -> np.ndarray:
    """Per-user saturation bandwidth ceilings w_sat in [0, 1]^K."""
    u = np.asarray(u_backlog, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    return np.array(
        [compute_saturation_bandwidth_scalar(float(u[k]), float(g[k]), float(mu_scale)) for k in range(u.shape[0])],
        dtype=np.float64,
    )


def solve_ofdma_kkt(
    weights: np.ndarray,
    gamma: np.ndarray,
    u_backlog: np.ndarray,
    mu_scale: float,
    tol: float = 1e-10,
    max_iter: int = 35,
) -> np.ndarray:
    """Task-aware OFDMA bandwidth allocation KKT solver (SP1)."""
    alpha = np.asarray(weights, dtype=np.float64)
    gam = np.asarray(gamma, dtype=np.float64)
    u_vec = np.asarray(u_backlog, dtype=np.float64)
    w_out = np.zeros(alpha.shape[0], dtype=np.float64)

    act_idx, a_list, g_list, wsat_list = [], [], [], []
    a_max, wsat_sum = 0.0, 0.0
    for i in range(alpha.shape[0]):
        ai, gi, ui = float(alpha[i]), float(gam[i]), float(u_vec[i])
        if ai > 0.0 and gi > 0.0 and ui > 1e-15:
            ws = compute_saturation_bandwidth_scalar(ui, gi, mu_scale)
            if ws > 0.0:
                act_idx.append(i)
                a_list.append(ai)
                g_list.append(gi)
                wsat_list.append(ws)
                wsat_sum += ws
                a_max = max(a_max, ai)

    n_act = len(act_idx)
    if n_act == 0:
        return w_out
    if wsat_sum <= 1.0 + 1e-12:
        scale = 1.0 if wsat_sum <= 1.0 else (1.0 / wsat_sum)
        for i, idx in enumerate(act_idx):
            w_out[idx] = wsat_list[i] * scale
        return w_out
    if n_act == 1:
        w_out[act_idx[0]] = min(1.0, wsat_list[0])
        return w_out

    a_norm = [ai / a_max for ai in a_list]
    nu_lo = min(a_norm[i] * _marginal_utility(g_list[i] / wsat_list[i]) for i in range(n_act))
    nu_hi = max(a_norm[i] * _marginal_utility(g_list[i] * float(n_act)) for i in range(n_act))
    nu_lo = max(nu_lo, 1e-30)
    nu_hi = max(nu_hi, nu_lo * 2.0 + 1e-12)

    for _ in range(12):
        s_hi = sum(
            min(wsat_list[i], g_list[i] / xi)
            for i in range(n_act)
            if (xi := _invert_marginal_utility(nu_hi / a_norm[i])) < math.inf
        )
        if s_hi <= 1.0:
            break
        nu_hi *= 4.0

    for _ in range(12):
        s_lo = sum(
            min(wsat_list[i], g_list[i] / xi)
            for i in range(n_act)
            if (xi := _invert_marginal_utility(nu_lo / a_norm[i])) < math.inf
        )
        if s_lo >= 1.0:
            break
        nu_lo *= 0.25

    u_lo, u_hi = math.log(max(nu_lo, 1e-300)), math.log(max(nu_hi, 1e-300))
    u = 0.5 * (u_lo + u_hi)
    w_act = [0.0] * n_act

    for _ in range(max_iter):
        nu = math.exp(u)
        s, ds_dnu = 0.0, 0.0
        for i in range(n_act):
            ai, ws = a_norm[i], wsat_list[i]
            xi = _invert_marginal_utility(nu / ai)
            if xi == math.inf or xi <= 0.0:
                w_act[i] = 0.0
            else:
                wi_raw = g_list[i] / xi
                if wi_raw >= ws:
                    w_act[i] = ws
                    s += ws
                else:
                    w_act[i] = wi_raw
                    s += wi_raw
                    op = 1.0 + 1.0 / xi
                    ds_dnu -= wi_raw * (op * op) / ai

        if abs(s - 1.0) <= tol:
            break
        if s > 1.0:
            u_lo = u
        else:
            u_hi = u
        if s > 0.0 and ds_dnu < -1e-30:
            u_cand = u - (s * math.log(s)) / (nu * ds_dnu)
            u = u_cand if (u_lo < u_cand < u_hi) else 0.5 * (u_lo + u_hi)
        else:
            u = 0.5 * (u_lo + u_hi)
        if (u_hi - u_lo) <= 1e-13:
            break

    w_act = [min(wsat_list[i], max(0.0, w_act[i])) for i in range(n_act)]
    s_final = sum(w_act)
    if s_final > 1.0:
        w_act = [wi / s_final for wi in w_act]
    for i, idx in enumerate(act_idx):
        w_out[idx] = w_act[i]
    return w_out


def solve_ofdma_scipy(
    weights: np.ndarray,
    gamma: np.ndarray,
    u_backlog: np.ndarray,
    mu_scale: float,
) -> Tuple[np.ndarray, float]:
    """SciPy SLSQP reference solver for validating SP1 KKT optimality."""
    alpha = np.asarray(weights, dtype=np.float64)
    gam = np.asarray(gamma, dtype=np.float64)
    u_vec = np.asarray(u_backlog, dtype=np.float64)
    w_out = np.zeros(alpha.shape[0], dtype=np.float64)

    wsat = compute_saturation_bandwidth(u_vec, gam, mu_scale)
    active = (alpha > 0.0) & (gam > 0.0) & (u_vec > 1e-15) & (wsat > 0.0)
    n_act = int(np.count_nonzero(active))
    if n_act == 0:
        return w_out, 0.0

    a_act, g_act, u_act, ws_act = alpha[active], gam[active], u_vec[active], wsat[active]
    if float(np.sum(ws_act)) <= 1.0 + 1e-12:
        w_out[active] = ws_act
        mu_act = mu_scale * ws_act * np.log1p(g_act / ws_act)
        return w_out, float(np.sum(a_act * np.minimum(u_act, mu_act)))
    if n_act == 1:
        w_out[active] = np.minimum(1.0, ws_act)
        w1 = w_out[active]
        return w_out, float(np.sum(a_act * np.minimum(u_act, mu_scale * w1 * np.log1p(g_act / w1))))

    a_norm = a_act / float(np.max(a_act))

    def neg_obj(w: np.ndarray) -> float:
        wc = np.maximum(w, 1e-15)
        return -float(np.sum(a_norm * mu_scale * wc * np.log1p(g_act / wc)))

    def neg_grad(w: np.ndarray) -> np.ndarray:
        wc = np.maximum(w, 1e-15)
        x = g_act / wc
        return -(a_norm * mu_scale * (np.log1p(x) - x / (1.0 + x)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = minimize(
            neg_obj,
            ws_act / float(np.sum(ws_act)),
            jac=neg_grad,
            method="SLSQP",
            bounds=[(1e-12, float(ws)) for ws in ws_act],
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n_act)}],
            options={"ftol": 1e-13, "maxiter": 400},
        )

    w_act = np.clip(res.x, 0.0, ws_act)
    if float(np.sum(w_act)) > 1.0:
        w_act /= float(np.sum(w_act))
    w_out[active] = w_act
    mu_act = mu_scale * w_act * np.log1p(g_act / np.maximum(w_act, 1e-15))
    return w_out, float(np.sum(a_act * np.minimum(u_act, mu_act)))


@dataclass(frozen=True)
class ScheduleDecision:
    """Per-slot GPU model and batch selection output."""

    model_id: Optional[str]
    short_name: str
    service_count: int
    batch_size: int
    accuracy: Optional[float]


def select_model_and_batch(
    backlog_h: int,
    h_tilde: float,
    virtual_queue_z: float,
    eta_effective: float,
    profiles: Sequence[ModelProfile],
) -> ScheduleDecision:
    """Exact O(M) accuracy-aware GPU model and batch selection (SP2)."""
    if backlog_h <= 0:
        return ScheduleDecision(None, "idle", 0, 0, None)

    best_p: Optional[ModelProfile] = None
    best_b, best_score = 0, -1.0
    ez = float(eta_effective) * float(virtual_queue_z)

    for p in profiles:
        if p.capacity <= 0:
            continue
        coeff = float(h_tilde) - ez * p.loss
        b_m = min(int(backlog_h), int(p.capacity)) if coeff > 0.0 else 0
        score_m = coeff * b_m if coeff > 0.0 else 0.0

        if best_p is None:
            best_p, best_b, best_score = p, b_m, score_m
            continue

        diff = score_m - best_score
        if diff > 1e-12:
            best_p, best_b, best_score = p, b_m, score_m
        elif abs(diff) <= 1e-12:
            if (p.accuracy, b_m, -p.latency_at_cap_ms, p.model_id) > (
                best_p.accuracy,
                best_b,
                -best_p.latency_at_cap_ms,
                best_p.model_id,
            ):
                best_p, best_b, best_score = p, b_m, score_m

    if best_p is None or best_b <= 0:
        return ScheduleDecision(None, "idle", 0, 0, None)
    return ScheduleDecision(best_p.model_id, best_p.short_name, best_b, best_p.padded_batch_size(best_b), best_p.accuracy)


def update_virtual_queue(
    virtual_queue_z: float,
    completed_tasks: int,
    model_accuracy: Optional[float],
    external_arrivals_total: int,
    accuracy_target: float,
    max_accuracy: float,
    accuracy_margin: float = 0.0,
) -> float:
    """Update Z(t+1) = max(Z(t) + b(t)*l_m - delta_ctrl * A_Sigma(t), 0)."""
    delta_ctrl = max(0.0, float(max_accuracy) - (float(accuracy_target) + float(accuracy_margin)))
    incurred = (
        int(completed_tasks) * max(0.0, float(max_accuracy) - float(model_accuracy))
        if completed_tasks > 0 and model_accuracy is not None
        else 0.0
    )
    return max(0.0, float(virtual_queue_z) + incurred - delta_ctrl * int(external_arrivals_total))


@dataclass(frozen=True)
class JointDecision:
    """Per-slot output of OnlineJointScheduler.step()."""

    bandwidth: np.ndarray
    wireless_weights: np.ndarray
    upload_capacity: np.ndarray
    gpu: ScheduleDecision
    next_z: float


class OnlineJointScheduler:
    """Weighted Lyapunov online joint scheduler (Algorithm 1)."""

    def __init__(
        self,
        profiles: Sequence[ModelProfile],
        num_users: int = 10,
        bandwidth_mhz: float = 20.0,
        slot_duration_ms: float = 20.0,
        task_size_kb: float = 50.0,
        accuracy_target: float = 0.86312,
        accuracy_margin: float = 1e-4,
        eta_effective: float = 1000.0,
        kappa: float = 0.01,
    ) -> None:
        self.profiles = list(profiles)
        self.num_users = int(num_users)
        self.accuracy_target = float(accuracy_target)
        self.accuracy_margin = float(accuracy_margin)
        self.eta_effective = float(eta_effective)
        self.beta = float(kappa) / float(num_users)
        self.max_accuracy = max(p.accuracy for p in self.profiles)

        tau_s = float(slot_duration_ms) / 1000.0
        w_hz = float(bandwidth_mhz) * 1e6
        d_bits = float(task_size_kb) * 1000.0 * 8.0
        self.mu_scale = (tau_s * w_hz) / (d_bits * LN2)

    def step(
        self,
        u_backlog: np.ndarray,
        gamma: np.ndarray,
        edge_queue_h: int,
        virtual_queue_z: float,
        external_arrivals_total: int = 0,
        edge_workload_h_tilde: Optional[float] = None,
    ) -> JointDecision:
        """Compute one slot's wireless bandwidth allocation, GPU decision, and next Z."""
        u_vec = np.asarray(u_backlog, dtype=np.float64)
        g_vec = np.asarray(gamma, dtype=np.float64)
        h_tilde = float(edge_queue_h) if edge_workload_h_tilde is None else float(edge_workload_h_tilde)

        weights = np.where(u_vec > 1e-12, u_vec - self.beta * h_tilde, 0.0)
        w_alloc = solve_ofdma_kkt(weights, g_vec, u_vec, self.mu_scale)

        mu_tasks = np.zeros_like(w_alloc)
        pos = (w_alloc > 0.0) & (g_vec > 0.0)
        mu_tasks[pos] = self.mu_scale * w_alloc[pos] * np.log1p(g_vec[pos] / w_alloc[pos])

        gpu_dec = select_model_and_batch(int(edge_queue_h), h_tilde, float(virtual_queue_z), self.eta_effective, self.profiles)
        z_next = update_virtual_queue(
            virtual_queue_z=float(virtual_queue_z),
            completed_tasks=gpu_dec.service_count,
            model_accuracy=gpu_dec.accuracy,
            external_arrivals_total=int(external_arrivals_total),
            accuracy_target=self.accuracy_target,
            max_accuracy=self.max_accuracy,
            accuracy_margin=self.accuracy_margin,
        )
        return JointDecision(w_alloc, weights, mu_tasks, gpu_dec, z_next)
