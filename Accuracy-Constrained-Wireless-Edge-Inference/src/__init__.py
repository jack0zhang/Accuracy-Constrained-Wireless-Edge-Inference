"""Core modules for accuracy-constrained wireless edge inference."""

from src.capacity import (
    classify_regime,
    compute_joint_capacity_table,
    compute_switching_slopes,
    estimate_wireless_capacity,
    solve_dynamic_capacity_enum,
    solve_dynamic_capacity_lp,
    solve_fixed_capacity,
)
from src.profiles import ModelProfile, load_profiles
from src.scheduler import (
    JointDecision,
    OnlineJointScheduler,
    ScheduleDecision,
    compute_saturation_bandwidth,
    select_model_and_batch,
    solve_ofdma_kkt,
    solve_ofdma_scipy,
    update_virtual_queue,
)

__all__ = [
    "ModelProfile",
    "load_profiles",
    "solve_fixed_capacity",
    "solve_dynamic_capacity_lp",
    "solve_dynamic_capacity_enum",
    "compute_switching_slopes",
    "estimate_wireless_capacity",
    "classify_regime",
    "compute_joint_capacity_table",
    "compute_saturation_bandwidth",
    "solve_ofdma_kkt",
    "solve_ofdma_scipy",
    "ScheduleDecision",
    "JointDecision",
    "select_model_and_batch",
    "update_virtual_queue",
    "OnlineJointScheduler",
]
