"""GPU model profile loader reading data/gpu/{models,capacity,latency}.csv."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd

MODEL_IDS: Tuple[str, ...] = (
    "dinov2_small",
    "dinov2_base",
    "dinov2_large",
    "dinov2_giant",
)


def parse_sequence(raw: str) -> Tuple[int, ...]:
    """Parse a serialized microbatch sequence such as '[102, 102]' or '102+102'."""
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "[]", "()"}:
        return ()
    if text.startswith(("[", "(")):
        return tuple(int(v) for v in ast.literal_eval(text))
    sep = "+" if "+" in text else ","
    return tuple(int(tok.strip()) for tok in text.split(sep) if tok.strip())


@dataclass(frozen=True)
class ModelProfile:
    """Measured accuracy and per-slot batch capacity for a candidate model."""

    model_id: str
    short_name: str
    display_name: str
    accuracy: float
    loss: float
    capacity: int
    latency_at_cap_ms: float
    feasible_batches: Tuple[int, ...]
    batch_latencies_ms: Tuple[Tuple[int, float], ...]
    params_m: float
    engine_file_mb: float
    slot_duration_ms: float
    capacity_statistic: str
    service_guard_ms: float
    execution_mode: str = "multi_microbatch"
    latency_source: str = "host_wall_clock"
    best_sequence: Tuple[int, ...] = field(default_factory=tuple)

    def padded_batch_size(self, service_count: int) -> int:
        """Smallest measured feasible batch size >= service_count."""
        if service_count <= 0:
            return 0
        if service_count > self.capacity:
            raise ValueError(f"service_count={service_count} exceeds {self.model_id} capacity={self.capacity}")
        for batch in self.feasible_batches:
            if batch >= service_count:
                return batch
        return self.capacity


def load_profiles(
    gpu_dir: Path | str,
    slot_duration_ms: float = 20.0,
    capacity_statistic: str = "p95",
    service_guard_ms: float = 1.0,
    execution_mode: str = "multi_microbatch",
    latency_source: str = "host_wall_clock",
    model_ids: Sequence[str] = MODEL_IDS,
) -> List[ModelProfile]:
    """Load DINOv2 accuracy and slot-capacity profiles from data/gpu/."""
    g_dir = Path(gpu_dir)
    stat_key = capacity_statistic.lower()
    mode_key = execution_mode.lower()
    lat_key = latency_source.lower()

    if mode_key not in {"single_batch", "multi_microbatch"}:
        raise ValueError(f"Unsupported execution_mode: {execution_mode}")
    if lat_key not in {"gpu_event", "host_wall_clock"}:
        raise ValueError(f"Unsupported latency_source: {latency_source}")

    budget_ms = float(slot_duration_ms) - float(service_guard_ms)
    if budget_ms <= 0.0:
        raise ValueError("Effective slot budget (slot_duration_ms - service_guard_ms) must be positive.")

    paths = [g_dir / name for name in ("models.csv", "capacity.csv", "latency.csv")]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing GPU data file: {path}")

    mdf, cdf, ldf = (pd.read_csv(p) for p in paths)
    mdf = mdf[mdf["model_id"].isin(model_ids)].copy()
    if len(mdf) != len(model_ids):
        raise ValueError(f"Expected models {list(model_ids)}, found {mdf['model_id'].tolist()}")

    lat_col = f"{'gpu' if lat_key == 'gpu_event' else 'host'}_{stat_key}_ms"
    if lat_col not in ldf.columns:
        raise ValueError(f"Column '{lat_col}' not found in {paths[2]}")

    acc_map: Dict[str, float] = {}
    meta_map: Dict[str, pd.Series] = {}
    for _, row in mdf.iterrows():
        mid = str(row["model_id"])
        raw_acc = float(row["top1_acc_50k"])
        acc_map[mid] = round(raw_acc / 100.0 if raw_acc > 1.0 else raw_acc, 6)
        meta_map[mid] = row
    a_max = max(acc_map.values())

    profiles: List[ModelProfile] = []
    for mid in model_ids:
        sub_lat = ldf[
            (ldf["model_id"] == mid)
            & (ldf["execution_mode"] == mode_key)
            & (ldf[lat_col] <= budget_ms)
        ].copy()
        sub_cap = cdf[
            (cdf["model_id"] == mid)
            & (cdf["slot_duration_ms"].round(3) == round(float(slot_duration_ms), 3))
            & (cdf["execution_mode"] == mode_key)
            & (cdf["capacity_statistic"] == stat_key)
            & (cdf["service_guard_ms"].round(3) == round(float(service_guard_ms), 3))
            & (cdf["latency_source"] == lat_key)
        ]

        feas: List[Tuple[int, Tuple[int, ...], float]] = []
        if not sub_lat.empty:
            sub_lat = sub_lat.sort_values(["total_batch_size", "num_microbatches", lat_col]).drop_duplicates(
                subset=["total_batch_size"], keep="first"
            )
            for _, row in sub_lat.iterrows():
                feas.append(
                    (
                        int(row["total_batch_size"]),
                        parse_sequence(str(row["microbatch_sequence"])),
                        float(row[lat_col]),
                    )
                )

        if not sub_cap.empty:
            crow = sub_cap.iloc[0]
            cap = int(crow["capacity_tasks_per_slot"])
            lat_at_cap = float(crow["latency_at_cap_ms"])
            best_seq = parse_sequence(str(crow["best_sequence"]))
            if cap > 0 and not any(item[0] == cap for item in feas):
                feas.append((cap, best_seq, lat_at_cap))
                feas.sort(key=lambda item: item[0])
        elif feas:
            cap, best_seq, lat_at_cap = feas[-1]
        else:
            cap, best_seq, lat_at_cap = 0, (), float("nan")

        mrow = meta_map[mid]
        acc_val = acc_map[mid]
        profiles.append(
            ModelProfile(
                model_id=mid,
                short_name=str(mrow["short_name"]),
                display_name=str(mrow["display_name"]),
                accuracy=acc_val,
                loss=max(0.0, round(a_max - acc_val, 8)),
                capacity=cap,
                latency_at_cap_ms=lat_at_cap,
                feasible_batches=tuple(item[0] for item in feas),
                batch_latencies_ms=tuple((item[0], item[2]) for item in feas),
                params_m=float(mrow["params_m"]),
                engine_file_mb=float(mrow["engine_file_mb"]),
                slot_duration_ms=float(slot_duration_ms),
                capacity_statistic=stat_key,
                service_guard_ms=float(service_guard_ms),
                execution_mode=mode_key,
                latency_source=lat_key,
                best_sequence=best_seq,
            )
        )
    return profiles
