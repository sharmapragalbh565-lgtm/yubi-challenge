import json
import time
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from src.domain.models import DemandInput, PricingOutput, TermSheet
from src.pipeline.batch import BatchPricingPipeline


class DecimalEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Decimal):
            return str(obj)
        if isinstance(obj, date):
            return obj.isoformat()
        return super().default(obj)


def export_pure_json(
    results: PricingOutput | list[PricingOutput],
    filepath: Path,
) -> str:
    payload = [asdict(r) for r in results] if isinstance(results, list) else asdict(results)
    json_str = json.dumps(payload, indent=2, cls=DecimalEncoder)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json_str, encoding="utf-8")
    return json_str


def run_latency_benchmark(
    pipeline: BatchPricingPipeline,
    sample_tasks: list[tuple[TermSheet, date, DemandInput]],
    target_count: int = 2000,
) -> dict:
    expanded: list[tuple[TermSheet, date, DemandInput]] = []
    idx = 0
    while len(expanded) < target_count:
        sheet, val_dt, dem = sample_tasks[idx % len(sample_tasks)]
        cloned = TermSheet(
            bond_id=f"{sheet.bond_id}-{len(expanded):05d}",
            face_value=sheet.face_value,
            coupon_rate=sheet.coupon_rate,
            issue_date=sheet.issue_date,
            maturity_date=sheet.maturity_date,
            frequency=sheet.frequency,
            day_count=sheet.day_count,
            biz_day_conv=sheet.biz_day_conv,
        )
        expanded.append((cloned, val_dt, dem))
        idx += 1

    t0 = time.perf_counter()
    results = pipeline.run(expanded)
    elapsed_sec = time.perf_counter() - t0

    tot_us = np.array([r.total_latency_us for r in results], dtype=np.float64)
    ml_us = np.array([r.ml_latency_us for r in results], dtype=np.float64)

    return {
        "bonds_priced": len(results),
        "wall_time_sec": round(elapsed_sec, 4),
        "throughput_bonds_per_sec": round(len(results) / elapsed_sec, 1),
        "total_latency_us_p50": round(float(np.percentile(tot_us, 50)), 2),
        "total_latency_us_p95": round(float(np.percentile(tot_us, 95)), 2),
        "total_latency_us_p99": round(float(np.percentile(tot_us, 99)), 2),
        "ml_latency_us_p50": round(float(np.percentile(ml_us, 50)), 2),
        "ml_latency_us_p99": round(float(np.percentile(ml_us, 99)), 2),
    }
