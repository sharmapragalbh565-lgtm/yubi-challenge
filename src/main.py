import argparse
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from src.domain.models import BizDayType, DayCountType, DemandInput, TermSheet
from src.engine.curve import CurveRepository
from src.engine.pricer import BondPricingEngine
from src.ml.elasticity import LowLatencyElasticityModel
from src.pipeline.batch import BatchPricingPipeline
from src.pipeline.sink import export_pure_json, run_latency_benchmark

SRC_DIR = Path(__file__).resolve().parent


def load_portfolio(path: Path) -> list[tuple[TermSheet, date, DemandInput]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks: list[tuple[TermSheet, date, DemandInput]] = []
    for item in raw:
        sheet = TermSheet(
            bond_id=item["bond_id"],
            face_value=Decimal(item["face_value"]),
            coupon_rate=Decimal(item["coupon_rate"]),
            issue_date=date.fromisoformat(item["issue_date"]),
            maturity_date=date.fromisoformat(item["maturity_date"]),
            frequency=int(item["frequency"]),
            day_count=DayCountType(item["day_count"]),
            biz_day_conv=BizDayType(item["biz_day_conv"]),
        )
        dem = DemandInput(
            bid_ask_spread_bps=Decimal(item["demand"]["bid_ask_spread_bps"]),
            base_quantity=Decimal(item["demand"]["base_quantity"]),
            bid_volume_shock=Decimal(item["demand"]["bid_volume_shock"]),
        )
        val_dt = date.fromisoformat(item["valuation_date"])
        tasks.append((sheet, val_dt, dem))
    return tasks


def main():
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing Engine")
    parser.add_argument(
        "--portfolio",
        type=Path,
        default=SRC_DIR / "data" / "sample_portfolio.json",
        help="Path to input portfolio JSON file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/bond_pricing_output.json"),
        help="Path to write pure JSON pricing output",
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=2000,
        help="Number of bonds to price in the throughput benchmark",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker count for batch pricing",
    )
    args = parser.parse_args()

    curves = CurveRepository(SRC_DIR / "data" / "treasury_curves.csv")
    ml_model = LowLatencyElasticityModel(SRC_DIR / "models" / "elasticity_weights.json")
    engine = BondPricingEngine(curves, ml_model)
    pipeline = BatchPricingPipeline(engine, max_workers=args.workers)

    tasks = load_portfolio(args.portfolio)
    results = pipeline.run(tasks)
    pure_json = export_pure_json(results, args.output)

    print("=== PURE JSON PRICING OUTPUT (SAMPLE PORTFOLIO) ===")
    print(pure_json)

    bench = run_latency_benchmark(pipeline, tasks, target_count=args.benchmark_size)
    print("\n=== EMPIRICAL THROUGHPUT & LATENCY BENCHMARK ===")
    print(json.dumps(bench, indent=2))
    print(f"\nExported pure JSON output -> {args.output}")


if __name__ == "__main__":
    main()
