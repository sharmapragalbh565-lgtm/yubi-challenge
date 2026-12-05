from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from src.domain.models import DemandInput, PricingOutput, TermSheet
from src.engine.pricer import BondPricingEngine


class BatchPricingPipeline:
    """
    Curve-affinity batch partitioner + lock-free parallel worker pool.
    Sorts final output deterministically by (bond_id, valuation_date).
    """

    def __init__(self, engine: BondPricingEngine, max_workers: int = 4):
        self._engine = engine
        self._max_workers = max_workers

    def run(
        self,
        tasks: list[tuple[TermSheet, date, DemandInput]],
    ) -> list[PricingOutput]:
        # Group by valuation_date so each curve snapshot is bootstrapped once
        grouped: dict[date, list[tuple[TermSheet, date, DemandInput]]] = defaultdict(list)
        for item in tasks:
            grouped[item[1]].append(item)

        ordered_tasks: list[tuple[TermSheet, date, DemandInput]] = []
        for val_dt in sorted(grouped.keys()):
            # Warm cache for this valuation date before parallel dispatch
            self._engine._curves.get_snapshot(val_dt)
            ordered_tasks.extend(grouped[val_dt])

        if self._max_workers <= 1 or len(ordered_tasks) <= 1:
            results = [self._engine.price_bond(s, d, dem) for s, d, dem in ordered_tasks]
        else:
            with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                futures = [
                    pool.submit(self._engine.price_bond, s, d, dem)
                    for s, d, dem in ordered_tasks
                ]
                results = [f.result() for f in futures]

        # Deterministic output ordering regardless of thread completion order
        results.sort(key=lambda r: (r.bond_id, r.valuation_date))
        return results
