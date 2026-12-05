import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

Q4 = Decimal("0.0001")


class LowLatencyElasticityModel:
    """
    Deterministic sub-microsecond RidgeCV inference using folded NumPy weights.
    Zero scikit-learn overhead in the runtime hot path.
    """

    def __init__(self, weights_path: Path):
        with open(weights_path, "r", encoding="utf-8") as f:
            artifact = json.load(f)
        self._weights = np.array(artifact["weights"], dtype=np.float64)
        self._bias = float(artifact["bias"])
        self._max_elasticity = float(artifact.get("invariant_max_elasticity", -0.05))
        self.metrics = artifact.get("metrics", {})

    def predict(
        self,
        level_pct: float,
        slope_pct: float,
        curvature_pct: float,
        rate_vol_3m_pct: float,
        modified_duration: float,
        bid_ask_spread_bps: float,
        coupon_rate_pct: float,
    ) -> Decimal:
        features = np.array(
            [
                level_pct,
                slope_pct,
                curvature_pct,
                rate_vol_3m_pct,
                modified_duration,
                bid_ask_spread_bps,
                coupon_rate_pct,
            ],
            dtype=np.float64,
        )
        raw = float(np.dot(features, self._weights) + self._bias)
        # Hard Economic Invariant Guard: downward-sloping demand (ε_d <= -0.05)
        bounded = min(raw, self._max_elasticity)
        return Decimal(str(bounded)).quantize(Q4, rounding=ROUND_HALF_UP)
