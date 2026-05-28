from __future__ import annotations

"""
Sample quality yardımcı modülü.

Amaç:
- Replay tabanlı deneylerde kapanan trade sayısına göre otomatik bir
  sample_quality_flag üretmek.

Kurallar:
- total_closed_trades < 30  -> "TOO_SMALL"
- 30 <= total_closed_trades < 50 -> "WEAK_EVIDENCE"
- total_closed_trades >= 50 -> "EVALUABLE"
- None veya 0 trade varsa -> None (flag yok)
"""

from typing import Optional, Tuple


def compute_sample_quality_flag(total_closed_trades: Optional[int]) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """
    total_closed_trades'a göre (flag, trade_count, basis) döndürür.
    - flag: "TOO_SMALL" | "WEAK_EVIDENCE" | "EVALUABLE" | None
    - trade_count: int veya None
    - basis: "closed_trades" veya None
    """
    if total_closed_trades is None:
        return None, None, None
    try:
        n = int(total_closed_trades)
    except Exception:  # noqa: BLE001
        return None, None, None
    if n <= 0:
        return None, None, None
    if n < 30:
        return "TOO_SMALL", n, "closed_trades"
    if n < 50:
        return "WEAK_EVIDENCE", n, "closed_trades"
    return "EVALUABLE", n, "closed_trades"


def compute_winrate_confidence_interval(
    wins: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Win-rate için Wilson score binom güven aralığı hesaplar.
    Döner: (win_rate, lower_bound, upper_bound)
    - total <= 0 ise (None, None, None) döner.
    - confidence: 0.90, 0.95 veya 0.99 kullanılabilir.
    Wilson score formülü normal approximation'dan küçük sample'larda
    daha güvenilirdir.
    """
    import math

    if total <= 0:
        return None, None, None

    # z değeri: 0.90->1.645, 0.95->1.960, 0.99->2.576
    z_map = {0.90: 1.645, 0.95: 1.960, 0.99: 2.576}
    z = z_map.get(round(confidence, 2), 1.960)

    p = wins / total
    n = total
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denominator
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    win_rate = round(p, 4)
    return win_rate, round(lower, 4), round(upper, 4)


def compute_return_bootstrap_ci(
    returns: list,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Trade return listesinden bootstrap ile kümülatif getiri güven aralığı hesaplar.
    Döner: (median_cumulative_return, lower_bound, upper_bound)
    - returns boşsa (None, None, None) döner.
    - Her bootstrap örneği: returns listesinden yerine koyarak çek,
      kümülatif çarpımı hesapla (equity = prod(1 + r) - 1).
    - Seed sabit (42) — sonuçlar deterministik.
    """
    import random
    import math

    if not returns or len(returns) == 0:
        return None, None, None

    rng = random.Random(42)
    n = len(returns)
    boot_results = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(returns) for _ in range(n)]
        equity = 1.0
        for r in sample:
            equity *= 1 + r
        boot_results.append(equity - 1.0)

    boot_results.sort()
    alpha = 1 - confidence
    lower_idx = int(math.floor(alpha / 2 * n_bootstrap))
    upper_idx = int(math.ceil((1 - alpha / 2) * n_bootstrap)) - 1
    lower_idx = max(0, lower_idx)
    upper_idx = min(len(boot_results) - 1, upper_idx)
    median_idx = len(boot_results) // 2

    return (
        round(boot_results[median_idx], 4),
        round(boot_results[lower_idx], 4),
        round(boot_results[upper_idx], 4),
    )

