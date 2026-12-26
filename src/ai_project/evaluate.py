"""基线实验评估入口模块。"""

import logging
import time
from typing import Any

from ai_project.data import compute_distance_matrix, generate_cities, route_length
from ai_project.models import solve_greedy

logger = logging.getLogger(__name__)


def run_experiments(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """运行基线实验并返回结果列表。

    Args:
        cfg: 配置字典。

    Returns:
        每个随机种子的实验指标记录列表。
    """
    exp_cfg = cfg["experiment"]
    seeds: list[int] = exp_cfg["seeds"]
    num_cities: int = exp_cfg["num_cities"]

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        coords = generate_cities(num_cities, seed)
        dist_mat = compute_distance_matrix(coords)

        t0 = time.perf_counter()
        route, _ = solve_greedy(dist_mat)
        elapsed = time.perf_counter() - t0
        length = route_length(route, dist_mat)
        rows.append(
            {
                "method": "Greedy",
                "seed": seed,
                "length": round(length, 4),
                "time_s": round(elapsed, 6),
            }
        )
        logger.info("Greedy seed=%d length=%.4f time=%.6fs", seed, length, elapsed)

    return rows
