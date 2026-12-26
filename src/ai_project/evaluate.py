"""实验运行与参数敏感性评估模块。"""

import csv
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from ai_project.data import compute_distance_matrix, generate_cities, route_length
from ai_project.models import solve_ga, solve_greedy

logger = logging.getLogger(__name__)


def run_experiments(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """运行 Greedy 与 GA 对比实验并返回原始结果列表。

    Args:
        cfg: 配置字典。

    Returns:
        每个方法与随机种子的实验指标记录列表。
    """
    exp_cfg = cfg["experiment"]
    seeds: list[int] = exp_cfg["seeds"]
    num_cities: int = exp_cfg["num_cities"]

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        coords = generate_cities(num_cities, seed)
        dist_mat = compute_distance_matrix(coords)

        t0 = time.perf_counter()
        g_route, _ = solve_greedy(dist_mat)
        g_time = time.perf_counter() - t0
        g_len = route_length(g_route, dist_mat)
        rows.append(
            {
                "method": "Greedy",
                "seed": seed,
                "length": round(g_len, 4),
                "time_s": round(g_time, 6),
            }
        )

        t0 = time.perf_counter()
        ga_route, _ = solve_ga(dist_mat, seed=seed, **cfg["ga"])
        ga_time = time.perf_counter() - t0
        ga_len = route_length(ga_route, dist_mat)
        rows.append(
            {
                "method": "GA",
                "seed": seed,
                "length": round(ga_len, 4),
                "time_s": round(ga_time, 6),
            }
        )
        logger.info("Seed=%d Greedy=%.4f GA=%.4f", seed, g_len, ga_len)

    return rows


def run_ga_sensitivity(cfg: dict[str, Any]) -> Path:
    """运行遗传算法变异率参数敏感性实验并导出原始与汇总 CSV。

    Args:
        cfg: 包含 experiment、ga 与 sensitivity 配置节的字典。

    Returns:
        生成的汇总统计 CSV 文件路径。
    """
    exp_cfg = cfg["experiment"]
    seeds: list[int] = exp_cfg["seeds"]
    num_cities: int = exp_cfg["num_cities"]
    raw_dir = Path(exp_cfg["output_raw_dir"])
    sum_dir = Path(exp_cfg["output_summary_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    mutation_rates: list[float] = cfg["sensitivity"]["ga_mutation_rates"]
    ga_base = {k: v for k, v in cfg["ga"].items() if k != "mutation_rate"}

    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for rate in mutation_rates:
        lengths: list[float] = []
        times: list[float] = []
        for seed in seeds:
            coords = generate_cities(num_cities, seed)
            dist_mat = compute_distance_matrix(coords)
            t0 = time.perf_counter()
            route, _ = solve_ga(dist_mat, mutation_rate=rate, seed=seed, **ga_base)
            elapsed = time.perf_counter() - t0
            length = route_length(route, dist_mat)
            lengths.append(length)
            times.append(elapsed)
            raw_rows.append(
                {
                    "algorithm": "GA",
                    "param_name": "mutation_rate",
                    "param_value": rate,
                    "seed": seed,
                    "length": round(length, 4),
                    "time_s": round(elapsed, 4),
                }
            )
        summary_rows.append(
            {
                "algorithm": "GA",
                "param_name": "mutation_rate",
                "param_value": rate,
                "mean_length": round(float(np.mean(lengths)), 4),
                "std_length": round(float(np.std(lengths)), 4),
                "mean_time_s": round(float(np.mean(times)), 4),
            }
        )
        logger.info(
            "GA sensitivity mutation_rate=%.2f mean=%.4f std=%.4f",
            rate,
            float(np.mean(lengths)),
            float(np.std(lengths)),
        )

    raw_csv = raw_dir / f"raw_ga_sensitivity_n{num_cities}.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "algorithm",
                "param_name",
                "param_value",
                "seed",
                "length",
                "time_s",
            ],
        )
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_csv = sum_dir / f"summary_ga_sensitivity_n{num_cities}.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "algorithm",
                "param_name",
                "param_value",
                "mean_length",
                "std_length",
                "mean_time_s",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_csv
