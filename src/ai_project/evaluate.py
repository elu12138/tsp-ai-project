"""实验运行、结果汇总、参数敏感性分析与图表生成模块。"""

import csv
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from ai_project.data import compute_distance_matrix, generate_cities, route_length
from ai_project.models import solve_ga, solve_greedy, solve_sa

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

METHOD_ORDER = ["Greedy", "GA", "SA"]
METHOD_COLORS = {"Greedy": "#6B7280", "GA": "#2563EB", "SA": "#DC2626"}


def run_experiments(cfg: dict[str, Any]) -> Path:
    """运行多算法主对比实验，自动保存原始/汇总 CSV 与高质量对比图表。

    Args:
        cfg: 配置字典，需包含 experiment、ga、sa 三个配置节。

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

    raw_rows: list[dict[str, Any]] = []
    histories: dict[str, list[list[float]]] = {m: [] for m in METHOD_ORDER}
    sample_coords = None
    sample_routes: dict[str, list[int]] = {}
    sample_lengths: dict[str, float] = {}

    for seed in seeds:
        coords = generate_cities(num_cities, seed)
        dist_mat = compute_distance_matrix(coords)
        if sample_coords is None:
            sample_coords = coords

        # 1. Greedy baseline
        t0 = time.perf_counter()
        g_route, g_hist = solve_greedy(dist_mat)
        g_time = time.perf_counter() - t0
        g_len = route_length(g_route, dist_mat)
        raw_rows.append(
            {
                "method": "Greedy",
                "seed": seed,
                "length": round(g_len, 4),
                "time_s": round(g_time, 6),
            }
        )
        histories["Greedy"].append(g_hist * cfg["ga"]["generations"])

        # 2. Genetic Algorithm (GA)
        t0 = time.perf_counter()
        ga_route, ga_hist = solve_ga(dist_mat, seed=seed, **cfg["ga"])
        ga_time = time.perf_counter() - t0
        ga_len = route_length(ga_route, dist_mat)
        raw_rows.append(
            {
                "method": "GA",
                "seed": seed,
                "length": round(ga_len, 4),
                "time_s": round(ga_time, 6),
            }
        )
        histories["GA"].append(ga_hist)

        # 3. Simulated Annealing (SA)
        t0 = time.perf_counter()
        sa_route, sa_hist = solve_sa(dist_mat, seed=seed, **cfg["sa"])
        sa_time = time.perf_counter() - t0
        sa_len = route_length(sa_route, dist_mat)
        raw_rows.append(
            {
                "method": "SA",
                "seed": seed,
                "length": round(sa_len, 4),
                "time_s": round(sa_time, 6),
            }
        )
        histories["SA"].append(sa_hist)

        logger.info(
            "N=%d seed=%d | Greedy=%.2f (%.4fs) | GA=%.2f (%.4fs) | SA=%.2f (%.4fs)",
            num_cities,
            seed,
            g_len,
            g_time,
            ga_len,
            ga_time,
            sa_len,
            sa_time,
        )

        if seed == seeds[0]:
            sample_routes = {"Greedy": g_route, "GA": ga_route, "SA": sa_route}
            sample_lengths = {"Greedy": g_len, "GA": ga_len, "SA": sa_len}

    # 保存原始结果 CSV
    raw_csv = raw_dir / f"raw_results_n{num_cities}.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "seed", "length", "time_s"])
        writer.writeheader()
        writer.writerows(raw_rows)

    # 保存汇总统计 CSV（均值、标准差、最优与最差值）
    summary_csv = sum_dir / f"summary_n{num_cities}.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "mean_length",
                "std_length",
                "min_length",
                "max_length",
                "mean_time_s",
            ]
        )
        for method in METHOD_ORDER:
            lens = [r["length"] for r in raw_rows if r["method"] == method]
            times = [r["time_s"] for r in raw_rows if r["method"] == method]
            writer.writerow(
                [
                    method,
                    round(float(np.mean(lens)), 4),
                    round(float(np.std(lens)), 4),
                    round(float(np.min(lens)), 4),
                    round(float(np.max(lens)), 4),
                    round(float(np.mean(times)), 4),
                ]
            )

    # 绘制收敛曲线图（含均值曲线与标准差阴影带）
    eval_budget = cfg["ga"]["pop_size"] * cfg["ga"]["generations"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for method in METHOD_ORDER:
        min_len = min(len(h) for h in histories[method])
        arr = np.array([h[:min_len] for h in histories[method]], dtype=np.float64)
        mean_curve = np.mean(arr, axis=0)
        std_curve = np.std(arr, axis=0)
        x_axis = np.arange(1, min_len + 1)
        color = METHOD_COLORS[method]
        linestyle = "--" if method == "Greedy" else "-"
        ax.plot(
            x_axis,
            mean_curve,
            label=f"{method} (final={mean_curve[-1]:.1f})",
            color=color,
            linewidth=2.0,
            linestyle=linestyle,
        )
        if method != "Greedy":
            ax.fill_between(
                x_axis,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=color,
                alpha=0.14,
            )

    ax.set_title(
        f"Convergence Comparison on TSP (N={num_cities}, 3 Seeds, Budget={eval_budget})"
    )
    ax.set_xlabel("Evaluation Stage (1 Stage = 80 Tour Evaluations)")
    ax.set_ylabel("Best Tour Length (Euclidean Distance, Lower is Better)")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(sum_dir / f"convergence_n{num_cities}.png", dpi=220)
    plt.close(fig)

    # 绘制代表性种子（Seed=seeds[0]）的城市路径对比图
    if sample_coords is not None:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
        for ax, method in zip(axes, METHOD_ORDER, strict=True):
            rt = sample_routes[method]
            ordered = np.vstack([sample_coords[rt], sample_coords[rt[0]]])
            color = METHOD_COLORS[method]
            ax.plot(
                ordered[:, 0],
                ordered[:, 1],
                "-o",
                color=color,
                linewidth=1.5,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.3,
            )
            ax.scatter(
                sample_coords[rt[0], 0],
                sample_coords[rt[0], 1],
                color="#111827",
                s=45,
                zorder=5,
                label="Start City",
            )
            ax.set_title(f"{method} (Seed={seeds[0]}, L={sample_lengths[method]:.2f})")
            ax.set_xlabel("X Coordinate")
            ax.set_ylabel("Y Coordinate")
            ax.set_xlim(-4, 104)
            ax.set_ylim(-4, 104)
            ax.grid(True, linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(sum_dir / f"routes_n{num_cities}.png", dpi=220)
        plt.close(fig)

    return summary_csv


def run_ga_sensitivity(cfg: dict[str, Any]) -> Path:
    """运行遗传算法变异率参数敏感性实验并导出原始与汇总 CSV。

    Args:
        cfg: 包含 experiment、ga 与 sensitivity 配置节的字典。

    Returns:
        生成的 GA 敏感性汇总统计 CSV 文件路径。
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


def run_param_sensitivity(cfg: dict[str, Any]) -> Path:
    """运行 GA 变异率与 SA 降温系数的联合参数敏感性实验并生成误差棒对比图。

    Args:
        cfg: 包含 experiment、ga、sa 与 sensitivity 配置节的字典。

    Returns:
        生成的联合参数敏感性汇总 CSV 文件路径。
    """
    exp_cfg = cfg["experiment"]
    seeds: list[int] = exp_cfg["seeds"]
    num_cities: int = exp_cfg["num_cities"]
    raw_dir = Path(exp_cfg["output_raw_dir"])
    sum_dir = Path(exp_cfg["output_summary_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    sum_dir.mkdir(parents=True, exist_ok=True)

    ga_rates: list[float] = cfg["sensitivity"]["ga_mutation_rates"]
    sa_rates: list[float] = cfg["sensitivity"]["sa_cooling_rates"]
    ga_base = {k: v for k, v in cfg["ga"].items() if k != "mutation_rate"}
    sa_base = {k: v for k, v in cfg["sa"].items() if k != "cooling_rate"}

    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    # 1. GA mutation_rate sweep
    ga_means: list[float] = []
    ga_stds: list[float] = []
    for rate in ga_rates:
        lens: list[float] = []
        times: list[float] = []
        for seed in seeds:
            dist_mat = compute_distance_matrix(generate_cities(num_cities, seed))
            t0 = time.perf_counter()
            route, _ = solve_ga(dist_mat, mutation_rate=rate, seed=seed, **ga_base)
            elapsed = time.perf_counter() - t0
            length = route_length(route, dist_mat)
            lens.append(length)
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
        mean_l = float(np.mean(lens))
        std_l = float(np.std(lens))
        ga_means.append(mean_l)
        ga_stds.append(std_l)
        summary_rows.append(
            {
                "algorithm": "GA",
                "param_name": "mutation_rate",
                "param_value": rate,
                "mean_length": round(mean_l, 4),
                "std_length": round(std_l, 4),
                "mean_time_s": round(float(np.mean(times)), 4),
            }
        )
        logger.info("GA mutation_rate=%.3f -> %.2f +/- %.2f", rate, mean_l, std_l)

    # 2. SA cooling_rate sweep
    sa_means: list[float] = []
    sa_stds: list[float] = []
    for rate in sa_rates:
        lens = []
        times = []
        for seed in seeds:
            dist_mat = compute_distance_matrix(generate_cities(num_cities, seed))
            t0 = time.perf_counter()
            route, _ = solve_sa(dist_mat, cooling_rate=rate, seed=seed, **sa_base)
            elapsed = time.perf_counter() - t0
            length = route_length(route, dist_mat)
            lens.append(length)
            times.append(elapsed)
            raw_rows.append(
                {
                    "algorithm": "SA",
                    "param_name": "cooling_rate",
                    "param_value": rate,
                    "seed": seed,
                    "length": round(length, 4),
                    "time_s": round(elapsed, 4),
                }
            )
        mean_l = float(np.mean(lens))
        std_l = float(np.std(lens))
        sa_means.append(mean_l)
        sa_stds.append(std_l)
        summary_rows.append(
            {
                "algorithm": "SA",
                "param_name": "cooling_rate",
                "param_value": rate,
                "mean_length": round(mean_l, 4),
                "std_length": round(std_l, 4),
                "mean_time_s": round(float(np.mean(times)), 4),
            }
        )
        logger.info("SA cooling_rate=%.3f -> %.2f +/- %.2f", rate, mean_l, std_l)

    raw_csv = raw_dir / f"raw_param_sensitivity_n{num_cities}.csv"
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

    summary_csv = sum_dir / f"summary_param_sensitivity_n{num_cities}.csv"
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

    # 绘制双子图参数敏感性对比图（均值 ± 标准差误差棒）
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    axes[0].errorbar(
        [str(r) for r in ga_rates],
        ga_means,
        yerr=ga_stds,
        fmt="-o",
        color=METHOD_COLORS["GA"],
        linewidth=2.0,
        capsize=5,
    )
    axes[0].set_title(f"GA Sensitivity to Mutation Rate (N={num_cities})")
    axes[0].set_xlabel("Mutation Rate")
    axes[0].set_ylabel("Tour Length (Mean +/- SD, Lower is Better)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].errorbar(
        [str(r) for r in sa_rates],
        sa_means,
        yerr=sa_stds,
        fmt="-s",
        color=METHOD_COLORS["SA"],
        linewidth=2.0,
        capsize=5,
    )
    axes[1].set_title(f"SA Sensitivity to Cooling Rate (N={num_cities})")
    axes[1].set_xlabel("Cooling Rate")
    axes[1].set_ylabel("Tour Length (Mean +/- SD, Lower is Better)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(sum_dir / f"param_sensitivity_n{num_cities}.png", dpi=220)
    plt.close(fig)

    return summary_csv
