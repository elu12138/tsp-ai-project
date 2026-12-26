"""数据模块、核心优化算法与端到端冒烟流程的单元测试。"""

from pathlib import Path

import numpy as np
import pytest

from ai_project.config import load_config
from ai_project.data import compute_distance_matrix, generate_cities, route_length
from ai_project.evaluate import (
    run_experiments,
    run_ga_sensitivity,
    run_param_sensitivity,
)
from ai_project.models import solve_ga, solve_greedy, solve_sa


def test_generate_cities_reproducible_and_bounded() -> None:
    """固定随机种子生成的城市坐标应完全一致且位于 [0, 100]。"""
    c1 = generate_cities(10, seed=42)
    c2 = generate_cities(10, seed=42)
    assert c1.shape == (10, 2)
    assert np.array_equal(c1, c2)
    assert float(c1.min()) >= 0.0
    assert float(c1.max()) <= 100.0


def test_data_module_rejects_invalid_inputs() -> None:
    """非法城市数量、维度或路径长度应触发 ValueError。"""
    with pytest.raises(ValueError, match="at least 3"):
        generate_cities(2, seed=42)

    with pytest.raises(ValueError, match="shape"):
        compute_distance_matrix(np.zeros((5, 3), dtype=np.float64))

    coords = generate_cities(5, seed=42)
    dist = compute_distance_matrix(coords)
    with pytest.raises(ValueError, match="must match"):
        route_length([0, 1, 2], dist)


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    """不存在的配置文件应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.yaml")


def test_all_solvers_produce_valid_tours() -> None:
    """三种求解算法均应输出合法的哈密顿回路且路径长度为正。"""
    n = 12
    coords = generate_cities(n, seed=42)
    dist_mat = compute_distance_matrix(coords)

    for solver_fn in [
        lambda d: solve_greedy(d),
        lambda d: solve_ga(d, pop_size=20, generations=10, seed=42),
        lambda d: solve_sa(d, max_iter=200, seed=42),
    ]:
        route, hist = solver_fn(dist_mat)
        assert len(route) == n
        assert set(route) == set(range(n))
        assert len(hist) >= 1
        assert route_length(route, dist_mat) > 0.0


def test_ga_and_sa_reproducible_under_fixed_seed() -> None:
    """固定随机种子时，GA 与 SA 两次运行结果应完全一致。"""
    dist_mat = compute_distance_matrix(generate_cities(12, seed=42))

    ga_r1, ga_h1 = solve_ga(dist_mat, pop_size=20, generations=15, seed=7)
    ga_r2, ga_h2 = solve_ga(dist_mat, pop_size=20, generations=15, seed=7)
    assert ga_r1 == ga_r2
    assert ga_h1 == ga_h2

    sa_r1, sa_h1 = solve_sa(dist_mat, max_iter=300, seed=7)
    sa_r2, sa_h2 = solve_sa(dist_mat, max_iter=300, seed=7)
    assert sa_r1 == sa_r2
    assert sa_h1 == sa_h2


def test_solvers_reject_invalid_params() -> None:
    """GA 与 SA 遇到非法超参数时应抛出 ValueError。"""
    dist_mat = compute_distance_matrix(generate_cities(6, seed=42))
    with pytest.raises(ValueError, match="pop_size"):
        solve_ga(dist_mat, pop_size=2)
    with pytest.raises(ValueError, match="mutation_rate"):
        solve_ga(dist_mat, mutation_rate=1.5)
    with pytest.raises(ValueError, match="initial_temp"):
        solve_sa(dist_mat, initial_temp=-10.0)
    with pytest.raises(ValueError, match="cooling_rate"):
        solve_sa(dist_mat, cooling_rate=1.0)


def test_end_to_end_compare_and_sensitivity_smoke(tmp_path: Path) -> None:
    """端到端冒烟测试：完整跑通主对比、敏感性分析及图表导出。"""
    cfg = {
        "experiment": {
            "name": "smoke_test",
            "seeds": [42, 100],
            "num_cities": 8,
            "output_raw_dir": str(tmp_path / "raw"),
            "output_summary_dir": str(tmp_path / "summary"),
        },
        "ga": {"pop_size": 12, "generations": 5, "mutation_rate": 0.15},
        "sa": {"initial_temp": 100.0, "cooling_rate": 0.95, "max_iter": 100},
        "sensitivity": {
            "ga_mutation_rates": [0.05, 0.2],
            "sa_cooling_rates": [0.90, 0.98],
        },
    }
    compare_csv = run_experiments(cfg)
    assert compare_csv.exists()
    assert (tmp_path / "raw" / "raw_results_n8.csv").exists()
    assert (tmp_path / "summary" / "convergence_n8.png").exists()
    assert (tmp_path / "summary" / "routes_n8.png").exists()

    ga_sens_csv = run_ga_sensitivity(cfg)
    assert ga_sens_csv.exists()

    sens_csv = run_param_sensitivity(cfg)
    assert sens_csv.exists()
    assert (tmp_path / "raw" / "raw_param_sensitivity_n8.csv").exists()
    assert (tmp_path / "summary" / "param_sensitivity_n8.png").exists()
