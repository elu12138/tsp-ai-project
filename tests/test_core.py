"""数据模块与核心优化算法的单元测试。"""

from pathlib import Path

import numpy as np
import pytest

from ai_project.config import load_config
from ai_project.data import compute_distance_matrix, generate_cities, route_length
from ai_project.evaluate import run_ga_sensitivity
from ai_project.models import solve_ga, solve_greedy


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


def test_greedy_produces_valid_tour() -> None:
    """贪心基线算法应输出包含全部城市的合法哈密顿回路。"""
    n = 12
    coords = generate_cities(n, seed=42)
    dist_mat = compute_distance_matrix(coords)
    route, hist = solve_greedy(dist_mat)
    assert len(route) == n
    assert set(route) == set(range(n))
    assert len(hist) == 1
    assert hist[0] == pytest.approx(route_length(route, dist_mat))
    assert hist[0] > 0.0


def test_ga_produces_valid_tour_and_reproducible() -> None:
    """遗传算法应生成合法回路且固定随机种子结果完全一致。"""
    n = 12
    coords = generate_cities(n, seed=42)
    dist_mat = compute_distance_matrix(coords)
    r1, h1 = solve_ga(dist_mat, pop_size=20, generations=15, mutation_rate=0.15, seed=7)
    r2, h2 = solve_ga(dist_mat, pop_size=20, generations=15, mutation_rate=0.15, seed=7)
    assert len(r1) == n
    assert set(r1) == set(range(n))
    assert len(h1) == 15
    assert r1 == r2
    assert h1 == h2
    assert h1[-1] <= h1[0]


def test_ga_rejects_invalid_params() -> None:
    """遗传算法遇到非法超参数时应抛出 ValueError。"""
    dist_mat = compute_distance_matrix(generate_cities(6, seed=42))
    with pytest.raises(ValueError, match="pop_size"):
        solve_ga(dist_mat, pop_size=2)
    with pytest.raises(ValueError, match="mutation_rate"):
        solve_ga(dist_mat, mutation_rate=1.5)


def test_ga_sensitivity_writes_csv(tmp_path: Path) -> None:
    """GA 参数敏感性函数应写出原始和汇总 CSV 文件。"""
    cfg = {
        "experiment": {
            "seeds": [42, 100],
            "num_cities": 8,
            "output_raw_dir": str(tmp_path / "raw"),
            "output_summary_dir": str(tmp_path / "summary"),
        },
        "ga": {"pop_size": 12, "generations": 5, "mutation_rate": 0.15},
        "sensitivity": {"ga_mutation_rates": [0.05, 0.2]},
    }
    summary_path = run_ga_sensitivity(cfg)
    assert summary_path.exists()
    assert (tmp_path / "raw" / "raw_ga_sensitivity_n8.csv").exists()
