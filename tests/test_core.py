"""数据模块与贪心基线算法的单元测试。"""

from pathlib import Path

import numpy as np
import pytest

from ai_project.config import load_config
from ai_project.data import compute_distance_matrix, generate_cities, route_length
from ai_project.models import solve_greedy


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
