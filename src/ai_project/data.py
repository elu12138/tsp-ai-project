"""TSP 测试实例生成与路径度量模块。"""

import numpy as np
from numpy.typing import NDArray


def generate_cities(num_cities: int, seed: int) -> NDArray[np.float64]:
    """生成二维平面上的随机城市坐标。

    Args:
        num_cities: 城市数量，必须大于等于 3。
        seed: 固定随机种子，用于保证测试实例完全可复现。

    Returns:
        形状为 (num_cities, 2) 的 float64 坐标数组，坐标均匀分布在 [0, 100]。

    Raises:
        ValueError: 当城市数量小于 3 时抛出。
    """
    if num_cities < 3:
        raise ValueError(f"num_cities must be at least 3, got {num_cities}")
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 100.0, size=(num_cities, 2)).astype(np.float64)


def compute_distance_matrix(coords: NDArray[np.float64]) -> NDArray[np.float64]:
    """计算城市间的对称欧氏距离矩阵。

    Args:
        coords: 形状为 (num_cities, 2) 的二维城市坐标数组。

    Returns:
        形状为 (num_cities, num_cities) 的非负对称距离矩阵。

    Raises:
        ValueError: 当坐标数组维度或列数不符合要求时抛出。
    """
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] < 3:
        raise ValueError(
            f"coords must have shape (N, 2) with N >= 3, got {coords.shape}"
        )
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))


def route_length(route: list[int], dist_matrix: NDArray[np.float64]) -> float:
    """计算闭环路径（哈密顿回路）的总欧氏长度。

    Args:
        route: 城市访问顺序列表，长度为 N 且为 0..N-1 的排列。
        dist_matrix: 形状为 (N, N) 的距离矩阵。

    Returns:
        闭环路径总长度。

    Raises:
        ValueError: 当路径为空或与距离矩阵规模不匹配时抛出。
    """
    n = len(route)
    if n == 0 or n != dist_matrix.shape[0]:
        raise ValueError(
            f"route length ({n}) must match dist_matrix size ({dist_matrix.shape[0]})"
        )
    total = 0.0
    for i in range(n):
        total += float(dist_matrix[route[i], route[(i + 1) % n]])
    return total
