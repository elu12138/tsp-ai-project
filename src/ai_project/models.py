"""TSP 求解算法实现模块。"""

import numpy as np
from numpy.typing import NDArray

from ai_project.data import route_length


def solve_greedy(dist_matrix: NDArray[np.float64]) -> tuple[list[int], list[float]]:
    """贪心算法（最近邻启发式）求解 TSP，作为基准对照方法。

    从城市 0 出发，每一步选择尚未访问且距离当前城市最近的下一座城市，
    最终返回起点构成闭环。时间复杂度为 O(N^2)。

    Args:
        dist_matrix: 形状为 (N, N) 的对称距离矩阵。

    Returns:
        包含最优访问路径列表与收敛历史记录列表的二元组。
    """
    n = dist_matrix.shape[0]
    unvisited = set(range(1, n))
    route = [0]
    while unvisited:
        curr = route[-1]
        nxt = min(unvisited, key=lambda city: float(dist_matrix[curr, city]))
        route.append(nxt)
        unvisited.remove(nxt)
    best_len = route_length(route, dist_matrix)
    return route, [best_len]
