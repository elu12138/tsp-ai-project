"""TSP 求解算法实现模块。"""

import random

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


def solve_ga(
    dist_matrix: NDArray[np.float64],
    pop_size: int = 80,
    generations: int = 200,
    mutation_rate: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[float]]:
    """遗传算法（GA）求解 TSP。

    采用精英保留策略（保留前 20% 个体）、顺序交叉（Order Crossover, OX）
    与随机两点交换变异算子。总路径评估次数为 pop_size * generations。

    Args:
        dist_matrix: 形状为 (N, N) 的对称距离矩阵。
        pop_size: 种群规模，必须大于等于 4。
        generations: 进化代数，必须大于等于 1。
        mutation_rate: 变异概率，取值范围为 [0.0, 1.0]。
        seed: 固定随机种子。

    Returns:
        包含最优访问路径列表与每代全局最优路径长度历史的二元组。

    Raises:
        ValueError: 当超参数超出合法范围时抛出。
    """
    if pop_size < 4:
        raise ValueError(f"pop_size must be at least 4, got {pop_size}")
    if generations < 1:
        raise ValueError(f"generations must be at least 1, got {generations}")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError(f"mutation_rate must be in [0, 1], got {mutation_rate}")

    rng = random.Random(seed)
    n = dist_matrix.shape[0]
    base = list(range(n))
    population = [rng.sample(base, n) for _ in range(pop_size)]
    history: list[float] = []

    best_route = population[0][:]
    best_dist = route_length(best_route, dist_matrix)

    for _ in range(generations):
        scored = [(route_length(ind, dist_matrix), ind) for ind in population]
        scored.sort(key=lambda item: item[0])
        if scored[0][0] < best_dist:
            best_dist = scored[0][0]
            best_route = scored[0][1][:]
        history.append(best_dist)

        elite_count = max(2, pop_size // 5)
        elites = [ind[:] for _, ind in scored[:elite_count]]
        new_pop = elites[:]
        while len(new_pop) < pop_size:
            p1, p2 = rng.sample(elites, 2)
            cut1, cut2 = sorted(rng.sample(range(n), 2))
            child = [-1] * n
            child[cut1:cut2] = p1[cut1:cut2]
            used = set(child[cut1:cut2])
            fill = [gene for gene in p2 if gene not in used]
            idx = 0
            for i in range(n):
                if child[i] == -1:
                    child[i] = fill[idx]
                    idx += 1
            if rng.random() < mutation_rate:
                i, j = rng.sample(range(n), 2)
                child[i], child[j] = child[j], child[i]
            new_pop.append(child)
        population = new_pop

    return best_route, history
