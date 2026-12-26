# 实验数据说明

## 1. 数据来源与生成方式

本项目使用程序生成的二维欧氏平面旅行商问题（TSP）合成测试实例，不依赖受限第三方数据，也不包含任何个人隐私信息。

- **生成模块**：`src/ai_project/data.py` 中的 `generate_cities(num_cities, seed)`。
- **坐标分布**：在 $[0, 100] \times [0, 100]$ 二维平面上使用 `numpy.random.default_rng(seed)` 均匀采样。
- **距离度量**：对称二维欧氏距离矩阵（`compute_distance_matrix`）。

## 2. 实验规模与随机种子

- **主对比实验（`configs/default.yaml`）**：$N = 30$ 个城市，随机种子 `[42, 100, 2026]`（3 次独立重复）。
- **参数敏感性实验（`configs/param_sensitivity.yaml`）**：$N = 30$ 个城市，随机种子 `[42, 100, 2026]`，分别扫描 GA 变异率与 SA 降温系数。
- **规模鲁棒性实验（`configs/scale_n60.yaml`）**：$N = 60$ 个城市，随机种子 `[42, 100, 2026]`。

## 3. 许可说明

所有测试实例均由本项目代码按固定随机种子即时生成，遵循仓库根目录 `LICENSE`（MIT License）开源协议，任何人均可在干净环境中完全复现相同城市坐标。
