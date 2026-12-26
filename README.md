# TSP 智能优化算法对比与参数鲁棒性研究 (`tsp-ai-project`)

基于 Python 工程规范构建的旅行商问题（Traveling Salesman Problem, TSP）多算法求解与对比实验平台，对贪心算法（Greedy）、遗传算法（GA）与模拟退火算法（SA）在相同计算预算与多随机种子下的求解精度、收敛特性、参数敏感性与规模鲁棒性进行系统定量比较。

## 1. 问题定义与适用场景

旅行商问题要求在二维欧氏平面上的 $N$ 座城市之间寻找一条访问每座城市恰好一次并最终返回起点的最短闭环路径（哈密顿回路），属于典型的 NP-Hard 组合优化问题，广泛应用于物流配送、路径规划与基因测序拼接等场景。

- **输入**：二维平面 $[0, 100]^2$ 上随机生成的 $N$ 座城市坐标及对应对称欧氏距离矩阵 $D \in \mathbb{R}^{N \times N}$。
- **输出**：合法城市访问排列 $\pi = (\pi_0, \pi_1, \dots, \pi_{N-1})$、总路径长度 $L(\pi)$ 及迭代收敛轨迹。
- **核心功能**：可复现测试实例生成、Greedy/GA/SA 三种求解器实现、统一计算预算对照实验、GA/SA 超参数敏感性扫描、规模扩展鲁棒性实验及自动化表格与图表生成。

## 2. 方法概述与系统架构

本项目遵循关注点分离原则，采用标准 `src/` 包布局：

```text
configs/*.yaml ──► config.py (加载配置) ──► cli.py (命令行调度)
                                               │
                                               ▼
                                          evaluate.py
                                      ┌────────┴────────┐
                                      ▼                 ▼
                                   data.py          models.py
                            (实例生成/距离/度量)  (Greedy / GA / SA)
                                      └────────┬────────┘
                                               ▼
                              results/raw/*.csv & results/summary/*.{csv,png}
```

- **Greedy（基线对照）**：最近邻启发式算法，时间复杂度 $O(N^2)$。
- **GA（遗传算法）**：精英保留（前 20%）+ 顺序交叉（Order Crossover, OX）+ 随机两点交换变异，默认 `pop_size=80, generations=200`（总路径评估预算 16,000 次）。
- **SA（模拟退火）**：2-opt 片段翻转邻域 + Metropolis 概率接受准则 + 几何降温策略，默认 `initial_temp=1000.0, cooling_rate=0.995, max_iter=16000`（与 GA 保持等评估预算对齐）。

## 3. 环境要求与安装步骤

- **Python 版本**：Python >= 3.11（CI 在 Python 3.11 上验证，本地亦兼容 Python 3.11–3.14）。
- **核心依赖**：`numpy>=1.26`、`matplotlib>=3.8`、`pyyaml>=6.0`。
- **开发依赖**：`pytest>=8.0`、`pytest-cov>=5.0`、`ruff>=0.8`。

推荐在干净虚拟环境中按以下命令安装为可编辑包：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## 4. 数据获取与目录放置

本项目无需手工下载外部受限数据集。所有二维欧氏平面测试实例均由 `src/ai_project/data.py` 根据固定随机种子 `[42, 100, 2026]` 即时生成，详见 [`data/README.md`](data/README.md)。

## 5. 最小可运行示例

查看命令行帮助并运行主对比实验（$N = 30$，耗时约 1 秒）：

```bash
python -m ai_project.cli --help
python -m ai_project.cli --config configs/default.yaml --mode compare
```

## 6. 完整实验运行命令

```bash
# 1. 主对比实验（N=30，3 个随机种子）
python -m ai_project.cli --config configs/default.yaml --mode compare

# 2. 参数敏感性实验（N=30，GA 变异率与 SA 降温系数）
python -m ai_project.cli --config configs/param_sensitivity.yaml --mode sensitivity

# 3. 规模鲁棒性实验（N=60，3 个随机种子）
python -m ai_project.cli --config configs/scale_n60.yaml --mode compare
```

预期输出文件将自动写入 `results/raw/`（原始逐次运行 CSV）与 `results/summary/`（均值±标准差汇总 CSV 及高分辨率 PNG 图表）。

## 7. 测试与代码质量检查命令

```bash
ruff check .
ruff format --check .
pytest -q
pytest --cov=ai_project --cov-report=term-missing
```

## 8. 主要实验结果与指标口径

- **主要指标**：闭环路径总欧氏距离（`Tour Length`，越小越好），在 3 个固定随机种子 `[42, 100, 2026]` 上报告均值 ± 标准差。
- **辅助指标**：单次求解端到端运行时间（秒，越小越好）及等评估预算收敛曲线。
- **复现说明**：固定随机种子保证相同流程、完全一致的城市坐标与可重复的统计结论；CPU 单次运行耗时受硬件负载影响存在合理毫秒级波动。

### 主对比与规模鲁棒性结果汇总

| 城市规模 | 算法 | 平均路径长度 | 标准差 | 最优值 | 最差值 | 平均耗时 (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $N = 30$ | Greedy | 584.0245 | 13.2784 | 565.8980 | 597.3359 | 0.0001 |
| $N = 30$ | GA | 574.0858 | 26.3487 | 546.4955 | 609.5711 | 0.1349 |
| $N = 30$ | **SA** | **478.5728** | **11.6053** | **467.2250** | **494.5153** | 0.1092 |
| $N = 60$ | Greedy | 760.8767 | 69.7726 | 702.6796 | 858.9835 | 0.0004 |
| $N = 60$ | GA | 1115.4133 | 26.5770 | 1085.0051 | 1149.7488 | 0.2350 |
| $N = 60$ | **SA** | **663.8172** | **19.8427** | **642.4627** | **690.2611** | 0.1731 |

### 参数敏感性结果摘要（$N = 30$，3 个随机种子）

- **GA 变异率（`mutation_rate`）**：`0.02` → `703.67 ± 66.72`，`0.08` → `568.48 ± 59.19`，`0.15` → `574.09 ± 26.35`，`0.30` → `574.42 ± 18.02`，`0.50` → `512.72 ± 23.23`。
- **SA 降温系数（`cooling_rate`）**：`0.95` → `488.25 ± 5.31`，`0.98` → `488.51 ± 26.29`，`0.995` → `478.57 ± 11.61`，`0.999` → `472.41 ± 12.91`。

## 9. 目录结构

```text
tsp-ai-project/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml
├── configs/
│   ├── default.yaml               # N=30 主对比实验配置
│   ├── param_sensitivity.yaml     # N=30 GA/SA 参数敏感性配置
│   └── scale_n60.yaml             # N=60 规模鲁棒性配置
├── data/
│   └── README.md                  # 合成实例说明与许可
├── results/
│   ├── raw/                       # 逐次运行原始 CSV 日志
│   └── summary/                   # 汇总统计 CSV 与高清对比图
├── src/ai_project/
│   ├── __init__.py
│   ├── cli.py                     # 命令行入口
│   ├── config.py                  # YAML 配置加载
│   ├── data.py                    # 城市生成与欧氏距离计算
│   ├── evaluate.py                # 实验调度、统计汇总与绘图
│   └── models.py                  # Greedy / GA / SA 算法实现
├── tests/
│   ├── __init__.py
│   └── test_core.py               # 单元测试、边界检查与端到端冒烟测试
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
└── README.md
```

## 10. 团队分工与贡献说明

团队协作以本仓库 GitHub Issues、Pull Requests 与 Commit 记录为客观证据：

| 角色 | GitHub 账号 | 核心职责 | 关键协作证据 |
| :---: | :---: | :--- | :--- |
| 组长 A | `@elu12138` | 仓库搭建、工程框架、数据生成、贪心基线、CI 配置、代码审查合并、全套实验复现与版本发布 | Initial base commit、PR #2/#4 Review & Merge、`v1.0.0` Release |
| 组员 B | `@soyorin486` | 遗传算法（GA）实现、变异率敏感性实验设计与 GA 单元测试 | Issue #1、PR #2 (`feature/1-ga-and-sensitivity`) |
| 组员 C | `@eenneenn-crypto` | 模拟退火（SA）实现、联合评估绘图脚本、CLI 完善与端到端冒烟测试 | Issue #3、PR #4 (`feature/3-sa-eval-and-tests`) |

## 11. 已知限制与失败处理

- **GA 在较大规模下的退化现象**：当城市规模扩大至 $N = 60$ 且评估预算固定为 16,000 次时，采用纯交换变异的 GA 难以在有限代数内消除大量路径交叉，性能弱于贪心基线；后续可通过引入 2-opt 局部搜索构成混合遗传算法（Memetic Algorithm）改进。
- **输入异常处理**：配置缺失抛出 `FileNotFoundError`，非法城市数、维度或算法超参数均在入口处尽早抛出 `ValueError` 并记录日志，避免带病运行。

## 12. 许可证与第三方来源

- 本项目遵循 [MIT License](LICENSE) 开源协议。
- 所有算法均基于教材经典定义独立实现，仅依赖 NumPy、Matplotlib、PyYAML 等标准开源科学计算库，未直接复制受限第三方代码或外部数据集。
