"""命令行运行入口。"""

import argparse
import logging
from pathlib import Path

from ai_project.config import load_config
from ai_project.evaluate import run_experiments, run_param_sensitivity


def main() -> None:
    """解析命令行参数并启动主对比或参数敏感性实验。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run TSP Multi-Algorithm Comparison and Sensitivity Experiments"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--mode",
        choices=["compare", "sensitivity", "all"],
        default="compare",
        help="Experiment mode: compare (default), sensitivity, or all",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.mode in {"compare", "all"}:
        summary_path = run_experiments(cfg)
        print(f"Comparison experiment finished! Summary saved to: {summary_path}")

    if args.mode in {"sensitivity", "all"}:
        if "sensitivity" not in cfg:
            raise ValueError(
                f"Config {args.config} does not contain a 'sensitivity' section."
            )
        sens_path = run_param_sensitivity(cfg)
        print(f"Sensitivity experiment finished! Summary saved to: {sens_path}")


if __name__ == "__main__":
    main()
