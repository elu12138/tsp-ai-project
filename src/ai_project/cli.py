"""命令行运行入口。"""

import argparse
import logging
from pathlib import Path

from ai_project.config import load_config
from ai_project.evaluate import run_experiments


def main() -> None:
    """解析命令行参数并启动实验。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run TSP Multi-Algorithm Comparison Experiments"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_experiments(cfg)
    print("Experiments finished successfully! Check results/ directory.")


if __name__ == "__main__":
    main()
