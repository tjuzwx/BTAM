import argparse
from copy import deepcopy
from pathlib import Path

from main import load_config, run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 论文网格调参")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="outputs/lambda_search")
    args = parser.parse_args()
    config = deepcopy(load_config(args.config))
    config["output_dir"] = args.output
    config["optimization"]["lambda_values"] = [1e-4, 1e-3, 1e-2, 1e-1]
    run_experiments(config)


if __name__ == "__main__":
    main()
