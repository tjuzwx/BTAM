import argparse
from copy import deepcopy

from main import load_config, run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 表格数据实验")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=["airbnb", "cme", "adni"], required=True)
    parser.add_argument("--local-path")
    parser.add_argument("--dataset-id")
    parser.add_argument("--target-column")
    parser.add_argument("--allow-surrogate-data", action="store_true")
    parser.add_argument("--pollution-rate", type=float, default=0.0)
    parser.add_argument("--output", default="outputs/tabular")
    args = parser.parse_args()
    config = deepcopy(load_config(args.config))
    config["data"] = {
        "name": args.dataset,
        "source": {
            "local_path": args.local_path,
            "dataset_id": args.dataset_id,
            "target_column": args.target_column,
            "allow_surrogate_data": args.allow_surrogate_data,
            "pollution_rate": args.pollution_rate,
        },
    }
    config["output_dir"] = args.output
    run_experiments(config)


if __name__ == "__main__":
    main()
