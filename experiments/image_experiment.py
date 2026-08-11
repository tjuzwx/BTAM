import argparse
from copy import deepcopy

from main import load_config, run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 图像分类实验")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=["mnist", "celebamask_hq"], required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--output", default="outputs/image")
    args = parser.parse_args()
    config = deepcopy(load_config(args.config))
    source = {"cache_dir": args.cache_dir} if args.cache_dir else {}
    config["data"] = {"name": args.dataset, "source": source}
    config["output_dir"] = args.output
    run_experiments(config)


if __name__ == "__main__":
    main()
