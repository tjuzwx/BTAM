import argparse
from copy import deepcopy
from pathlib import Path

from main import load_config, run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 干扰强度敏感性实验")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="outputs/noise_sensitivity")
    args = parser.parse_args()
    base = load_config(args.config)
    name = base["data"]["name"]
    if name in {"synthetic_regression", "airbnb", "cme", "adni"}:
        scenarios = [("pollution_rate", value) for value in (0.0, 0.1, 0.3)]
    else:
        scenarios = [("label_noise", value) for value in (0.0, 0.2, 0.4)]
    for key, value in scenarios:
        config = deepcopy(base)
        if name.startswith("synthetic"):
            config["data"][key] = value
        else:
            config["data"].setdefault("source", {})[key] = value
        config["output_dir"] = str(Path(args.output) / f"{key}_{value:g}")
        run_experiments(config)


if __name__ == "__main__":
    main()
