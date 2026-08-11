import argparse
from copy import deepcopy
from pathlib import Path

from main import load_config, run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 组件消融实验")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="outputs/ablation")
    args = parser.parse_args()
    base = load_config(args.config)
    variants = {
        "batm": None,
        "n1": 1,
        "n2": 2,
        "no_upper": None,
        "no_concept": None,
        "no_tucker": None,
        "batm_minus": None,
        "cond_weight": None,
    }
    for variant, order in variants.items():
        config = deepcopy(base)
        config["ablation"] = "batm" if variant in {"n1", "n2"} else variant
        if order is not None:
            config["model"]["order"] = order
        config["output_dir"] = str(Path(args.output) / variant)
        run_experiments(config)


if __name__ == "__main__":
    main()
