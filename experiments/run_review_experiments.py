import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="依次运行 BATM 补充实验")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    commands = [
        [sys.executable, "experiments/val_noise_sensitivity.py", "--config", args.config],
        [sys.executable, "experiments/automl_search.py", "--config", args.config],
        [sys.executable, "experiments/ablation.py", "--config", args.config],
    ]
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
