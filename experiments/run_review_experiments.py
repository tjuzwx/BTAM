"""
One-shot driver for all 4 review-revision experiments.

对应盲审 4 条意见:
    R1) 验证集质量退化敏感性          -> val_noise_sensitivity.py
    R2) AutoML / 启发式超参初值        -> automl_search.py
    R3) 概念分组语义稳定性 + 专家先验  -> concept_stability.py
    R4) 概率校准度 (ECE / Reliability) -> calibration_eval.py

Usage:
    python -m experiments.run_review_experiments --data_name compas --which all
    python -m experiments.run_review_experiments --data_name airbnb --which r1,r2
"""
import os
import sys
import argparse
import subprocess

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def run_r1(args):
    cmd = [
        sys.executable, os.path.join(THIS_DIR, 'val_noise_sensitivity.py'),
        '--data_name', args.data_name,
        '--results', os.path.join(args.results, 'val_noise'),
        '--num_epochs', str(args.num_epochs),
        '--seed', str(args.seed),
    ]
    print('>>>', ' '.join(cmd)); subprocess.run(cmd, check=False)


def run_r2(args):
    # 1) 先输出启发式
    cmd1 = [
        sys.executable, os.path.join(THIS_DIR, 'automl_search.py'),
        '--mode', 'heuristic',
        '--data_name', args.data_name,
        '--results', os.path.join(args.results, 'automl'),
        '--assumed_noise_ratio', str(args.assumed_noise_ratio),
    ]
    print('>>>', ' '.join(cmd1)); subprocess.run(cmd1, check=False)
    # 2) 再跑 Optuna (可选)
    if args.run_optuna:
        cmd2 = [
            sys.executable, os.path.join(THIS_DIR, 'automl_search.py'),
            '--mode', 'optuna',
            '--data_name', args.data_name,
            '--results', os.path.join(args.results, 'automl'),
            '--n_trials', str(args.n_trials),
            '--max_epochs', str(args.num_epochs),
        ]
        print('>>>', ' '.join(cmd2)); subprocess.run(cmd2, check=False)


def run_r3(args):
    cmd = [
        sys.executable, os.path.join(THIS_DIR, 'concept_stability.py'),
        '--data_name', args.data_name,
        '--n_concepts', str(args.n_concepts),
        '--n_windows', str(args.n_windows),
        '--results', os.path.join(args.results, 'concept_stability'),
    ]
    if args.priors:
        cmd += ['--priors', args.priors]
    print('>>>', ' '.join(cmd)); subprocess.run(cmd, check=False)


def run_r4(args):
    cmd = [
        sys.executable, os.path.join(THIS_DIR, 'calibration_eval.py'),
        '--data_name', args.data_name,
        '--ckpt', args.ckpt,
        '--results', os.path.join(args.results, 'calibration'),
        '--n_bins', str(args.n_bins),
    ]
    print('>>>', ' '.join(cmd)); subprocess.run(cmd, check=False)


REGISTRY = {'r1': run_r1, 'r2': run_r2, 'r3': run_r3, 'r4': run_r4}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_name', type=str, default='compas')
    p.add_argument('--which', type=str, default='all',
                   help='以逗号分隔: r1,r2,r3,r4 或 all')
    p.add_argument('--results', type=str, default='./logs/results/review/')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_epochs', type=int, default=30)
    # R2
    p.add_argument('--assumed_noise_ratio', type=float, default=0.0)
    p.add_argument('--run_optuna', action='store_true')
    p.add_argument('--n_trials', type=int, default=30)
    # R3
    p.add_argument('--n_concepts', type=int, default=4)
    p.add_argument('--n_windows', type=int, default=6)
    p.add_argument('--priors', type=str, default=None)
    # R4
    p.add_argument('--ckpt', type=str, default='')
    p.add_argument('--n_bins', type=int, default=15)
    return p.parse_args()


def main():
    args = parse_args()
    keys = list(REGISTRY.keys()) if args.which == 'all' else args.which.split(',')
    for k in keys:
        k = k.strip().lower()
        if k not in REGISTRY:
            print(f'[skip] unknown experiment "{k}"'); continue
        print('=' * 60)
        print(f'  Running {k.upper()}: {REGISTRY[k].__doc__ or ""}')
        print('=' * 60)
        REGISTRY[k](args)


if __name__ == '__main__':
    main()
