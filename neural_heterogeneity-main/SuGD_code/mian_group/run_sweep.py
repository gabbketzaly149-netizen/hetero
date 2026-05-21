"""
Sweep script: run group-hetero experiment for G = 2, 4, 8, 16
and collect comparison results against full_hetero and full_homo baselines.

Usage:
  cd SuGD_code
  python mian_group/run_sweep.py --dataset SHD --warmup_epochs 10 --nb_epochs 30
"""

import os
import sys
_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

import subprocess
import argparse
import json
from datetime import datetime

parser = argparse.ArgumentParser(description='Sweep G values for group-hetero comparison')
parser.add_argument('--dataset', type=str, default='SHD')
parser.add_argument('--warmup_epochs', type=int, default=10)
parser.add_argument('--nb_epochs', type=int, default=30)
parser.add_argument('--seed', type=int, default=1000)
parser.add_argument('--g_values', type=int, nargs='+', default=[2, 4, 8, 16])
parser.add_argument('--run_baselines', action='store_true', default=True,
                    help='Also run full_hetero and full_homo baselines')
args = parser.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)

results = {}

print("=" * 70)
print("Group-Hetero Sweep: G = {}".format(args.g_values))
print("Dataset: {}, Epochs: {} ({} warmup)".format(
    args.dataset, args.nb_epochs, args.warmup_epochs))
print("Started at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("=" * 70)

# Run group-hetero for each G
for G in args.g_values:
    print("\n" + "-" * 70)
    print("Running G = {} ...".format(G))
    print("-" * 70)
    cmd = [
        sys.executable, os.path.join(script_dir, "main_group_hetero.py"),
        "--dataset", args.dataset,
        "--group_num", str(G),
        "--warmup_epochs", str(args.warmup_epochs),
        "--nb_epochs", str(args.nb_epochs),
        "--seed", str(args.seed),
    ]
    result = subprocess.run(cmd, cwd=project_dir, capture_output=False)
    results["G={}".format(G)] = "done" if result.returncode == 0 else "FAILED"

# Run baselines
if args.run_baselines:
    print("\n" + "-" * 70)
    print("Running full_hetero baseline...")
    print("-" * 70)
    cmd = [
        sys.executable, os.path.join(project_dir, "main_full_hetero.py"),
        "--dataset", args.dataset,
        "--nb_epochs", str(args.nb_epochs),
        "--seed", str(args.seed),
    ]
    result = subprocess.run(cmd, cwd=project_dir, capture_output=False)
    results["full_hetero"] = "done" if result.returncode == 0 else "FAILED"

    print("\n" + "-" * 70)
    print("Running full_homo baseline...")
    print("-" * 70)
    cmd = [
        sys.executable, os.path.join(project_dir, "main_full_homo.py"),
        "--dataset", args.dataset,
        "--nb_epochs", str(args.nb_epochs),
        "--seed", str(args.seed),
    ]
    result = subprocess.run(cmd, cwd=project_dir, capture_output=False)
    results["full_homo"] = "done" if result.returncode == 0 else "FAILED"

print("\n" + "=" * 70)
print("SWEEP COMPLETE")
print("=" * 70)
for name, status in results.items():
    print("  {}: {}".format(name, status))
print("Finished at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
