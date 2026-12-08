#!/usr/bin/env python3
"""Rebuild manuscript Figures 5, 6 and S7 from the evaluation inputs.

Orchestrate the LOOCV score preparation, paired endpoint statistics, depth
statistics, renderers and export validator. If --wait-for-pid is supplied,
wait for an existing preparation job and check its completion manifest
before running the remaining steps.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-jobs', type=int, default=40)
    parser.add_argument('--stats-jobs', type=int, default=8)
    parser.add_argument('--wait-for-pid', type=int)
    args = parser.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if args.wait_for_pid:
        print(f'Waiting for Figure 5 preparation PID {args.wait_for_pid}', flush=True)
        while True:
            try:
                os.kill(args.wait_for_pid, 0)
                stat = Path(f'/proc/{args.wait_for_pid}/stat')
                if stat.exists() and stat.read_text().split()[2] == 'Z':
                    break
            except ProcessLookupError:
                break
            time.sleep(10)
        manifest = ROOT / 'data/ml/eval/figure5_current_endpoints/manifest.json'
        if not manifest.exists():
            raise RuntimeError('Preparation exited without a completed prediction manifest')
        print('Preparation completed: ' + json.loads(manifest.read_text())['design_hash'], flush=True)
    else:
        subprocess.run([sys.executable, 'code/ml/prepare_figure5_endpoints.py', '--jobs', str(args.fit_jobs)],
                       cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, 'code/ml/prepare_support_knn_loocv.py'], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, 'code/ml/figure5_endpoint_stats.py', '--jobs', str(args.stats_jobs)],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, 'code/ml/late_layer_bootstrap.py', '--n-jobs', str(args.fit_jobs)],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, 'code/viz/plot_main_figure5.py'], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, 'code/viz/plot_main_figure6.py'], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, 'code/viz/validate_figure5.py'], cwd=ROOT, env=env, check=True)
    print('Figures 5, 6 and S7 rebuilt.', flush=True)


if __name__ == '__main__':
    main()
