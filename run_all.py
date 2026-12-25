"""Rebuild every result and figure of the report from the supplied data and model.

python run_all.py           uses the trained models that come with the repository
python run_all.py --train   trains the MLP and the EBM again first
"""

import subprocess
import sys
import time
from pathlib import Path

TRAIN = ["train_mlp", "train_ebm"]
STEPS = ["evaluate_models", "fairness", "select_accounts", "attribution", "counterfactual",
         "counterfactual_quality", "concept", "extra_checks", "figures"]


def main():
    started = time.time()
    for step in (TRAIN if "--train" in sys.argv[1:] else []) + STEPS:
        print(f"\n=== {step}", flush=True)
        subprocess.run([sys.executable, "-m", f"src.{step}"], cwd=Path(__file__).parent, check=True)
    print(f"\nDone in {(time.time() - started) / 60:.1f} minutes. See the results folder.")


if __name__ == "__main__":
    main()
