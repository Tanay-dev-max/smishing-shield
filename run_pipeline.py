"""One command for the whole project:  python run_pipeline.py [--quick]

data -> train + compare -> challenge set -> LIME vs SHAP -> research experiments -> screenshot/QR test -> tests.
Stops at the first failure and writes results/PIPELINE_LOG.md with the time each step took.
--quick skips the slow steps (research experiments and the screenshot test).
"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    ("Generate synthetic multilingual data", ["build_multilingual_data.py"], False),
    ("Write the hand-written challenge set", ["build_challenge_set.py"], False),
    ("Train and compare four models", ["train_models.py"], False),
    ("Score the deployed system on the challenge set", ["evaluate_challenge.py", "--tag", "deployed"], False),
    ("Score the held-out model on the challenge set", ["evaluate_challenge.py", "--model", "models/best_model.joblib", "--tag", "heldout_model"], False),
    ("Compare LIME and SHAP", ["explain_compare.py"], False),
    ("Run research experiments", ["research_experiments.py"], True),
    ("Test screenshot and QR reading", ["multimodal_eval.py"], True),
    ("Run automated tests", ["-m", "pytest", "-q"], False),
]


def main():
    quick = "--quick" in sys.argv
    log = ["# Pipeline run", "", "| Step | Seconds | Result |", "|---|---:|---|"]
    ok = True
    for name, args, slow in STEPS:
        if quick and slow:
            log.append(f"| {name} | - | skipped (--quick) |")
            continue
        print(f"\n=== {name}")
        t0 = time.time()
        r = subprocess.run([sys.executable, *args])
        secs = time.time() - t0
        log.append(f"| {name} | {secs:.0f} | {'ok' if r.returncode == 0 else 'FAILED'} |")
        if r.returncode != 0:
            ok = False
            break
    Path("results/PIPELINE_LOG.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
