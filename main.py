"""
LLMs4OL 2026 - Master Runner
=============================
Run all tasks or individual tasks.
Models are loaded from LOCAL disk — no internet needed.

Local model paths (on the A100 machine):
  LLM      : /data1/Kuldeep/models/Qwen2.5-14B-Instruct
  Retriever: /data1/Kuldeep/models/all-MiniLM-L6-v2

Usage (always prepend CUDA_VISIBLE_DEVICES=3 to use GPU 3):
  CUDA_VISIBLE_DEVICES=3 python run_all.py --tasks a b
  CUDA_VISIBLE_DEVICES=3 python run_all.py --tasks a b --no-quant
  CUDA_VISIBLE_DEVICES=3 python run_all.py --dev-eval
"""

import sys
import os
import argparse
import time
import json
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

SOLUTION_DIR = Path(__file__).parent
OUTPUT_DIR   = SOLUTION_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def banner(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}\n")


def package_submission():
    """Create a zip file with all submission outputs."""
    zip_path = OUTPUT_DIR / "llms4ol_2026_submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in OUTPUT_DIR.rglob("*.json"):
            if "llms4ol" not in f.name:
                zf.write(f, f.relative_to(OUTPUT_DIR))
        for f in OUTPUT_DIR.rglob("*.txt"):
            zf.write(f, f.relative_to(OUTPUT_DIR))
    print(f"\n[Package] Submission zip: {zip_path}")
    return zip_path


def run_task_a(args):
    banner("TASK A — Flagship (Text → Primitive Ontology)")
    from task_a_flagship_v2 import run
    run(args)


def run_task_b(args):
    banner("TASK B — Reuse (Ontology Extension)")
    from task_b_reuse import run
    run(args)




def run_dev_eval(args):
    banner("DEV EVALUATION")
    from evaluate_dev import evaluate_task_a_dev, evaluate_task_b_dev

    pred_a = OUTPUT_DIR / "task_a_submission.json"
    pred_b = OUTPUT_DIR / "task_b_submission.json"

    if pred_a.exists():
        evaluate_task_a_dev(pred_a)
    else:
        print(f"[Skip] Task A predictions not found: {pred_a}")

    if pred_b.exists():
        evaluate_task_b_dev(pred_b)
    else:
        print(f"[Skip] Task B predictions not found: {pred_b}")


def main():
    parser = argparse.ArgumentParser(description="LLMs4OL 2026 Master Runner")
    parser.add_argument("--tasks", nargs="+", choices=["a", "b"],
                        default=["a", "b"],
                        help="Which tasks to run")
    parser.add_argument("--model", default="/data1/Kuldeep/models/Qwen2.5-14B-Instruct",
                        help="Local model path or HuggingFace model id")
    parser.add_argument("--no-quant", action="store_true", default=True,
                        help="Disable 4-bit quantization (default: True — fp16 on A100)")
    parser.add_argument("--dev-eval", action="store_true",
                        help="Run dev evaluation only")
    parser.add_argument("--package", action="store_true",
                        help="Package outputs into submission zip")
    args = parser.parse_args()

    start = time.time()

    if args.dev_eval:
        run_dev_eval(args)
        return

    for task in args.tasks:
        if task == "a":
            run_task_a(args)
        elif task == "b":
            run_task_b(args)

    elapsed = time.time() - start
    banner(f"ALL DONE in {elapsed/60:.1f} minutes")

    if args.package or len(args.tasks) == 2:
        package_submission()

    # Print summary
    print("\n[Summary] Generated files:")
    for f in sorted(OUTPUT_DIR.rglob("*")):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            print(f"  {f.relative_to(OUTPUT_DIR)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
