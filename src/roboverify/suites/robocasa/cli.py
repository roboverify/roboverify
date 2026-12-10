"""Command line for RoboCasa-180.

    roboverify robocasa run --method roboverify --case CloseFridge-101000 --output results/roboverify
    roboverify robocasa run --method single --index 0 --output results/single
    roboverify robocasa run --method roboverify --index 0 --output dry-runs --dry-run
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def main(argv=None):
    from .evaluator import load_benchmark, run_episode
    from .policy import METHODS, Policy

    parser = argparse.ArgumentParser(
        prog="roboverify robocasa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="case id, e.g. CloseFridge-101000")
    group.add_argument("--index", type=int, help="index into the benchmark's cases.json (e.g. a Slurm array index)")
    run.add_argument("--output", type=Path, required=True, help="results directory")
    run.add_argument("--method", choices=sorted(METHODS), required=True)
    run.add_argument("--samples", type=int, help="candidates per round for roboverify (default 5)")
    run.add_argument("--dry-run", action="store_true", help="stop before the first model request and save it")
    args = parser.parse_args(argv)

    Recovery, cases, cases_sha = load_benchmark()
    selected = [c for c in cases if c["id"] == args.case] if args.case else [cases[args.index]]
    assert len(selected) == 1, "Unknown case"
    policy = Policy(args.method, samples=args.samples, dry_run=args.dry_run)
    result = run_episode(selected[0], policy, args.output, cases_sha, Recovery)
    print(json.dumps(result, default=str), flush=True)
    return 0 if result["status"] in ("success", "timeout", "dry_run_complete") else 1
