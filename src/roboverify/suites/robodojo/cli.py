"""Command line for RoboDojo-220.

    roboverify robodojo run --method roboverify --case stack_blocks-013 --output results/roboverify
    roboverify robodojo run --method single --index 0 --output results/single
    roboverify robodojo run --method roboverify --index 0 --output dry-runs --dry-run
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    from .evaluator import load_cases, run_episode
    from .policy import METHODS, Policy

    parser = argparse.ArgumentParser(
        prog="roboverify robodojo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="case id, e.g. stack_blocks-013")
    group.add_argument("--index", type=int, help="index into the case list (e.g. a Slurm array index)")
    run.add_argument("--output", type=Path, required=True, help="results directory")
    run.add_argument("--method", choices=sorted(METHODS), required=True)
    run.add_argument("--samples", type=int, help="candidates per round for roboverify (default 5)")
    run.add_argument("--dry-run", action="store_true", help="stop before the first model request and save it")
    run.add_argument(
        "--restore-intervention-state",
        action="store_true",
        help="after replaying the prefix, write the recorded intervention state into the simulator (for simulators "
        "that cannot replay the recording within tolerance; the replay comparison is kept in prefix-verification.json)",
    )
    args = parser.parse_args(argv)

    cases = load_cases()
    selected = [c for c in cases if c["id"] == args.case] if args.case else [cases[args.index]]
    assert len(selected) == 1, "Unknown case"
    policy = Policy(args.method, samples=args.samples, dry_run=args.dry_run)
    result = run_episode(
        selected[0], policy, args.output, restore_intervention_state=args.restore_intervention_state
    )
    print(json.dumps(result, default=str), flush=True)
    return 0 if result["status"] in ("success", "failure", "timeout", "dry_run_complete") else 1
