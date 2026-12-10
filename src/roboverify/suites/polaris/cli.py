"""Command line for PolaRiS-120.

    roboverify polaris run --method roboverify --case DROID-PanClean-layout-000 --output results/roboverify
    roboverify polaris run --method single --index 0 --output results/single
    roboverify polaris run --method roboverify --index 0 --output dry-runs --dry-run

Run inside the PolaRiS-120 package environment (Isaac Sim); one episode per process.
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    from .policy import METHODS, Policy

    parser = argparse.ArgumentParser(
        prog="roboverify polaris", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", help="case id, e.g. DROID-PanClean-layout-000")
    group.add_argument("--index", type=int, help="index into the benchmark's cases.json (e.g. a Slurm array index)")
    run.add_argument("--output", type=Path, required=True, help="results directory")
    run.add_argument("--method", choices=sorted(METHODS), required=True)
    run.add_argument("--samples", type=int, help="candidates per round for roboverify (default 5)")
    run.add_argument("--dry-run", action="store_true", help="stop before the first model request and save it")
    args = parser.parse_args(argv)

    from . import simulator
    from .evaluator import load_benchmark, run_episode

    cases, cases_sha = load_benchmark()
    selected = [c for c in cases if c["id"] == args.case] if args.case else [cases[args.index]]
    assert len(selected) == 1, "Unknown case"
    policy = Policy(args.method, samples=args.samples, dry_run=args.dry_run)
    app = simulator.launch()
    failed = True
    try:
        env = simulator.make_env(selected[0]["task"])
        result = run_episode(selected[0], policy, args.output, cases_sha, env)
        print(json.dumps(result, default=str), flush=True)
        failed = result["status"] not in ("success", "timeout", "dry_run_complete")
    finally:
        # The Kit app shuts down fast and ends the process with this exit code.
        simulator.close(app, failed)
    return 1 if failed else 0
