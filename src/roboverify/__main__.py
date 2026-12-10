"""roboverify <suite> run --method {roboverify,single} ...

Suites: robodojo, robocasa, polaris.
"""
import importlib
import sys

SUITES = ("robodojo", "robocasa", "polaris")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in SUITES:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    cli = importlib.import_module(f"roboverify.suites.{argv[0]}.cli")
    return cli.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
