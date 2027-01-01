"""`poe check-full`: `poe check`, then a snapshot repeat against the accepted baseline.

Written for this project. It is a program rather than a Poe sequence because Poe passes `--help` to a sequence on
to its steps, so `poe check-full --help` ran the whole check instead of printing help (issue #34).
"""
import argparse
import subprocess
import sys

STEPS = (
    ("check", [sys.executable, "-m", "poethepoet", "check"]),
    ("snapshot repeat", [sys.executable, "-m", "deportation.commands", "snapshot", "repeat"]),
)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="poe check-full",
        description="Run `poe check`, then `snapshot repeat` against the accepted baseline (which it never changes). "
                    "Stops at the first step that fails.").parse_args(argv)
    for name, command in STEPS:
        print(f"check-full: {name}", flush=True)
        if (code := subprocess.run(command).returncode) != 0:
            print(f"check-full: stopped, {name} exited with {code}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
