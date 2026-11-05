"""Compatibility entry point for the shared notebook baseline workflow."""

from deportation.baseline_adapter import DeportationBaselineAdapter


def main() -> None:
    DeportationBaselineAdapter.main()


if __name__ == "__main__":
    main()
