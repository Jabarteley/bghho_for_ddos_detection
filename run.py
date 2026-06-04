"""Project entry point."""

from __future__ import annotations

import sys


def _run() -> None:
    try:
        from src.main import main
    except ModuleNotFoundError as exc:
        missing_package = exc.name
        print(
            f"Missing dependency: {missing_package}. Install project dependencies with "
            "'pip install -r requirements.txt' and run again."
        )
        sys.exit(1)

    main()


if __name__ == "__main__":
    _run()
