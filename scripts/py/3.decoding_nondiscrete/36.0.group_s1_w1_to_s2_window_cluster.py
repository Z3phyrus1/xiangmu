"""Forward the historical 36.0 command to discrete w1 matrix analysis."""
from pathlib import Path
import runpy
import sys


DISCRETE_FOLDER = Path(__file__).resolve().parent.parent / "3.decoding_discrete"
TARGET = DISCRETE_FOLDER / Path(__file__).name


def main(argv=None):
    sys.path.insert(0, str(DISCRETE_FOLDER))
    return runpy.run_path(str(TARGET))["main"](argv)


if __name__ == "__main__":
    main()
