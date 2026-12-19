"""Run the local evaluation package from a checkout without installing it."""
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from pddgen.evaluation.cli import main

    raise SystemExit(main())
