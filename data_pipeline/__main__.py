"""Custodian-only view regression: read the private split; never train or load a model."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pddgen.lab import Lab
from .views import rebuild


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check-views', 'views'])
    parser.add_argument('--out', type=Path, help='new private directory, required for views only')
    args = parser.parse_args()
    if (args.out is not None) != (args.action == 'views'):
        parser.error('use --out only with views; check-views never writes files')
    print(rebuild(Lab(ROOT), args.out))


if __name__ == '__main__':
    main()
