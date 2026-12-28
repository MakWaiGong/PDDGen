"""Compatibility entry for the R4 development experiment. See experiments/ranking_studies."""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT)]

from experiments.ranking_studies.driver import main, predict
from pddgen.contracts.ranking import ARMS, TASKS, prediction_id as code_id
from evaluation.ranking import score


if __name__ == '__main__':
    main()
