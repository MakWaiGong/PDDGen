"""Shared R4 contracts. No torch imports, model loading or held-out observations."""
from pathlib import Path

from ..data.artifacts import file_hash, source_hash
from ..evaluation.cli import load
from ..evaluation.validation import check, digest, fields, integer, number, sha


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/experiments/ranking_r4.json'
ARMS = ('control', 'rank')
TASKS = ('perturbation_prediction', 'phenotype_retrieval')


def settings():
    cfg = load(CONFIG)
    fields(cfg, 'track training_seed warmup_run_sha256 weight temperature min_cosine_gap')
    check(cfg['track'] == 'sciplex3-m5-relative-ranking-development-v1', 'unexpected experiment')
    check(integer(cfg['training_seed']) == 29, 'use the registered R3 training seed')
    sha(cfg['warmup_run_sha256'])
    check(number(cfg['weight']) >= 0 and number(cfg['temperature']) > 0 and
          0 <= number(cfg['min_cosine_gap']) < 2, 'invalid ranking settings')
    return cfg


def training_id():
    # A new receipt namespace. Do not reinterpret a historical training lock.
    return source_hash('contracts/ranking.py', 'training/relative_ranking.py',
                       'training/ranking_experiment.py', 'training/response_function.py',
                       'training/fit.py', 'models/response_function.py', 'models/molecule.py',
                       'models/conditional.py', 'evaluation/chemistry.py', 'evaluation/validation.py',
                       'data/artifacts.py', 'evaluation/cli.py')


def prediction_id():
    drivers = ('scripts/ranking_r4.py', 'experiments/ranking_studies/driver.py',
               'methods/pddgen/prediction.py', 'data_pipeline/sciplex.py',
               'evaluation/ranking.py', 'evaluation/sciplex.py')
    return digest([training_id(), {p: file_hash(ROOT / p) for p in drivers},
                   source_hash('training/predict.py', 'models/search.py', 'data/views.py', 'data/sciplex.py')])


def fitted(out: Path, expected: str):
    check(file_hash(out / 'locked.json') == sha(expected), 'unexpected R4 fit lock')
    lock, plan = load(out / 'locked.json'), load(out / 'plan.json')
    check(lock['plan'] == file_hash(out / 'plan.json') and plan['code'] == training_id() and
          plan['ranking'] == settings() and set(lock['results']) == set(ARMS), 'stale or incomplete fit')
    seed = plan['ranking']['training_seed']
    for arm in ARMS:
        e = lock['results'][arm]
        check(e['variant'] == arm and e['arm'] == 'M5' and e['seed'] == seed and
              e['weight'] == (plan['ranking']['weight'] if arm == 'rank' else 0.) and
              len(e['history']) == plan['config']['steps'] + 1 == len(e['updates']) + 1 and
              e['step'] == e['history'].index(min(e['history'])) and e['val_mse'] == min(e['history']) and
              file_hash(out / arm / f'M5_{seed}.pt') == e['model'] and
              file_hash(out / arm / f'M5_{seed}.npz') == e['prediction'], 'invalid arm: ' + arm)
    return plan, lock['results']
