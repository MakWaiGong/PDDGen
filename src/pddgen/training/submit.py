"""Write and lock all predeclared development predictions before private scoring."""
from rdkit import rdBase

from ..data.artifacts import save, source_hash
from ..evaluation.cli import load
from ..evaluation.validation import check, digest
from .fit import restore
from .predict import predict
from .ridge import FingerprintRidge


ARMS = {'perturbation_prediction': ('full', 'no_action', 'ridge'),
        'phenotype_retrieval': ('full', 'random', 'ridge'),
        'conditional_generation': ('full', 'prior'), 'population_search': ('full', 'prior')}


def submit_all(views, fit_dir, weights, out, device):
    manifest = load(views / 'manifest.json')
    full, meta = restore(weights / 'full', device)
    control, control_meta = restore(weights / 'no_action', device)
    check(not full.no_action and control.no_action and meta['model_sha256'] != control_meta['model_sha256'],
          'wrong control assignment')
    check(all(meta[k] == control_meta[k] for k in ('config', 'training_corpus_sha256', 'validation_sha256',
                                                    'panel_sha256', 'code_sha256')), 'unmatched training')
    check(manifest['config_sha256']==digest(meta['config']), 'wrong config')
    check(set(manifest['tasks'])==set(ARMS), 'incorrect task set')
    check(manifest['code_sha256']==source_hash('data/sciplex.py','data/views.py'), 'data code drift')
    ridge = FingerprintRidge(load(fit_dir / 'train.json'))
    out.mkdir(exist_ok=False, parents=True)
    hashes = {}
    save(out / 'plan.json', dict(arms=ARMS, manifest_sha256=digest(manifest), model=meta, control=control_meta,
                                 inference_sha256=source_hash('models/search.py', 'training/predict.py',
                                                              'training/ridge.py','training/submit.py')))
    for task, methods in ARMS.items():
        public = load(views / task / 'public.json')
        check(digest(public) == manifest['tasks'][task]['public_sha256'], 'unrecognized public input')
        hashes[task] = {}
        for arm in methods:
            with rdBase.BlockLogs():
                if arm == 'ridge':
                    result = ridge.submit(public, meta)
                elif arm == 'no_action':
                    result = predict(public, control, control_meta, arm, device)
                else:
                    result = predict(public, full, meta, arm, device)
            save(out / task / (arm + '.json'), result)
            hashes[task][arm] = digest(result)
            print(task, arm, len(result['rows']), hashes[task][arm], flush=True)
    save(out / 'locked.json', dict(manifest_sha256=digest(manifest), predictions=hashes))
