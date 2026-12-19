"""Train-only fingerprint ridge probe. This is a local adaptation, not a paper rerun."""
from functools import lru_cache
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from ..data.artifacts import source_hash
from ..evaluation.validation import check, digest
from .predict import visible_inputs


@lru_cache(maxsize=4096)
def fingerprint(smiles):
    encoder = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=False)
    return encoder.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles))


class FingerprintRidge:
    """One-hot cell, train-z-scored log10 dose and 1024 achiral Morgan bits, alpha 10.

    To avoid extra inference metadata infer the nearest cell centroid from the same
    public baseline as PDDGen. Use the line label only during fitting.
    """
    def __init__(self, train):
        self.training_hash = digest(train)
        lines = sorted({r['cell_id'] for r in train})
        self.lines = np.eye(len(lines))
        self.centers = np.stack([np.mean([r['baseline'] for r in train if r['cell_id']==line], 0)
                                 for line in lines])
        doses = np.log10([r['dose_nm'] for r in train])
        self.mean, self.scale = doses.mean(), max(doses.std(), 1e-8)
        x = np.stack([self.features(lines.index(r['cell_id']), r['dose_nm'], r['parent_id']) for r in train])
        y = np.array([r['observed'] for r in train]) - np.array([r['baseline'] for r in train])
        self.a, self.b = x.mean(0), y.mean(0)
        x -= self.a
        self.weight = np.linalg.solve(x.T @ x + 10*np.eye(x.shape[1]), x.T @ (y-self.b))
        self.code = source_hash('training/ridge.py')

    def features(self, cell, dose, mol):
        return np.concatenate((self.lines[cell], [(np.log10(dose)-self.mean)/self.scale], fingerprint(mol)))

    def submit(self, public, meta):
        index, visible = visible_inputs(public, meta)
        check(self.training_hash == public['fit_sha256'], 'different training fold')
        p = public['protocol']
        task = p['task']
        check(task in ('perturbation_prediction','phenotype_retrieval'), 'unsupported ridge task')
        run = dict(task=task, run_id=f'{task}-ridge', method='Morgan1024 + inferred line + dose / ridge10',
                   visible_fields=visible, pretraining='none external', code_sha256=self.code,
                   model_sha256=digest([self.code, self.training_hash, np.__version__]),
                   environment=f'numpy={np.__version__}', rows=[], **public['bindings'])
        for qid, q in index.items():
            x = np.asarray(q['baseline'])
            line = np.square(self.centers - x).sum(1).argmin()
            names = q['library'] if task=='phenotype_retrieval' else [q['smiles']]
            feat = np.stack([self.features(line, q['dose_nm'], m) for m in names])
            delta = (feat-self.a) @ self.weight + self.b
            for seed in p['seeds']:
                row = dict(seed=seed, query_id=qid, status='ok')
                if task == 'phenotype_retrieval':
                    d = np.sqrt(np.square(delta - q['target']).mean(1))
                    row['scores'] = dict(zip(names, (-d if p['score_direction']=='higher' else d).tolist()))
                else:
                    row['response'] = (delta[0]+x).tolist()
                run['rows'].append(row)
        return run
