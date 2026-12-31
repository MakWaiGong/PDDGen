"""Synthetic fixtures only; never a historical run or an experimental result."""

import numpy as np
import pddgen.contracts.chemical_response as ce
from pddgen.evaluation.chemical_response import energy
from pddgen.evaluation.validation import digest

SIZES = (5000, 20000, 50000, 150000)
LEVELS = (0, 0.1, 0.3, 0.5, 0.7, 0.9)


def fixtures():
    gen = np.random.default_rng(20261229)
    qs = []
    controls = {}
    private = {}
    answers = {'fixture_mean': [], 'fixture_cells': []}
    strength = {}
    for ds in ce.DATASETS:
        genes = [f'feature{i:03}' for i in range(128)]
        ctx = ds.removeprefix('sciplex3_')
        ctrl = gen.uniform(0.2, 1.3, (9, 128))
        controls[ce.matrix_id(ctrl)] = ctrl.tolist()
        base = ctrl.mean(0)
        for j in range(8):
            fold = 1 + j % 3
            direction = gen.normal(size=128)
            scale = (j + 1) / 20
            signal = direction * scale
            q = ce.request(
                control=ctrl,
                query_id=f'demo-{ctx}-{j}',
                dataset=ds,
                data_sha256=digest(['fake-data', ds]),
                split_id=ce.split_column(ds, fold)[0],
                split_sha256=digest(['fake-split', ds, fold]),
                split_seed=fold,
                seed=17,
                context_id=ctx,
                condition_id=f'synthetic_{j}',
                dose='simulated',
                members=['testA', 'testB'] if ds.endswith('comb') else ['testA'],
                scale='synthetic',
                genes=genes,
            )
            qs.append(q)
            key = digest(q)
            # Both fixtures see only a synthetic design signal, never the sampled target or its DEG list.
            answers['fixture_mean'].append(ce.answer(q, 'mean', base + signal * 0.25))
            answers['fixture_cells'].append(
                ce.answer(q, 'cells', gen.normal(base + 0.65 * signal, 0.24, size=ctrl.shape))
            )
            y = gen.normal(base + signal, 0.32, size=ctrl.shape)
            private[key] = dict(request_sha256=key, observed=y.tolist())
            if ds == ce.DATASETS[0]:
                strength[key] = energy(y, ctrl)
    return qs, controls, private, answers, strength


def traces():
    resources = []
    stress = []
    for i, name in enumerate(('fixture_mean', 'fixture_cells'), 1):
        for size in SIZES:
            fail = size == 150000 and i == 2
            resources.append(
                dict(
                    method=name,
                    status='oom' if fail else 'ok',
                    hardware='synthetic_only',
                    cells=size,
                    minutes=None if fail else i * size / 10000,
                    cpu_gb=None if fail else 2 + i * size / 20000,
                )
            )
        for factor in ('noise', 'sparsity'):
            for level in LEVELS:
                v = level * (1 if factor == 'noise' else 0.85)
                stress.append(
                    dict(
                        method=name,
                        status='ok',
                        factor=factor,
                        level=level,
                        mse=0.1 / i + 0.55 * v**2 / i,
                        delta_pcc=0.48 + 0.12 * i - 0.56 * v,
                    )
                )
    return resources, stress
