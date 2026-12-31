"""Public request/answer boundary for T1 chemical response (no access to test labels)."""
import hashlib

from ..evaluation.validation import check, digest, fields, identifiers, integer, sha, text


VERSION = 't1.wei.chemical.review.1'  # wire format, not the scoring version
PRODUCT = 'scperturbench_chemical_v1'
METRIC_VERSION = 'pddgen_t1_chemical_v1'
METRIC_SHA256 = 'c138a682cc6ce18f07ca886c518e2c8d0b5db2be9260be99bb4f79b8a06aeeb0'
SPLIT_SOURCE = 'release_provided'
SPLIT_VERSION = 'wei_release_14638780_v1'
DATASETS = ('sciplex3_A549', 'sciplex3_K562', 'sciplex3_MCF7', 'sciplex3_comb')
PUBLIC = ('protocol query_id dataset data_sha256 split_id split_sha256 split_seed seed '
          'context_id condition_id members dose scale genes control_sha256')
BASE = 'query_id seed request_sha256 status'


def split_column(dataset, fold):
    check(dataset in DATASETS and type(fold) is int and fold in (1, 2, 3), 'unknown release/fold')
    combo = dataset == DATASETS[-1]
    return f'split_ood_multi_task{fold + 3 * combo}', ('test' if combo else 'ood')


def matrix(x, width=None):
    import numpy as np
    z = np.asarray(x)
    check(z.dtype.kind in 'iuf' and z.ndim == 2 and min(z.shape) > 0,
          'expected finite numeric observations by genes')
    check(width is None or z.shape[1] == width, 'gene axis width mismatch')
    z = np.asarray(z, dtype='<f8', order='C')
    check(np.isfinite(z).all(), 'nonfinite expression')
    return z


def matrix_id(x):
    z = matrix(x)
    h = hashlib.sha256(str(z.shape).encode('ascii') + b'\0')
    h.update(memoryview(z).cast('B'))
    return h.hexdigest()


def validate_request(q):
    fields(q, PUBLIC)
    check(q['protocol'] == VERSION, 'wrong protocol')
    for k in ('query_id', 'condition_id', 'context_id', 'scale', 'dose'):
        text(q[k], k)
    check(q['split_id'] == split_column(q['dataset'], q['split_seed'])[0], 'wrong release split')
    for k in ('data_sha256', 'split_sha256', 'control_sha256'):
        sha(q[k])
    integer(q['seed'])
    identifiers(q['genes'])
    identifiers(q['members'])
    check(len(q['members']) <= (2 if q['dataset'] == DATASETS[-1] else 1), 'wrong compound arity')
    return digest(q)


def request(*, control, **meta):
    q = dict(meta, protocol=VERSION, control_sha256=matrix_id(control))
    validate_request(q)
    matrix(control, len(q['genes']))
    return q


def answer(q, representation, values):
    import numpy as np
    return dict(query_id=q['query_id'], seed=q['seed'], request_sha256=validate_request(q),
                status='ok', representation=representation, values=np.asarray(values).tolist())
