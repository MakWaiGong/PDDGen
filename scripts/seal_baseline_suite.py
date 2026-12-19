"""Check the frozen v1, input receipts and supplementary baselines before publishing.

No network, no model deserialization. A local content check, not a signature.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/baseline_suite_v1_delivery.json'
PINS = {
    'reports/run_index.json': 'ab00e9212dbb2c69e82f9389cc84d565394a40e471e8e7cfd8f078607d37387c',
    'reports/baseline_suite_v1_audit.json': '03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157',
    'reports/baseline_suite_v1_contrasts.json': 'd4b7e61d8fbd956745018f96092c7865a9002882abefa25b62703fa872d4f001',
    'runs/linear_generation_v1/summary.json': '9b6cf06e230921d760a6086717669bc3cccdc669df7ec15e3fdd56672322ee26',
    'runs/geometry_control_v1/summary.json': '0d0d233bf657cad8015a88404d44f0901eb38fb673df097718260aefba77d797',
    '.pdd_cache/dpb_check/official_evaluator_55edbf.txt': '5b5d194569366d660d70d2cb367f5f9f0583fd8b88065458c2be99726648cd51',
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    require(path.is_file() and not path.is_symlink() and path.resolve() == path and
            path.is_relative_to(ROOT), f'missing or wrong path: {path}')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(rel):
    return json.loads((ROOT / rel).read_bytes())


def check_map(items):
    for rel, expected in items.items():
        require(sha(ROOT / rel) == expected, f'content drift: {rel}')


def collect():
    check_map(PINS)
    frozen = read('reports/run_index.json')['sha256']
    core = read('reports/baseline_suite_v1_audit.json')['sha256']
    require((len(frozen), len(core)) == (200, 415), 'incomplete index')
    check_map(frozen)
    check_map(core)
    dpb = 'data/raw/zenodo22095049/'
    processed = 'data/processed/drug_blind_v1/'
    data = read(processed + 'receipt.json')
    source = {processed + n: d for n, d in data['data_sha256'].items()}
    source['data/raw/zenodo17182939/l1000_sdst_78453.h5ad'] = data['config']['matrix_sha256']
    for filename, n in (('members', 40), ('train_means', 10)):
        record = read(dpb + 'reference_v1/' + filename + '.json')
        require(len(record['items']) == n, 'incomplete released input set')
        for key in record['items']:
            source[dpb + 'reference_v1/' + key + '.npy'] = key
        source['.pdd_cache/dpb_check/assets.csv'] = record['index']
        source['.pdd_cache/dpb_check/tail.bin'] = record['tail']
    for model in ('XPert', 'MLP'):
        for f in range(5):
            r = read(f'runs/baseline_dpb_v1/{model}/fold{f}.json')['inputs']
            for key, suffix in (('prediction_sha256', '.npy'), ('test_identities', '.csv')):
                source[dpb + 'published/' + r[key] + suffix] = r[key]
    gps = 'data/raw/gps_c11668a_quarantine/'
    for n, r in read(gps + 'receipt.json')['files'].items():
        source[gps + n] = r['sha256']
    check_map(source)
    extra = {ROOT / n for n in (
        'scripts/linear_generation_control.py', 'scripts/local_geometry_control.py',
        'tests/test_linear_generation_control.py', 'tests/test_local_geometry_control.py',
        'scripts/baseline_contrasts.py', 'scripts/report_baseline_suite.py', 'scripts/report_all_baselines.py',
        'scripts/seal_baseline_suite.py', 'docs/baseline_suite_v1.md', 'reports/PDDGen_Methods_by_Metrics.xlsx',
        'reports/PDDGen_Baseline_Reference.xlsx', 'reports/PDDGen_Baseline_Reference.md',
    )}
    for run in ('linear_generation_v1', 'geometry_control_v1', 'baseline_suite_check_v1'):
        extra.update(p for p in (ROOT / 'runs' / run).rglob('*') if p.is_file())
    log = (ROOT / 'runs/baseline_suite_check_v1/regression.log').read_text(encoding='utf-16')
    require(re.search(r'Ran 161 tests in [\d.]+s\s+OK\s*\Z', log), 'incomplete regression or skipped tests')
    with zipfile.ZipFile(ROOT / 'reports/PDDGen_Baseline_Reference.xlsx') as z:
        require(z.testzip() is None, 'workbook CRC error')
        sheets = ElementTree.fromstring(z.read('xl/workbook.xml')).findall('.//{*}sheet')
        names = [s.attrib['name'] for s in sheets]
        require(len(names) == len(set(names)) == 37 and sum(n.startswith('原档·') for n in names) == 24,
                'bad sheet inventory')
    for doc in ('reports/PDDGen_Baseline_Reference.md', 'docs/baseline_suite_v1.md'):
        path = ROOT / doc
        for link in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf8')):
            if link.startswith('https://'):
                continue
            dest = (path.parent / link).resolve()
            require(dest.is_relative_to(ROOT) and (dest == OUT or dest.is_file()), 'broken link: ' + link)
    return dict(scope='Local frozen benchmark and baseline suite; not external sign-off or functional validation',
                pins=PINS, frozen_files=len(frozen), core_files=len(core), additional_inputs=source,
                regression=dict(discovered=161, passed=161, skipped=0, command='python -B -m unittest discover -s tests'),
                workbook=names, supplementary={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(extra)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    require(OUT.is_file() if args.check else not OUT.exists(), 'select --check for a sealed delivery')
    result = collect()
    if args.seal:
        with OUT.open('x', encoding='utf8', newline='\n') as fp:
            json.dump(result, fp, ensure_ascii=False, sort_keys=True, indent=2)
            fp.write('\n')
    require(result == read(OUT), 'delivery manifest mismatch')
    print('Verified: 200 frozen, 415 core,', len(result['additional_inputs']), 'additional inputs,',
          len(result['supplementary']), 'supplementary files, 37 sheets, 161 passed; SHA256', sha(OUT))
