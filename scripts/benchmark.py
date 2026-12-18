"""Read-only plans by default. Only pinned NCBI LINCS bytes have a download path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'benchmarks' / 'manifests' / 'downloads.json'
LOCK = '2853c941b7e33c2ce6fadb61738dfc6d11a5fd3949998055042c1b435c964526'
PINNED = {'meta', 'l5_main', 'l5_external', 'l3_pairs'}


def rows():
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != LOCK:
        raise ValueError('manifest changed; review and renew the byte lock')
    items = json.loads(raw)['files']
    if not items or len({x['file'] for x in items}) != len(items):
        raise ValueError('empty manifest or filename collision')
    for x in items:
        if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', x[k]) for k in ('file', 'source', 'group')):
            raise ValueError('unsafe path')
        if x['bytes'] <= 0 or not x['url'].startswith('https://'):
            raise ValueError('bad size or URL')
        if x['group'] in PINNED:
            acc = x['source']
            expected = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/{x['file']}"
            if acc not in ('GSE92742', 'GSE70138') or x['url'] != expected or not re.fullmatch('sha512:[0-9a-f]{128}', x['checksum'] or ''):
                raise ValueError('unexpected LINCS URL or SHA512')
    return items


def fingerprint(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def local_state(path, item):
    if path.is_symlink():
        return 'symlink-not-followed'
    if not path.exists():
        return 'missing'
    if not path.is_file() or path.stat().st_size != item['bytes']:
        return 'size-or-type-mismatch'
    if not item['checksum']:
        return 'size-only-unverified'
    algorithm, expected = item['checksum'].split(':')
    if fingerprint(path, algorithm) != expected:
        return 'digest-mismatch'
    return 'sha512-ok' if algorithm == 'sha512' else 'md5-matches-not-authenticated'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_one(item, data_root, opener):
    if item['group'] not in PINNED or item['gate'] != 'terms_review':
        raise ValueError('manual review only')
    destination = data_root / 'raw' / item['source'] / item['file']
    partial = data_root / 'incoming' / (item['file'] + '.part')
    for target in (destination, partial):
        if target.resolve() != target.absolute() or target.is_symlink():
            raise ValueError(f'unexpected destination or symlink: {target}')
    state = local_state(destination, item)
    if state == 'sha512-ok':
        return 'already-verified'
    if state != 'missing' or partial.exists():
        raise FileExistsError('existing mismatched or partial file; inspect before retry')
    for parent in (destination.parent, partial.parent):
        parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(partial.parent).free < item['bytes']:
        raise OSError('not enough space for this compressed file')
    if partial.parent.stat().st_dev != destination.parent.stat().st_dev:
        raise OSError('staging and raw must share a filesystem')
    request = Request(item['url'], headers={'Accept-Encoding': 'identity'})
    with partial.open('xb') as f, opener.open(request, timeout=90) as response:
        if response.status != 200 or response.geturl() != item['url'] or int(response.headers.get('Content-Length', '-1')) != item['bytes']:
            raise ValueError('response mismatch; staged data preserved')
        remaining = item['bytes']
        while remaining:
            block = response.read(min(2**20, remaining))
            if not block:
                raise EOFError('short response; staged data preserved')
            f.write(block)
            remaining -= len(block)
        if response.read(1):
            raise ValueError('oversized response')
        f.flush()
        os.fsync(f.fileno())
    if local_state(partial, item) != 'sha512-ok':
        raise ValueError('SHA512 mismatch; staged data preserved')
    os.link(partial, destination)  # Exclusive publication: never overwrite an existing file.
    if not os.path.samefile(partial, destination):
        raise RuntimeError('staging and final files do not match')
    partial.unlink()
    return 'sha512-ok'


def main():
    data = rows()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=sorted({i['group'] for i in data}))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inspect-existing', type=Path, help='read only: root with flat or source/file layout')
    mode.add_argument('--fetch', action='store_true', help='requires a single approved LINCS group')
    parser.add_argument('--reviewed-terms-and-storage', action='store_true')
    args = parser.parse_args()
    if args.fetch and (args.group not in PINNED or not args.reviewed_terms_and_storage):
        parser.error('fetch requires one LINCS group plus --reviewed-terms-and-storage')
    chosen = [i for i in data if args.group is None or i['group'] == args.group]
    if args.inspect_existing is not None:
        existing = args.inspect_existing.resolve(strict=True)
        if not existing.is_dir():
            parser.error('not a directory')
        failed = False
        for i in chosen:
            found = [p for p in (existing/i['source']/i['file'], existing/i['file']) if p.exists() or p.is_symlink()]
            if len(found) != 1:
                state = 'ambiguous' if found else 'missing'
            else:
                state = 'symlink-not-followed' if found[0].resolve() != found[0] else local_state(found[0], i)
            print(state, i['file'])
            failed |= state != 'sha512-ok'
        return int(failed)
    if args.fetch:
        opener = build_opener(NoRedirect())
        for i in chosen:
            print(fetch_one(i, ROOT/'data', opener), i['file'], flush=True)
    else:
        print('PLAN ONLY | no network, no downloads | compressed sizes, not storage quotas')
        for group in sorted({i['group'] for i in chosen}):
            subset = [i for i in chosen if i['group']==group]
            print(f"{group:17} {len(subset):2} files  {sum(i['bytes'] for i in subset):>14,} B  {subset[0]['gate']}")
        if args.group:
            for i in chosen:
                print(i['file'], i['bytes'], i['checksum'] or 'no published digest pinned')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
