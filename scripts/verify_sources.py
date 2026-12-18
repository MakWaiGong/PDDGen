"""Offline byte verification only; never imports or executes upstream code."""
import hashlib
import json
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parents[1] / 'baselines'
EXPECTED = {'FAME','TransGEM','DEG2MOL','CURE_TBDD','GEMGen','GexMolGen',
            'SmilesGEN','Gx2Mol','GPS','AET5','ScafVAE'}


def verify(base):
    manifests = base / 'manifests'
    sources = base / 'upstream'
    if {p.stem for p in manifests.glob('*.json')} != EXPECTED or {p.name for p in sources.iterdir()} != EXPECTED:
        raise ValueError('snapshot set differs; inspect additions and omissions')
    n = size = 0
    for name in sorted(EXPECTED):
        manifest = json.loads((manifests / (name+'.json')).read_text(encoding='utf-8'))
        folder = sources / name
        paths = {f['path'] for f in manifest['files']}
        if (manifest['name'] != name or manifest['kind'] != 'source-only' or
                len(paths) != len(manifest['files']) or len(paths) != manifest['file_count'] or
                len(paths) + manifest['excluded_count'] != manifest['upstream_entries'] or
                not any(s.endswith('.py') for s in paths)):
            raise ValueError(f'invalid manifest: {name}')
        if folder.resolve() != folder.absolute():
            raise ValueError(f'unexpected source root: {name}')
        actual = set()
        for p in folder.rglob('*'):
            if p.is_symlink() or p.resolve() != p.absolute():
                raise ValueError(f'linked source path: {p}')
            if p.is_file():
                actual.add(p.relative_to(folder).as_posix())
        if actual != paths:
            raise ValueError(f'{name}: unexpected or missing {actual ^ paths}')
        lengths = 0
        for f in manifest['files']:
            rel = PurePosixPath(f['path'])
            if rel.suffix.lower() in ('.pt','.ckpt','.pth','.csv','.pkl','.tsv','.zip','.npz','.gz','.feather','.pyc','.dll','.so','.exe','.ipynb'):
                raise ValueError(f'excluded asset in sources: {rel}')
            b = (folder / rel).read_bytes()
            sha = hashlib.sha256(b).hexdigest()
            oid = hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
            if len(b) != f['size'] or sha != f['sha256'] or (name != 'GexMolGen' and f['git_blob'] != oid):
                raise ValueError(f'file mismatch: {name}/{rel}')
            lengths += len(b)
        if lengths != manifest['bytes']:
            raise ValueError(f'size mismatch: {name}')
        print(f"{name:12} {len(paths):3} files | {lengths:8} bytes | {manifest['revision']}")
        size += lengths
        n += len(paths)
    print(f'VERIFIED: {len(EXPECTED)} snapshots; {n} files, {size} bytes. No model execution.')
    return n, size


if __name__ == '__main__':
    verify(BASE)
