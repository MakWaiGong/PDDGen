"""Stage the four Git-pinned GPS4Drugs models as opaque bytes plus their public GO inputs.
No pickle loading. No authentication or outbound project data. Offline by default.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
REV='c11668aaa08a68ec3e2e9d93d79ca4dd1956ba98'
TREE='edb8e016926fbc4cb85d7302abee2e1e7d1fe0a4'
BASE=f'https://raw.githubusercontent.com/Bin-Chen-Lab/GPS/{REV}/GPS4Drugs/'
RAW=ROOT/'data/raw/gps_c11668a_quarantine'
LINES=('HEPG2_t0','MCF7_t1','PC3_t1','VCAP_t1')
# Git blob IDs at REV:GPS4Drugs. Filenames are never derived from server headers.
BLOBS={
    'HEPG2_t0':('d35221577dcda0c193e1df697ece8cc09dc01b44',3330304,'6cb119280c3e327531885c0b36a959d866aefc29',4437886),
    'MCF7_t1':('1e95fafd842c1f8622d0975529487826886d48d3',4440324,'4f02889cb562c88b2b711c282a8afb110ba3e37e',4571096),
    'PC3_t1':('35d22dab9856d0074fc08175fd7a0f274ee0413c',3330304,'db64538f8c6f14c41b7c0bf8d3368a2a662109d5',4604401),
    'VCAP_t1':('edef4e6eab2d17d8f4c62b16b143fd2be2a22713',4440372,'885f5486fc1426b62d148c99b7edf7858e09c947',4462319),
}


def assets():
    for line,(m,s,g,t) in BLOBS.items():
        yield f'{line}.quarantine',f'code/results/{line}/multi/model.pkl',m,s
        yield f'{line}.csv',f'data/input_gene_features/go_fingerprints_2k_{line}.csv',g,t
    yield 'panel.csv','data/input_gene_features/selected_genes_2198.csv','7a59b9395d55c36779abf2db6b21a19569492bd6',14453


def verify(b,sha,size):
    if len(b)!=size or hashlib.sha1(f'blob {size}\0'.encode()+b).hexdigest()!=sha:
        raise ValueError('Git blob does not match the audited snapshot')
    return hashlib.sha256(b).hexdigest()


def inventory(fetch=False):
    files={}
    for name,relative,oid,n in assets():
        path=RAW/name
        if path.resolve()!=path or path.is_symlink():
            raise ValueError('linked path')
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(name)
            with urllib.request.urlopen(BASE+relative,timeout=60) as response:
                if response.status!=200 or response.url!=BASE+relative:
                    raise ValueError('unexpected file origin')
                b=response.read(n+1)
            verify(b,oid,n)
            RAW.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as fp:
                fp.write(b)
        h=verify(path.read_bytes(),oid,n)
        files[name]=dict(url=BASE+relative,git_blob=oid,sha256=h,bytes=n)
    return dict(revision=REV,tree=TREE,files=files,scope='Fixed upstream resources; local evaluation only; no deserialization')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fetch',action='store_true')
    args=p.parse_args();inv=inventory(args.fetch)
    if args.fetch and not (RAW/'receipt.json').exists():
        with (RAW/'receipt.json').open('x',encoding='utf-8') as fp:json.dump(inv,fp,indent=2)
    print([(k,v['bytes']) for k,v in inv['files'].items()])
