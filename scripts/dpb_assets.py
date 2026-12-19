"""Fetch only fixed, non-executable DPB prediction members (Zenodo 22095049 v2).

Default: inspect the plan offline. --fetch requests byte ranges, never model files.
Only the verified member content is published. A failed range is not retried.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.pdd_cache/dpb_check'
STORE = ROOT / 'data/raw/zenodo22095049/reference_v1'
ARCHIVE = 'https://zenodo.org/api/records/22095049/files/benchmark_predictions.zip/content'
TOTAL = 9349347839
TAIL = '2df63a2592c0ebd5ad66eda9abcb83f29ef7e80e51148ba8ed3cc0d16de67008'
INDEX = 'ced2693b6927be7464f730c47114162d62e476f80d29e31bd276d7ea25ab2181'
INDEX_URL = ('https://raw.githubusercontent.com/baijinming97/drug-perturbation-benchmark/'
             '55edbfefbbd94a8e09387c3b1dc28a6b4f343f0e/data/analysis/benchmark_predictions/asset_index.csv')
PRIMARY = ('TranSiGen', 'DeepCE', 'MultiDCP', 'CIGER')
NORMALIZED = ('PRnet', 'PertDiT')
MODELS = PRIMARY + NORMALIZED


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def get(start, end):
    require(0 <= start < end <= TOTAL and end-start < 70_000_000, 'invalid range')
    req = urllib.request.Request(ARCHIVE, headers={'Range':f'bytes={start}-{end-1}', 'Accept-Encoding':'identity'})
    with urllib.request.urlopen(req, timeout=120) as response:
        require(response.status == 206 and response.url == ARCHIVE and
                response.headers['Content-Range'] == f'bytes {start}-{end-1}/{TOTAL}', 'range mismatch')
        payload = response.read(end-start+1)
        require(len(payload)==end-start, 'short or oversized range')
        return payload


def metadata(fetch):
    result = []
    for name, digest in [('assets.csv', INDEX), ('tail.bin', TAIL)]:
        path = CACHE/name
        require(path.resolve()==path and not path.is_symlink(), 'cache link')
        if not path.exists() and fetch:
            if name=='tail.bin':
                buf = get(TOTAL-262144,TOTAL)
            else:
                with urllib.request.urlopen(INDEX_URL, timeout=60) as f:
                    require(f.status==200 and f.url==INDEX_URL,'index source')
                    buf = f.read(596227)
            require(hashlib.sha256(buf).hexdigest()==digest,'unexpected metadata')
            CACHE.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as fp:
                fp.write(buf)
        buf=path.read_bytes()
        require(hashlib.sha256(buf).hexdigest()==digest,'metadata digest mismatch: '+name)
        result.append(buf)
    return result


def select(index):
    grouped={}
    for row in csv.DictReader(io.StringIO(index.decode('utf8'))):
        run,role=row['run_id'],row['role']
        if role not in ('test_identities','control','ground_truth','predictions'):
            continue
        for model in MODELS:
            if run.startswith(model+'_Full_split131419_seed'):
                fold=int(run.rsplit('_fold',1)[1]); key=(model,fold)
                item=grouped.setdefault(key,{'run':run})
                require(0<=fold<5 and role not in item and item['run']==run,'ambiguous release')
                suffix='.csv' if role=='test_identities' else '.npy'
                require(row['path']=='benchmark_predictions/assets/'+row['sha256']+suffix,'unexpected path')
                item[role]=row
    require(len(grouped)==30 and all(len(g)==5 for g in grouped.values()), 'incomplete release')
    return grouped


def plan(index,tail,means=False):
    runs=select(index)
    with zipfile.ZipFile(io.BytesIO(tail)) as arc:
        entries=arc.infolist()
    bounds={e.filename:(e, TOTAL-len(tail)+e.header_offset, TOTAL-len(tail)+n.header_offset)
            for e,n in zip(entries,entries[1:])}
    result={}
    if means:
        records={r['run_id']:r for r in csv.DictReader(io.StringIO(index.decode('utf8')))
                 if r['role']=='train_perturbed_mean'}
    for model in MODELS:
        for f in range(5):
            group=runs[model,f]
            if means:
                roles=('train_perturbed_mean',)
                group[roles[0]]=records[group['run']]
            else:
                roles=('ground_truth','control','predictions') if model in NORMALIZED else ('predictions',)
            for role in roles:
                r=group[role]; name=r['path']; entry,start,end=bounds[name]
                require(entry.compress_type==8 and not entry.flag_bits and entry.file_size==int(r['bytes'])
                        and entry.file_size<65_000_000 and end-start-entry.compress_size==50+len(name),
                        'unexpected ZIP64 metadata')
                result.setdefault(r['sha256'],dict(model=model,fold=f,role=role,name=name,offset=start,end=end,
                                                   bytes=entry.file_size,compressed=entry.compress_size,crc=entry.CRC))
    count,limit=(10,40000) if means else (40,2_070_000_000)
    require(len(result)==count and sum(v['end']-v['offset'] for v in result.values()) < limit, 'budget')
    return result


def unpack(raw, meta, sha):
    require(raw[:4]==b'PK\x03\x04' and len(raw)==meta['end']-meta['offset'],'truncated ZIP member')
    name_size, extra=struct.unpack_from('<HH',raw,26)
    start=30+name_size+extra
    require(raw[30:30+name_size]==meta['name'].encode('ascii') and start+meta['compressed']==len(raw),
            'ZIP member identity mismatch')
    dec=zlib.decompressobj(-15)
    data=dec.decompress(memoryview(raw)[start:],meta['bytes']+1)
    require(dec.eof and not dec.unused_data and not dec.unconsumed_tail and len(data)==meta['bytes']
            and zlib.crc32(data)==meta['crc'] and hashlib.sha256(data).hexdigest()==sha,'corrupt ZIP member')
    return data


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fetch',action='store_true');ap.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    ap.add_argument('--means',action='store_true',help='fetch the ten small train-only mean vectors separately')
    args=ap.parse_args()
    if args.means and set(args.models)!=set(MODELS):
        ap.error('means are shared, do not restrict --models')
    index,tail=metadata(args.fetch); items=plan(index,tail,args.means)
    pending=[]
    for sha,m in items.items():
        if m['model'] not in args.models and not (m['role']!='predictions' and set(args.models)&set(NORMALIZED)):
            continue
        path=STORE/(sha+'.npy')
        require(path.resolve()==path and not path.is_symlink(),'unsafe destination')
        if path.exists():
            require(path.stat().st_size==m['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==sha,
                    'existing file mismatch: '+sha)
        else:
            pending.append((sha,m,path))
    size=sum(m['end']-m['offset'] for _,m,_ in pending)
    print('Missing',len(pending),'range bytes',size,flush=True)
    if not args.fetch:
        return
    require(shutil.disk_usage(ROOT).free>sum(m['bytes'] for _,m,_ in pending)+2**30,'low space')
    STORE.mkdir(parents=True,exist_ok=True)
    for i,(sha,m,path) in enumerate(pending,1):
        print(i,m['model'],m['fold'],m['role'],sha[:10],flush=True)
        payload=unpack(get(m['offset'],m['end']),m,sha)
        with path.open('xb') as fp:
            fp.write(payload)
        del payload
    receipt=STORE/('train_means.json' if args.means else 'members.json')
    if set(args.models)==set(MODELS) and not receipt.exists():
        with receipt.open('x',encoding='utf8') as fp:
            json.dump(dict(source=ARCHIVE,release='22095049 v2.0.0',license='mit-license',index=INDEX,
                           index_url=INDEX_URL,tail=TAIL,items=items),fp,indent=2)
    print('Verified requested assets:',','.join(args.models),flush=True)


if __name__=='__main__':
    main()
