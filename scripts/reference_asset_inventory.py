"""Bounded, public metadata-only inspection for nine external baselines.

No imports of upstream code, no redirects/retries/auth, no weight or dataset GETs.
Run with -IB. Each phase creates a fresh numbered JSON and refuses to run twice.
"""
import argparse
import base64
import hashlib
import http.client
import json
import re
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'baselines'
OUT = ROOT / 'runs' / 'baseline_assets_v1'
HF = 'laituan245/molt5-small-caption2smiles'
GPS_TREE = 'edb8e016926fbc4cb85d7302abee2e1e7d1fe0a4'
GPS_REV = 'c11668aaa08a68ec3e2e9d93d79ca4dd1956ba98'
GPS_CELLS = ['HEPG2_t0', 'MCF7_t1', 'PC3_t1', 'VCAP_t1']
REPOS = {'GPS': 'Bin-Chen-Lab/GPS', 'AET5': 'YuanZhikang-git/AET5',
         'FAME': 'AIMedLab/FAME', 'TransGEM': 'hzauzqy/TransGEM',
         'CURE_TBDD': 'EdwardCurry/CURE_TBDD', 'Gx2Mol': 'naruto7283/Gx2Mol',
         'DEG2MOL': 'KU-MedAI/DEG2MOL', 'GEMGen': 'DLS5-Omics/GEMGen',
         'GexMolGen': 'Bunnybeibei/GexMolGen'}
MAX_REQUESTS, MAX_TOTAL, MAX_BODY = 50, 7_600_000, 480_000
PHASES = ('core','headers','catalog','prerequisites','canonical','readme','extra','availability')
TARGET = re.compile(r'\.(pt|pth|ckpt|safetensors|onnx|bin|model|h5|chk|hdf5|pkl|zip|tar|gz|npz|joblib)$|(^|/)(readme\.md|licen[cs]e[^/]*|copying|notice|gx2mol_env\.yml|requirements\.txt)$|input_gene_features/|(^|/)source_genes\.csv$',re.I)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe_line(text):
    return re.sub(r'\?[^\s)]+', '?[redacted]', text)


def load(path):
    return json.loads(path.read_bytes())


def snapshot(name):
    manifest = BASE / 'manifests' / (name + '.json')
    m = load(manifest)
    assert m['name']==name and m['kind']=='source-only'
    files = []
    for f in m['files']:
        path = (BASE / 'upstream' / name / f['path']).resolve()
        if not path.is_relative_to((BASE / 'upstream' / name).resolve()):
            raise ValueError('unexpected snapshot path')
        b = path.read_bytes()
        if sha(b)!=f['sha256'] or len(b)!=f['size']:
            raise ValueError('local file differs from manifest: ' + f['path'])
        if TARGET.search(f['path']) or re.search(r'(?i)(^|/)license',f['path']):
            files.append(f)
    return {**{k:m.get(k) for k in ('source','revision','tree','kind','file_count','bytes','excluded_extensions')},
            'verified_source_files':len(m['files']),'manifest':manifest.relative_to(ROOT).as_posix(),
            'manifest_sha256':sha(manifest.read_bytes()),'selected_docs':files}


def plan(phase, previous):
    if phase=='core':
        yield ('GPS','tree','https://api.github.com/repos/Bin-Chen-Lab/GPS/git/trees/'+GPS_TREE+'?recursive=1')
        yield ('AET5','hf','https://huggingface.co/api/models/'+HF+'?blobs=true')
        for name,record in [('GEMGen','18739231'),('AET5','18112560'),('GexMolGen','11092780')]:
            yield (name,'zenodo','https://zenodo.org/api/records/'+record)
    elif phase=='catalog':
        for name in ('CURE_TBDD','Gx2Mol','TransGEM','FAME','DEG2MOL','AET5','GexMolGen','GEMGen'):
            yield (name,'tree',f'https://api.github.com/repos/{REPOS[name]}/git/trees/HEAD?recursive=1')
        for name in ('CURE_TBDD','Gx2Mol','TransGEM','FAME','DEG2MOL','AET5','GexMolGen'):
            yield (name,'releases',f'https://api.github.com/repos/{REPOS[name]}/releases?per_page=10')
    elif phase=='prerequisites':
        yield ('GexMolGen','repo','https://api.github.com/repos/Bunnybeibei/GexMolGen')
        yield ('GEMGen','zenodo','https://zenodo.org/api/records/18739230')
        yield ('AET5','card','https://huggingface.co/'+HF+'/raw/main/README.md')
        yield ('GEMGen','releases','https://api.github.com/repos/DLS5-Omics/GEMGen/releases?per_page=10')
        for cell in GPS_CELLS:
            yield ('GPS','head',f'https://raw.githubusercontent.com/{REPOS["GPS"]}/{GPS_REV}/GPS4Drugs/data/input_gene_features/go_fingerprints_2k_{cell}.csv')
    elif phase=='canonical':
        for r in previous:
            if r['kind']=='repo' and r['baseline']=='GexMolGen' and 'github_repository_id' in r:
                repo=r['github_repository_id']
                if re.fullmatch(r'[0-9]{1,20}',repo):
                    yield ('GexMolGen','repo',f'https://api.github.com/repositories/{repo}')
                    yield ('GexMolGen','tree',f'https://api.github.com/repositories/{repo}/git/trees/HEAD?recursive=1')
                    yield ('GexMolGen','releases',f'https://api.github.com/repositories/{repo}/releases?per_page=10')
    elif phase=='readme':
        yield ('GexMolGen','readme','https://api.github.com/repositories/762990059/git/blobs/eb090cdc4a82ff4f87b99cc505992b5dade56fea')
    elif phase=='extra':
        yield ('TransGEM','subtree','https://api.github.com/repos/hzauzqy/TransGEM/git/trees/7cd8d10c3972d6113af604aa017eccb99e7f4719')
        yield ('GPS','subtree','https://api.github.com/repos/Bin-Chen-Lab/GPS/git/trees/322872dcbb8d86abb0ad2f19c70de83c22197e7b')
    elif phase=='availability':
        for name in ('PRISM_HCC_opt_RGES_norm.csv','PRISM_HUH7_efficacy.csv','HCC_CTRP_MEDIAN_mlp_2kGenes_preds_0.95.hdf5','HCC_drugs_MEDIAN_mlp_2kGenes_preds_0.95.hdf5'):
            yield ('GPS','head',f'https://raw.githubusercontent.com/{REPOS["GPS"]}/{GPS_REV}/figure_code/data_for_code/HCC_efficacy_rges/{name}')
        for variant in ('tenfold_binary','value','one_hot','binary','HCC515_ft','HCC515_rt'):
            yield ('TransGEM','head','https://raw.githubusercontent.com/hzauzqy/TransGEM/3087e7d0028b02181f0024f8b99aae28c8d7ce68/ckpt/best_ckpt_'+variant)
    elif phase=='headers':
        for row in previous:
            if row.get('result')!='metadata':
                continue
            m=row['metadata']
            if row['kind']=='tree' and row['baseline']=='GPS' and m['tree_sha']==GPS_TREE:
                for cell in GPS_CELLS:
                    path='code/results/'+cell+'/multi/model.pkl'
                    if any(v['path']==path for v in m['selected']):
                        yield ('GPS','head',f'https://raw.githubusercontent.com/{REPOS["GPS"]}/{GPS_REV}/GPS4Drugs/'+path)
            if row['kind']=='hf' and m['id']==HF and re.fullmatch('[a-f0-9]{40}',m['revision'] or ''):
                for asset in m['files']:
                    if asset['rfilename'] in ('pytorch_model.bin','model.safetensors'):
                        yield ('AET5','head',f'https://huggingface.co/{HF}/resolve/{m["revision"]}/{asset["rfilename"]}')
            if row['kind']=='zenodo' and row['baseline']=='GEMGen' and str(m['id'])=='18739231' and m['access']=='open':
                for asset in m['files'][:3]:
                    if re.fullmatch(r'[\w.\-]+',asset['key']):
                        yield ('GEMGen','head','https://zenodo.org/api/records/18739231/files/'+asset['key']+'/content')


def select(kind, obj):
    if kind=='readme':
        b=base64.b64decode(obj['content'])
        blob=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
        if not (obj['encoding']=='base64' and blob==obj['sha']=='eb090cdc4a82ff4f87b99cc505992b5dade56fea' and len(b)==5767):
            raise ValueError('unrecognized readme')
        return {'blob':blob,'sha256':sha(b),'query_strings_redacted':True,'lines':{i:safe_line(line) for i,line in enumerate(b.decode('utf-8').splitlines(),1)
                if re.search(r'(paramet|weight|training code|download|[Zz]enodo|[Mm]odel [Cc]heckpoint|licen[sc]e|huggingface)',line,re.I)}}
    if kind=='repo':
        return dict(id=obj['id'],name=obj['full_name'],license=(obj.get('license') or {}).get('spdx_id'),archived=obj.get('archived'),default_branch=obj.get('default_branch'))
    if kind in ('tree','subtree'):
        all_files=[a for a in obj['tree'] if a['type']=='blob']
        return dict(tree_sha=obj['sha'],truncated=obj['truncated'],file_count=len(all_files),
                    selected=[{k:a.get(k) for k in ('path','size','sha')} for a in all_files if kind=='subtree' or TARGET.search(a['path'])])
    if kind=='releases':
        return [{'tag':v.get('tag_name'),'published':v.get('published_at'),
                 'assets':[{k:a.get(k) for k in ('name','size','digest','state')} for a in v['assets']]} for v in obj]
    if kind=='hf':
        card=obj.get('cardData') or {}
        return dict(id=obj['id'],revision=obj.get('sha'),license=card.get('license'),gated=obj.get('gated'),
                    private=obj.get('private'),files=[{k:f.get(k) for k in ('rfilename','size','blobId','lfs')} for f in obj['siblings']])
    if kind=='zenodo':
        meta=obj['metadata']
        return dict(id=obj['id'],concept_id=obj.get('conceptrecid'),version=meta.get('version'),title=meta.get('title'),
                    doi=obj.get('doi'),concept_doi=obj.get('conceptdoi'),access=meta.get('access_right'),license=meta.get('license'),
                    files=[{k:f.get(k) for k in ('key','size','checksum','type')} for f in obj.get('files',[])])
    raise ValueError('unsupported schema')


def fetch(name,kind,url,capacity,context):
    u=urlsplit(url)
    assert u.scheme=='https' and u.netloc in ('api.github.com','raw.githubusercontent.com','huggingface.co','zenodo.org')
    method='HEAD' if kind=='head' else 'GET'
    row=dict(baseline=name,kind=kind,method=method,url=url,utc=now(),result='unknown',body_bytes=0)
    conn=http.client.HTTPSConnection(u.netloc,timeout=12,context=context)
    try:
        conn.request(method,u.path+('?' + u.query if u.query else ''),headers={'User-Agent':'PDDGen-metadata-audit/1.0',
                     'Accept':'application/json' if method=='GET' and kind!='card' else '*/*','Accept-Encoding':'identity','Connection':'close'})
        with conn.getresponse() as r:
            row['status']=r.status
            row['headers']={k:r.getheader(k) for k in ['Content-Type','Content-Length','ETag','X-Linked-Size','X-Linked-Etag','X-Repo-Commit','X-RateLimit-Remaining','Date'] if r.getheader(k)}
            if r.getheader('location'):
                dest=urlsplit(r.getheader('location'))
                row['redirect_host_only']=dest.hostname
                if kind=='repo' and dest.netloc=='api.github.com' and re.fullmatch(r'/repositories/\d+',dest.path):
                    row['github_repository_id']=dest.path.split('/')[-1]
            if method=='HEAD':
                if r.status==200:
                    row['result']='header_only'
                elif 300<=r.status<400:
                    row['result']='redirect_unfollowed'
            elif r.status==200 and ('json' in r.getheader('content-type','').lower() or
                                    (kind=='card' and r.getheader('content-type','').startswith('text/plain'))):
                limit=min(MAX_BODY,capacity)
                if int(r.getheader('Content-Length','0'))>limit:
                    row['note']='oversize; body not requested from stream'
                else:
                    raw=r.read(limit)
                    row.update(body_bytes=len(raw),sha256=sha(raw))
                    if len(raw)<limit:
                        if kind=='card':
                            row['metadata']={'license_fields':re.findall(r'^license:\s*([a-zA-Z0-9.\-]+)',raw.decode('utf-8'),re.M)}
                        else:
                            row['metadata']=select(kind,json.loads(raw))
                        row['result']='metadata'
                    else:
                        row['note']='capped; incomplete'
    except (OSError,http.client.HTTPException,ValueError,KeyError,TypeError) as exc:
        row['error_type']=type(exc).__name__
        if isinstance(exc,OSError):
            row['errno']=exc.errno
    finally:
        conn.close()
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=PHASES)
    phase=p.parse_args().phase
    OUT.mkdir(parents=True,exist_ok=True)
    previous=[]
    for stage in PHASES:
        path=OUT/(stage+'.json')
        if path.exists():
            if stage==phase:
                raise FileExistsError('phase already reserved; do not retry')
            previous.extend(load(path)['requests'])
    seen={r['url'] for r in previous}
    used=sum(r['body_bytes'] for r in previous)
    planned=list(plan(phase,previous))
    assert len(previous)+len(planned)<=MAX_REQUESTS and planned
    assert len(seen|{v[2] for v in planned})==len(previous)+len(planned)
    data=dict(phase=phase,utc=now(),max_requests=MAX_REQUESTS,max_body_bytes_total=MAX_TOTAL,
              authenticated=False,redirects_followed=False,previous_requests=len(previous),previous_body_bytes=used,requests=[])
    if phase=='core':
        data['snapshots']={name:snapshot(name) for name in REPOS}
        data['deg2mol_manifest']=load(BASE/'upstream/DEG2MOL/assets_manifest.json')['files'][:5]
    ctx=ssl.create_default_context()
    with (OUT/(phase+'.json')).open('x',encoding='utf-8') as fp:
        if phase=='availability':
            assert all(kind=='head' for _,kind,_ in planned)
            with ThreadPoolExecutor(max_workers=3) as pool:
                data['requests']=list(pool.map(lambda spec:fetch(*spec,0,ctx),planned))
            assert not any(r['body_bytes'] for r in data['requests'])
        else:
            for name,kind,url in planned:
                if used>=MAX_TOTAL:
                    break
                row=fetch(name,kind,url,MAX_TOTAL-used,ctx)
                data['requests'].append(row)
                used+=row['body_bytes']
        for row in data['requests']:
            print(row['baseline'],row['kind'],row.get('status'),row.get('error_type'),row['result'],row['body_bytes'],flush=True)
        data.update(cumulative_body_bytes=used,cumulative_requests=len(previous)+len(data['requests']))
        json.dump(data,fp,indent=2,ensure_ascii=False)
        fp.write('\n')


if __name__=='__main__':
    main()
