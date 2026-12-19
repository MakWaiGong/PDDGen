"""Aggregate loss stages of sealed development attempts. No repair or resampling."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from rdkit import Chem, rdBase

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check


def classify(text):
    p=Chem.SmilesParserParams();p.sanitize=False;p.parseName=False;p.allowCXSMILES=False
    mol=Chem.MolFromSmiles(text,p)
    if not mol:return 'strict_parse'
    failure=Chem.SanitizeMol(mol,catchErrors=True)
    return str(failure) if failure else 'other_policy_or_cleanup'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--generation-lock',required=True);args=p.parse_args();dest=args.out/'generation'
    check(file_hash(dest/'locked.json')==args.generation_lock,'wrong run')
    lock=load(dest/'locked.json');plan=load(dest/'plan.json')
    check(file_hash(dest/'plan.json')==lock['plan'] and rdBase.rdkitVersion==plan['env']['rdkit'],'wrong settings')
    table={}
    with rdBase.BlockLogs():
        for name,entry in lock['logs'].items():
            path=dest/name;check(file_hash(path)==entry['sha256'],'log changed')
            with path.open(encoding='utf8') as stream:
                for row in map(json.loads,stream):
                    counts=table.setdefault(row['arm'],Counter())
                    for item in row['attempts']:
                        if item['status']=='chemistry':counts[classify(item['raw'])]+=1
    results=load(dest/'scores.json')
    for arm,stat in table.items():
        check(sum(stat.values())==results['arms'][arm]['counts']['chemistry'],'missing failure')
        print(arm,stat)
    save(dest/'failure_audit.json',dict(locked=args.generation_lock,code=file_hash(__file__),counts=table,
        definition='First RDKit sanitization failure flag after strict unsanitized parse. Categories are not causal.'))


if __name__=='__main__':main()
