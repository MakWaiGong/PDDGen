"""Run or verify a new, local, development-only response function experiment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('fit','score','generate','score-generation'))
    parser.add_argument('--out', type=Path, required=True, help='fit run directory; created exclusively by fit')
    parser.add_argument('--device', choices=('cuda','cpu'), default='cpu')
    parser.add_argument('--expected',help='SHA-256 printed by fit (or by generate for score-generation)')
    args=parser.parse_args()
    if (args.action=='fit') != (args.expected is None):
        parser.error('supply --expected for all stages other than fit')
    dest=args.out/'generation'
    if args.action=='fit':
        from pddgen.training.response_function import run
        run(args.out,args.device)
    elif args.action=='score':
        from pddgen.benchmarks.response_function import score
        score(args.out,args.expected,args.device)
    elif args.action=='generate':
        from pddgen.training.response_generation import generate
        generate(args.out,args.expected,dest,args.device)
    else:
        from pddgen.benchmarks.response_generation import score_generation
        score_generation(args.out,dest,args.expected,args.device)


if __name__=='__main__':
    main()
