"""Command-line engineering checks for the BC model prototype."""
from __future__ import annotations
import argparse,json,sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'benchmark':
        from .benchmark_cli import main as benchmark
        return benchmark(argv[1:])
    if not argv or argv[0] == 'tasks':
        from .task_cli import main as tasks
        return tasks(argv[1:] or ['list'])
    parser=argparse.ArgumentParser(prog='bc-model',description='TNBC：tasks 查看现行研究任务；其余为工程自检，不是临床评测。')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('tasks',help='查看现行科学任务、设计与准入状态（只读）')
    commands.add_parser('benchmark',help='独立计分：基线与自研模型共用的折外评测入口')
    smoke=commands.add_parser('smoke',help='Train a bounded synthetic or read-only H5AD smoke')
    smoke.add_argument('--output',required=True,help='new/empty output directory for generated artifacts')
    smoke.add_argument('--steps',type=int,default=5)
    smoke.add_argument('--seed',type=int,default=7)
    smoke.add_argument('--device',choices=['cpu'],default='cpu')
    smoke.add_argument('--input',help='optional existing H5AD read-only source')
    smoke.add_argument('--sample',help='sample_id required for multi-sample H5AD')
    smoke.add_argument('--max-units',type=int,default=64)
    smoke.add_argument('--max-genes',type=int,default=128)
    smoke.add_argument('--layer',choices=['counts','X'],default='counts',
                       help='counts = full-source-library log1p(CP10K); X = stored values unchanged')
    smoke.add_argument('--use-pi',action='store_true',help='opt into provided pi estimate (not ground truth)')
    evaluate=commands.add_parser('evaluate',help='Reload and evaluate the saved smoke specification')
    evaluate.add_argument('--checkpoint',required=True)
    evaluate.add_argument('--output',required=True,help='new JSON output file; existing files are not overwritten')
    evaluate.add_argument('--trust-checkpoint',action='store_true',
        help='explicitly trust this checkpoint source; never load untrusted .pt files (PyTorch pickle risk)')
    args=parser.parse_args(argv)
    from .training import run_smoke,evaluate_checkpoint
    if args.command=='smoke':
        out=run_smoke(args.output,steps=args.steps,seed=args.seed,input_path=args.input,
                      sample_id=args.sample,max_units=args.max_units,max_genes=args.max_genes,
                      use_pi=args.use_pi,device=args.device,layer=args.layer)
    else:
        out=evaluate_checkpoint(args.checkpoint,args.output,trusted=args.trust_checkpoint)
    print(json.dumps(out,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':raise SystemExit(main())
