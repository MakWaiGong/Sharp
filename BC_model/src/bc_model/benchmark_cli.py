"""One offline CLI for baseline and candidate predictions, never for training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .offline_benchmark import (check_development_source, freeze, load_bound,
                                make_submission, require, score, validate_design)


def parser(legacy=False):
    p = argparse.ArgumentParser(prog='bc-benchmark', description='独立折外评测：不训练、不加载模型、不放行临床设计。')
    commands = p.add_subparsers(dest='action', required=True)
    freeze_cmd = commands.add_parser('freeze', help='评价侧：检查设计和真值名册，输出设计锁')
    freeze_cmd.add_argument('--spec', type=Path, required=True)
    submit = commands.add_parser('submit', help='模型侧：包装一个方法的预测；不接受真值名册')
    submit.add_argument('--method', required=True)
    submit.add_argument('--rows', type=Path, required=True)
    submit.add_argument('--trace', type=Path, required=True, help='代码、配置、逐折状态摘要与训练成员')
    evaluate = commands.add_parser('score', help='评价侧：按冻结协议统一计分')
    evaluate.add_argument('--pred', type=Path, required=True, action='append')
    evaluate.add_argument('--pred-sha256', required=not legacy, action='append', help='按 --pred 的相同顺序逐项传入')
    replay = commands.add_parser('replay-tonic', help='仅 lqh：回放已冻结的 20 项开发基线；不接收新提交')
    for cmd in (freeze_cmd, evaluate):
        cmd.add_argument('--roster', type=Path, required=True)
    for cmd in (submit, evaluate):
        cmd.add_argument('--plan', type=Path, required=True)
        cmd.add_argument('--lock', required=True)
    for cmd in (freeze_cmd, submit, evaluate, replay):
        cmd.add_argument('--out', type=Path, required=True, help='新建 JSON，拒绝覆盖')
    return p


def execute(args):
    if args.action == 'freeze':
        return freeze(args.spec, args.roster)
    if args.action == 'submit':
        plan, _ = load_bound(args.plan,args.lock)
        validate_design(plan)
        return make_submission(plan,args.lock,args.method,load_bound(args.rows)[0],load_bound(args.trace)[0])
    if args.action == 'replay-tonic':
        from .benchmark_replay import replay_tonic
        return replay_tonic()
    report=score(args.plan,args.lock,args.roster,args.pred,args.pred_sha256)
    require(report['declared_folds_checked'] or args.legacy, 'use a newly frozen design')
    return report


def main(argv=None, *, legacy=False):
    args = parser(legacy).parse_args(argv)
    args.legacy=legacy
    try:
        path = args.out.absolute()
        check_development_source(path,path.resolve())
        require(path == path.resolve() and not path.exists() and not path.is_symlink(), 'expected new output')
        data = execute(args)
        payload = (json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
        with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb') as f:
            f.write(payload)
        print(json.dumps({'action':args.action, 'sha256':hashlib.sha256(payload).hexdigest()}))
        return 0
    except (ValueError, OSError, TypeError, KeyError, ArithmeticError) as exc:
        # Never echo identifiers, user-supplied strings or the contents of malformed rows.
        kind = 'access denied' if isinstance(exc, PermissionError) else 'invalid input, integrity mismatch or output conflict'
        print(f'bc-benchmark {args.action}: {kind} ({type(exc).__name__})',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
