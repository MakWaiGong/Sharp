"""Read-only TNBC research protocol CLI. Direct execution requires only stdlib."""
from __future__ import annotations

import argparse
import json
import sys

if __package__:
    from . import task_protocol as protocol
    from .task_json import read_json
else:
    import task_protocol as protocol
    from task_json import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='TNBC 科学任务：查看定义或核对设计草案，不执行训练。',
        epilog='历史清单复现请使用 task_cli_v1.py，旧输出不自动迁移。')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='列出三个科学任务及其研究地位')
    describe = commands.add_parser('describe', help='查看输入、输出、监督、指标和对照')
    describe.add_argument('--task', required=True, type=protocol.task_id, choices=protocol.TASKS,
                          help='可直接输入中文全名或上列语义标识')
    validate = commands.add_parser('validate', help='检查研究设计并展开首轮配对比较，不读取患者数据')
    validate.add_argument('--manifest', required=True, help='设计草案 JSON 路径；- 表示标准输入')
    args = parser.parse_args(argv)
    try:
        if args.command == 'list':
            result = protocol.list_tasks()
        elif args.command == 'describe':
            result = protocol.describe_task(args.task)
        else:
            result = protocol.validate_manifest(read_json(args.manifest))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        print('task_cli: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
