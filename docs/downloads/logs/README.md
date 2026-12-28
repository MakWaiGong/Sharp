# 下载日志区｜一批一个日志，重试只追加

这里对应 `data_root/downloads/logs/`。例如 `20261228_demo_01.log` 对应[缓冲区](../staging/README.md)的 `20261228_demo_01/`。这里只存下载与交接记录，不存实际数据、模型训练日志或数据库备份。统计日志时只数批次 `.log` 文件。

## 如何写

在 Home 的 TME_Lab 仓根调用 `python3 -B -m tme_lab --config configs/paths.local.yaml prepare-download 20261228_demo_01`。`log` 指向新建的空日志或已有日志。该命令不会代替下载器写入进度。使用工具的追加选项；Shell 追加用 `>>`，不能用 `>` 覆盖历史。只记录脱敏事件，不能把未经检查的完整调试输出直接重定向进来。

每次尝试记录带时区的开始和结束时间、批次、公开来源或版本、文件代号、工具、退出码、核验结果及下一步。失败后续写新一条，不删除失败记录。格式可自定，下面是虚构示例：

```text
2026-12-28T09:00:00+08:00 batch=demo_01 source=example_r1 file=part_A attempt=1 start
2026-12-28T09:03:00+08:00 batch=demo_01 file=part_A exit=18 partial=yes next=resume
2026-12-28T09:10:00+08:00 batch=demo_01 file=part_A attempt=2 resume
2026-12-28T09:14:00+08:00 batch=demo_01 file=part_A exit=0 bytes=2048
2026-12-28T09:16:00+08:00 batch=demo_01 expected=1 received=1 checksum=matched next=parse
```

## 如何判断下一步

- 空日志仅表示没有记录；仅有开始行时先查文件是否还在写、下载器是否仍在运行。不要直接重试。
- 非零退出码先查原因；退出码为零后仍需对清单、大小和可用校验值。没有官方摘要要如实写明，不伪造 `matched`。
- 确认解析、写库和回读结果后再标记完成。失败写清缺件、断点和责任人，便于接班。
- 不写患者标识、凭据、Cookie、密钥、带签名链接或临床内容。禁止在公共报告中直接附原始日志。

完整命令、续传判断和交接单见代码仓 `docs/handbook.md` 第 05、06、15、16 节。
