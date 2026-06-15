# Bedrock Claude HumanEval 编程基准测试

## 概述

本脚本用于在 AWS Bedrock 上对 Claude 模型运行 HumanEval 编程基准测试，评估模型的代码生成能力（pass@1），并测量 Bedrock Prompt Caching 带来的成本节省。

## 前提条件

- AWS CLI 已配置（`aws configure`），default profile 可用
- Python 3.10+
- 已安装依赖：`pip install "lm_eval[litellm]" evaluate boto3`
- Bedrock 模型访问已开启（`us.anthropic.claude-opus-4-8`）

## 快速开始

### 1. 快速验证（5 题）
```bash
python scripts/run_humaneval_bedrock.py --model "bedrock/us.anthropic.claude-opus-4-8" --limit 5 --output_path ./results_quick
```

### 2. 配置扫描（找最优参数）
```bash
python scripts/run_humaneval_bedrock.py --mode sweep --model "bedrock/us.anthropic.claude-opus-4-8" --sweep_limit 10 --output_path ./results_sweep
```

测试 12 种配置组合（apply_chat_template × thinking × max_gen_toks），找到最高 pass@1 的配置。

### 3. 完整评估（164 题）
```bash
python scripts/run_humaneval_bedrock.py --model "bedrock/us.anthropic.claude-opus-4-8" --output_path ./results_full --log_samples
```

## 输出文件

| 文件 | 说明 |
|------|------|
| `results.json` | 结构化评估结果（pass@1、缓存统计、配置） |
| `report.html` | 自包含 HTML 可视化报告（直接浏览器打开） |
| `sweep_results.json` | Sweep 模式的配置对比结果 |

## Prompt Caching 工作原理

脚本注入一个 >4096 tokens 的系统提示（coding assistant instructions），并标记 `cache_control: {type: ephemeral}`。Bedrock 在第一次请求时缓存该提示，后续 163 次请求从缓存读取，按 $0.30/M tokens（vs 标准 $3.00/M）计费，节省约 90%。

缓存统计直接从每次 API 响应的 `usage.cache_creation_input_tokens` / `usage.cache_read_input_tokens` 字段收集，无需等待 CloudWatch。

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `bedrock/anthropic.claude-3-5-sonnet-20241022` | Bedrock 模型 ID |
| `--limit` | None (全部 164 题) | 评估题目数 |
| `--output_path` | `./results` | 输出目录 |
| `--num_concurrent` | 5 | 并发请求数 |
| `--max_retries` | 3 | API 重试次数 |
| `--log_samples` | False | 记录每题详情 |
| `--mode` | `eval` | 运行模式：eval/sweep/tune |
| `--sweep_limit` | 20 | Sweep 子集大小 |
| `--sweep_configs` | None | 自定义 sweep 配置 JSON |

## 已知限制

1. Claude Opus 4.8 不支持 assistant prefill（gen_prefix），脚本通过 monkey-patch 自动处理
2. Claude Opus 4.8 不支持 temperature 参数，脚本自动添加 `drop_temperature=True`
3. Bedrock prompt caching 要求缓存内容 ≥ 4096 tokens（inference profile 限制）
4. pass@1 = 40.2% 低于 Anthropic 官方 93.7%，因为 HumanEval instruct 任务依赖 gen_prefix 来引导输出格式，而 Opus 4.8 不支持此功能
