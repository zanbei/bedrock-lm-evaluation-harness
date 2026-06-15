# Implementation Plan: Bedrock HumanEval 编程基准评估脚本

## Overview

创建一个独立 Python 脚本 `scripts/run_humaneval_bedrock.py`，调用 lm_eval Python API 运行 HumanEval Instruct 评估，通过 CloudWatch API 获取缓存指标，并生成 JSON 结果和自包含 HTML 可视化报告。支持配置扫描（sweep）模式，在小子集上自动测试多种参数配置组合以找到最优性能配置。不修改 lm-evaluation-harness 任何原始代码。

## Tasks

- [x] 1. 创建脚本骨架与核心数据模型
  - [x] 1.1 创建 `scripts/run_humaneval_bedrock.py` 文件，实现参数解析模块和数据模型定义
    - 创建 `scripts/` 目录（如不存在）
    - 定义 `CacheStatistics`、`ProblemResult`、`FailedProblemDetail`、`EvalConfig` 数据类
    - 实现 `parse_args()` 函数：支持 `--model`、`--limit`、`--output_path`、`--num_concurrent`、`--max_retries`、`--log_samples` 参数
    - 设置合理的默认值（model=bedrock/anthropic.claude-3-5-sonnet-20241022, num_concurrent=5, max_retries=3）
    - _Requirements: 2.1, 2.2, 2.3_

  - [ ]* 1.2 编写数据模型和参数解析的单元测试
    - 测试 `CacheStatistics` 字段计算的一致性
    - 测试参数解析的默认值和覆盖行为
    - 测试无效参数（如 --limit 0）的错误处理
    - _Requirements: 7.4_

- [x] 2. 实现评估执行引擎与缓存指标收集器
  - [x] 2.1 实现 `run_evaluation()` 函数
    - 调用 `lm_eval.simple_evaluate()` 执行 HumanEval Instruct 评估
    - 记录评估开始/结束时间戳（用于 CloudWatch 查询）
    - 传递 `model`、`model_args`、`tasks=["humaneval_instruct"]`、`apply_chat_template=True`、`log_samples` 等参数
    - 返回评估结果、开始时间、结束时间和耗时
    - _Requirements: 1.1, 1.2, 2.1, 2.5, 6.1_

  - [x] 2.2 实现 `CloudWatchCacheCollector` 类
    - 初始化 boto3 CloudWatch 客户端
    - 实现 `get_cache_metrics(start_time, end_time)` 方法：查询 `CacheReadInputTokens`、`CacheWriteInputTokens`、`InputTokenCount`、`OutputTokenCount`、`InvocationCount` 指标
    - 使用 `ModelId` dimension 过滤，Period=60 秒
    - 对返回的 datapoints 按时间聚合求和
    - 评估结束后等待 120 秒再查询（应对 CloudWatch 1-2 分钟延迟）
    - _Requirements: 5.1, 5.2_

  - [x] 2.3 实现 `compute_cache_statistics()` 函数
    - 计算 `total_all_input_tokens` = input_tokens + cache_read_tokens + cache_write_tokens
    - 计算 `cache_hit_ratio` = cache_read_tokens / total_all_input_tokens
    - 计算成本：`cost_without_cache` = total_all_input_tokens × standard_input_price
    - 计算成本：`cost_with_cache` = input × std_price + cache_read × cached_price + cache_write × write_price
    - 计算 `estimated_savings_pct` = (without - with) / without × 100
    - Claude 3.5 Sonnet 默认定价：input $3/M, cache write $3.75/M, cache read $0.30/M, output $15/M
    - _Requirements: 5.3, 5.5_

  - [ ]* 2.4 编写 `compute_cache_statistics` 属性测试
    - **Property 1: 缓存成本计算正确性**
    - **Validates: Requirements 5.3, 5.5**
    - 使用 hypothesis 生成随机 token 数（0-500000）和随机定价
    - 验证 total_all_input_tokens、cache_hit_ratio、cost_without_cache、cost_with_cache、estimated_savings_pct 的数学关系

  - [ ]* 2.5 编写 CloudWatch 查询时间窗口属性测试
    - **Property 2: CloudWatch 查询时间窗口正确性**
    - **Validates: Requirements 5.2**
    - 使用 hypothesis 生成随机 start/end datetime pairs
    - 验证查询的 EndTime = end_time + 2 分钟，Period = 60

- [x] 3. Checkpoint - 确保核心逻辑测试通过
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. 实现报告生成模块
  - [x] 4.1 实现 `generate_json_report()` 函数
    - 输出 JSON 包含：`results`（pass@1 分数）、`cache_statistics`（缓存统计或 null）、`config`（评估配置含 task_version="4.0"）、`total_samples`
    - 使用 `os.makedirs(output_path, exist_ok=True)` 确保输出目录存在
    - 保存为 `{output_path}/results.json`
    - _Requirements: 6.2, 6.3_

  - [ ]* 4.2 编写 JSON 报告结构属性测试
    - **Property 3: JSON 报告结构完整性**
    - **Validates: Requirements 6.2**
    - 使用 hypothesis 生成随机 pass@1 分数、随机缓存统计、随机配置
    - 验证生成的 JSON 包含所有必需字段

  - [x] 4.3 实现 `generate_cache_summary_svg()` 函数
    - 生成缓存 token 分布的 SVG 饼图/柱状图
    - 展示 cache_read_tokens vs cache_write_tokens vs uncached_tokens 占比
    - 纯内联 SVG，不依赖任何外部库
    - _Requirements: 8.7_

  - [x] 4.4 实现 `generate_html_report()` 函数
    - 生成自包含 HTML 报告（内联 CSS + JS + SVG）
    - 模型性能面板：pass@1 百分比、总题目数、通过/失败数、与 93.7% 基准对比
    - 缓存节省面板：cache hit ratio、savings pct、各类 token 总数、SVG 图表
    - 逐题结果表格：problem ID、函数名、pass/fail（绿/红标识）
    - 评估配置面板：model_id、temperature、max_gen_toks、stop sequences、timestamp、duration
    - 失败题目可折叠详情（如 log_samples 开启）
    - 缓存数据不可用时显示"缓存数据不可用"提示
    - 保存为 `{output_path}/report.html`
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.8, 8.9, 8.10_

  - [ ]* 4.5 编写 HTML 报告自包含性属性测试
    - **Property 4: HTML 报告自包含性**
    - **Validates: Requirements 8.2**
    - 使用 hypothesis 生成随机输入数据组合
    - 验证输出 HTML 无外部 `<link>`、`<script src>`、`<img src="http...">` 引用

  - [ ]* 4.6 编写 HTML 报告区段完整性属性测试
    - **Property 5: HTML 报告各区段内容完整性**
    - **Validates: Requirements 8.3, 8.4, 8.5, 8.6**
    - 生成随机题目数、随机 pass/fail 分布、随机缓存数据
    - 验证 HTML 包含所有必需的信息区段

  - [ ]* 4.7 编写失败题目可折叠详情属性测试
    - **Property 6: 失败题目可折叠详情渲染**
    - **Validates: Requirements 8.9**
    - 生成随机失败题目列表（含随机代码字符串）
    - 验证 HTML 为每道失败题目生成可折叠元素

- [x] 5. 实现主函数与错误处理
  - [x] 5.1 实现 `main()` 函数，串联所有模块
    - 解析参数 → 运行评估 → 等待 120s → 查询 CloudWatch → 计算缓存统计 → 提取逐题结果 → 生成 JSON → 生成 HTML
    - 错误处理：捕获 AWS 认证错误、模型不可用错误、CloudWatch 权限不足等
    - CloudWatch 查询失败时降级为无缓存数据模式（报告仍正常生成）
    - 打印评估摘要到 stdout（pass@1 分数、缓存命中率、输出文件路径）
    - _Requirements: 5.3, 6.1, 8.10_

- [x] 6. Checkpoint - 确保所有测试通过
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 7. 端到端验证
  - [x] 7.1 运行快速烟雾测试（`--limit 5`）验证端到端流程
    - 执行命令：`python scripts/run_humaneval_bedrock.py --limit 5 --output_path ./results_smoke`
    - 验证：评估正常完成、pass@1 > 0、results.json 和 report.html 生成成功
    - 验证：HTML 报告在浏览器中可正常打开
    - _Requirements: 7.1, 7.2, 7.3_

  - [ ] 7.2 运行完整 164 题评估
    - 执行命令：`python scripts/run_humaneval_bedrock.py --output_path ./results_full --log_samples`
    - 验证：pass@1 在 88.7%-98.7% 范围内（Anthropic 官方 93.7% ± 5pp）
    - 验证：CloudWatch 缓存指标正常获取、cache_hit_ratio > 0
    - 验证：HTML 报告包含完整的缓存节省面板和逐题结果
    - _Requirements: 1.1, 3.1, 5.1, 5.2, 5.3, 8.3, 8.4, 8.5_

- [x] 8. 实现配置扫描模式（Configuration Sweep）
  - [x] 8.1 实现 `SweepConfig` 和 `SweepResult` 数据模型
    - 定义 `SweepConfig` 数据类：`apply_chat_template`(bool)、`thinking`(str|None)、`max_gen_toks`(int)
    - 定义 `SweepResult` 数据类：`config`(SweepConfig)、`pass_at_1`(float)、`duration_seconds`(float)、`total_tokens`(int)
    - 定义 `DEFAULT_SWEEP_CONFIGS` 常量：12 个配置组合（2×2×3 笛卡尔积）
    - _Requirements: 9.3_

  - [x] 8.2 扩展参数解析以支持 sweep 模式
    - 添加 `--mode` 参数：支持 "eval"（默认）、"sweep"、"tune"
    - 添加 `--sweep_limit` 参数：sweep 子集大小（默认 20）
    - 添加 `--sweep_configs` 参数：自定义配置 JSON 文件路径
    - _Requirements: 9.1, 9.2, 9.12_

  - [x] 8.3 实现 `ConfigurationSweep` 类核心逻辑
    - 实现 `run_sweep()` 方法：遍历所有配置组合，对每个组合调用 `lm_eval.simple_evaluate()` 并传入对应参数
    - 对于 `thinking` 参数：通过 `model_args` 传递 `thinking=adaptive`
    - 对于 `apply_chat_template`：作为 `simple_evaluate()` 的参数传递
    - 对于 `max_gen_toks`：通过 `model_args` 传递
    - 记录每个配置的 pass@1、耗时、token 用量
    - _Requirements: 9.1, 9.3, 9.4_

  - [x] 8.4 实现 `select_best()` 方法和结果输出
    - 按 pass@1 降序排序，同分时按 total_tokens 升序选择最优
    - 实现 `print_comparison_table()`：输出格式化表格到 stdout，最优行用 ★ 标记
    - 实现 `save_results()`：保存 `sweep_results.json` 到输出目录
    - _Requirements: 9.5, 9.6, 9.7, 9.11_

  - [x] 8.5 实现 sweep 后确认与完整评估触发
    - sweep 完成后提示用户确认是否用最优配置运行完整 164 题评估
    - 用户确认：自动调用 `run_evaluation()` 使用最优配置参数
    - 用户拒绝：保存 sweep_results.json 并正常退出
    - _Requirements: 9.8, 9.9, 9.10_

  - [x] 8.6 实现自定义 sweep 配置加载
    - 实现 `load_custom_configs()` 静态方法：从 JSON 文件解析配置列表
    - JSON 格式：`[{"apply_chat_template": true, "thinking": "adaptive", "max_gen_toks": 1024}, ...]`
    - 验证加载的配置格式有效性
    - _Requirements: 9.12_

  - [ ]* 8.7 编写 sweep 最优选择属性测试
    - **Property 7: 配置扫描最优选择正确性**
    - **Validates: Requirements 9.6, 9.7**
    - 使用 hypothesis 生成随机 SweepResult 列表（1-20个）
    - 验证 select_best 返回的 pass@1 等于最大值
    - 验证同分时选择 token 最少的配置

  - [ ]* 8.8 编写 sweep 配置组合完整性属性测试
    - **Property 8: Sweep 配置组合完整性**
    - **Validates: Requirements 9.3**
    - 验证 DEFAULT_SWEEP_CONFIGS 恰好 12 个不重复组合
    - 验证覆盖 apply_chat_template × thinking × max_gen_toks 全部笛卡尔积

- [ ] 9. Checkpoint - 确保 sweep 模块测试通过
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 10. 端到端验证（含 sweep 模式）
  - [ ] 10.1 运行 sweep 模式烟雾测试
    - 执行命令：`python scripts/run_humaneval_bedrock.py --mode sweep --sweep_limit 5 --output_path ./results_sweep`
    - 验证：12 个配置组合均执行完成
    - 验证：对比表格正确输出、最优配置正确标记
    - 验证：`sweep_results.json` 生成且结构完整
    - _Requirements: 9.1, 9.3, 9.5, 9.6, 9.11_

  - [ ] 10.2 验证 sweep 后完整评估流程
    - 执行 sweep 后确认完整评估
    - 验证：完整评估使用最优配置参数
    - 验证：最终生成的 results.json 和 report.html 正常
    - _Requirements: 9.8, 9.9_

- [ ] 11. Final checkpoint - 确认所有验证通过
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- 本项目仅创建一个新文件 `scripts/run_humaneval_bedrock.py`，不修改任何 lm-evaluation-harness 原始代码
- 测试文件建议放在 `scripts/tests/test_run_humaneval_bedrock.py`
- 属性测试使用 `hypothesis` 库
- CloudWatch 指标有 1-2 分钟延迟，脚本等待 120 秒后查询
- 完整评估（164题）预计耗时 10-30 分钟（取决于并发数和 API 限流情况）
- Sweep 模式（12 配置 × 20 题子集 = 240 次评估）预计耗时 30-60 分钟
- `thinking=adaptive` 模式会显著增加 token 用量和耗时，但可能提升代码生成质量

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "2.1", "2.2", "2.3"] },
    { "id": 2, "tasks": ["2.4", "2.5", "4.1", "4.3"] },
    { "id": 3, "tasks": ["4.2", "4.4"] },
    { "id": 4, "tasks": ["4.5", "4.6", "4.7", "5.1"] },
    { "id": 5, "tasks": ["7.1"] },
    { "id": 6, "tasks": ["7.2"] },
    { "id": 7, "tasks": ["8.1", "8.2"] },
    { "id": 8, "tasks": ["8.3", "8.6"] },
    { "id": 9, "tasks": ["8.4", "8.5", "8.7", "8.8"] },
    { "id": 10, "tasks": ["10.1"] },
    { "id": 11, "tasks": ["10.2"] }
  ]
}
```
