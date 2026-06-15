# 设计文档

## Overview

本设计描述一个独立的 Python 运行脚本 `scripts/run_humaneval_bedrock.py`，用于在 AWS Bedrock 上对 Claude 模型运行 HumanEval 编程基准测试。该脚本：

1. **调用现有 lm_eval Python API**（`simple_evaluate`）执行 HumanEval Instruct 评估
2. **评估完成后调用 CloudWatch API** 获取 Bedrock 缓存指标（`CacheReadInputTokens` / `CacheWriteInputTokens`），无需 monkey-patch
3. **生成结构化 JSON 结果文件**，包含评估分数和缓存统计
4. **生成自包含 HTML 可视化报告**，展示模型性能、缓存节省效果和逐题结果
5. **支持配置扫描模式（sweep/tune）**，在小子集上自动测试 12 种参数配置组合（apply_chat_template × thinking × max_gen_toks），找到最优 pass@1 配置后再运行完整评估

### 设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 调用方式 | Python API (`simple_evaluate`) | 比 subprocess 调用 CLI 更易获取运行时对象和精确时间窗口 |
| 缓存数据收集 | 评估后调用 CloudWatch GetMetricStatistics API | 无需 monkey-patch，直接用 AWS 官方指标（`CacheReadInputTokens`、`CacheWriteInputTokens`、`InputTokenCount`），更可靠且不侵入 lm-eval 代码 |
| HTML 报告 | 内联 CSS/JS + SVG 图表 | 满足自包含要求，无需外部库或网络连接 |
| 图表库 | 纯内联 SVG 生成 | 避免依赖 Chart.js 等外部库，确保离线可用 |
| Sweep 配置组合 | 笛卡尔积（2×2×3=12 组合） | 覆盖影响性能的关键参数，组合数可控，成本可预测 |
| Sweep 最优选择 | pass@1 优先，同分选 token 最少 | 性能为首要目标，成本为次要决策因素 |

## Architecture

```mermaid
graph TD
    A[run_humaneval_bedrock.py] --> B[参数解析模块]
    A --> C[CloudWatch 缓存指标收集器]
    A --> D[评估执行引擎]
    A --> E[报告生成器]
    
    B --> B1[CLI 参数: model, limit, output_path, num_concurrent]
    
    C --> C1[记录评估开始/结束时间戳]
    C --> C2[调用 CloudWatch GetMetricStatistics]
    C --> C3[获取 CacheReadInputTokens / CacheWriteInputTokens / InputTokenCount]
    
    D --> D1[调用 lm_eval.simple_evaluate]
    D --> D2[传递 model_args, tasks, apply_chat_template]
    
    E --> E1[JSON 结果文件]
    E --> E2[HTML 可视化报告]
    
    E2 --> F1[模型性能面板]
    E2 --> F2[缓存节省面板 + SVG 图表]
    E2 --> F3[逐题结果表格]
    E2 --> F4[评估配置面板]
```

### 数据流

```mermaid
sequenceDiagram
    participant Script as run_humaneval_bedrock.py
    participant LmEval as lm_eval.simple_evaluate
    participant LiteLLM as LiteLLMChatCompletion
    participant Bedrock as AWS Bedrock API
    participant CW as CloudWatch API
    
    Script->>Script: 记录 start_time
    Script->>LmEval: simple_evaluate(model="litellm", tasks=["humaneval_instruct"])
    
    loop 164 次请求
        LmEval->>LiteLLM: amodel_call(messages)
        LiteLLM->>Bedrock: acompletion(payload)
        Bedrock-->>LiteLLM: response
        LiteLLM-->>LmEval: 返回生成结果
    end
    
    LmEval-->>Script: EvalResults (含 pass@1 分数)
    Script->>Script: 记录 end_time
    Script->>CW: GetMetricStatistics(ModelId, start_time, end_time)
    CW-->>Script: CacheReadInputTokens, CacheWriteInputTokens, InputTokenCount
    Script->>Script: 计算缓存统计 (hit ratio, savings)
    Script->>Script: 生成 JSON 结果文件
    Script->>Script: 生成 HTML 报告
```

## Components and Interfaces

### 1. 参数解析模块 (`parse_args`)

```python
def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    # 返回 Namespace 包含:
    #   model: str  - Bedrock 模型 ID (默认 "bedrock/anthropic.claude-3-5-sonnet-20241022")
    #   limit: int | float | None  - 题目限制
    #   output_path: str  - 输出目录路径
    #   num_concurrent: int  - 并发请求数 (默认 5)
    #   max_retries: int  - 最大重试次数 (默认 3)
    #   log_samples: bool  - 是否记录每题详情
    #   mode: str  - 运行模式: "eval"(默认) 或 "sweep"/"tune"
    #   sweep_limit: int  - sweep 模式的子集大小 (默认 20)
    #   sweep_configs: str | None  - 自定义 sweep 配置 JSON 文件路径
```

### 2. CloudWatch 缓存指标收集器 (`CloudWatchCacheCollector`)

```python
class CloudWatchCacheCollector:
    """评估完成后通过 CloudWatch API 获取 Bedrock 缓存指标。"""
    
    def __init__(self, region: str, model_id: str):
        self.client = boto3.client("cloudwatch", region_name=region)
        self.model_id = model_id  # e.g., "anthropic.claude-3-5-sonnet-20241022"
    
    def get_cache_metrics(
        self, start_time: datetime, end_time: datetime
    ) -> CacheStatistics | None:
        """
        查询 CloudWatch 获取评估时间窗口内的缓存指标。
        
        查询的指标:
        - AWS/Bedrock/CacheReadInputTokens (Sum)
        - AWS/Bedrock/CacheWriteInputTokens (Sum)
        - AWS/Bedrock/InputTokenCount (Sum)
        - AWS/Bedrock/OutputTokenCount (Sum)
        - AWS/Bedrock/InvocationCount (Sum)
        
        Dimensions: ModelId=self.model_id
        Period: 60 秒（CloudWatch 最小粒度）
        
        注意: CloudWatch 指标有 1-2 分钟延迟，脚本在评估结束后等待 2 分钟再查询。
        """
    
    def compute_savings(
        self, 
        cache_read_tokens: int,
        cache_write_tokens: int,
        input_tokens: int,
        standard_input_price: float,
        cached_read_price: float,
        cache_write_price: float,
    ) -> float:
        """
        计算成本节省百分比。
        
        公式:
        without_cache_cost = (input_tokens + cache_read_tokens + cache_write_tokens) × standard_input_price
        with_cache_cost = input_tokens × standard_input_price + cache_read_tokens × cached_read_price + cache_write_tokens × cache_write_price
        savings_pct = (without_cache_cost - with_cache_cost) / without_cache_cost × 100
        """
```

### 3. 缓存统计计算 (`compute_cache_statistics`)

```python
def compute_cache_statistics(
    cache_read_tokens: int,
    cache_write_tokens: int,
    input_tokens: int,
    output_tokens: int,
    invocation_count: int,
    standard_input_price: float,
    cached_read_price: float,
    cache_write_price: float,
) -> CacheStatistics:
    """
    从 CloudWatch 聚合指标计算缓存统计。
    
    公式:
    - total_input_tokens = input_tokens + cache_read_tokens + cache_write_tokens
    - cache_hit_ratio = cache_read_tokens / total_input_tokens
    - savings_pct = 基于定价计算的成本节省百分比
    """
```

### 4. 评估执行引擎 (`run_evaluation`)

```python
def run_evaluation(
    model: str,
    limit: int | float | None,
    num_concurrent: int,
    max_retries: int,
    log_samples: bool,
) -> tuple[EvalResults, datetime, datetime, float]:
    """
    执行 HumanEval Instruct 评估。
    
    返回:
        - EvalResults: lm_eval 评估结果
        - datetime: 评估开始时间（用于 CloudWatch 查询）
        - datetime: 评估结束时间（用于 CloudWatch 查询）
        - float: 评估耗时（秒）
    """
```

### 5. JSON 报告生成 (`generate_json_report`)

```python
def generate_json_report(
    results: EvalResults,
    cache_stats: CacheStatistics | None,
    config: EvalConfig,
    output_path: str,
) -> str:
    """生成 JSON 结果文件，返回文件路径。"""
```

### 6. HTML 报告生成 (`generate_html_report`)

```python
def generate_html_report(
    results: EvalResults,
    cache_stats: CacheStatistics | None,
    problem_results: list[ProblemResult],
    config: EvalConfig,
    failed_details: list[FailedProblemDetail] | None,
    output_path: str,
) -> str:
    """生成自包含 HTML 报告文件，返回文件路径。"""
```

### 7. SVG 图表生成 (`generate_cache_summary_svg`)

```python
def generate_cache_summary_svg(
    cache_stats: CacheStatistics,
    width: int = 600,
    height: int = 300,
) -> str:
    """
    生成缓存 token 分布的 SVG 柱状图/饼图。
    
    展示: cache_read_tokens vs cache_write_tokens vs uncached_tokens 的占比
    （注：CloudWatch 返回的是聚合数据，不含逐请求明细，故用饼图展示比例而非折线图）
    """
```

## Data Models

```python
from dataclasses import dataclass
from datetime import datetime


@dataclass
class CacheStatistics:
    """从 CloudWatch 获取的缓存聚合统计。"""
    total_cache_read_tokens: int       # CloudWatch: CacheReadInputTokens (Sum)
    total_cache_write_tokens: int      # CloudWatch: CacheWriteInputTokens (Sum)
    total_input_tokens: int            # CloudWatch: InputTokenCount (Sum)
    total_output_tokens: int           # CloudWatch: OutputTokenCount (Sum)
    invocation_count: int              # CloudWatch: InvocationCount (Sum)
    total_all_input_tokens: int        # input + cache_read + cache_write
    cache_hit_ratio: float             # cache_read / total_all_input
    estimated_savings_pct: float       # 基于定价计算的节省百分比
    cost_without_cache: float          # 无缓存时的估算成本
    cost_with_cache: float             # 有缓存时的实际成本


@dataclass
class ProblemResult:
    """单道 HumanEval 题目的结果。"""
    problem_id: str  # e.g., "HumanEval/0"
    problem_name: str  # 函数名称
    passed: bool


@dataclass
class FailedProblemDetail:
    """失败题目的详细信息（用于 HTML 报告的可折叠区域）。"""
    problem_id: str
    problem_name: str
    generated_code: str
    expected_output: str  # 测试用例
    actual_output: str  # 实际执行结果或错误信息


@dataclass
class EvalConfig:
    """评估配置信息。"""
    model_id: str
    temperature: float
    max_gen_toks: int
    stop_sequences: list[str]
    task_name: str
    task_version: str
    num_concurrent: int
    timestamp: str  # ISO 格式
    duration_seconds: float
    limit: int | float | None = None
```

### CloudWatch 指标查询参数

| 指标名 | Namespace | Dimensions | Statistic |
|--------|-----------|-----------|-----------|
| `CacheReadInputTokens` | `AWS/Bedrock` | `ModelId` | Sum |
| `CacheWriteInputTokens` | `AWS/Bedrock` | `ModelId` | Sum |
| `InputTokenCount` | `AWS/Bedrock` | `ModelId` | Sum |
| `OutputTokenCount` | `AWS/Bedrock` | `ModelId` | Sum |
| `InvocationCount` | `AWS/Bedrock` | `ModelId` | Sum |

**时间窗口**: 评估 start_time 到 end_time + 2 分钟（考虑 CloudWatch 延迟）
**Period**: 60 秒（最小粒度），然后对返回的 datapoints 求和

**注意**: CloudWatch 指标有 1-2 分钟的上报延迟，脚本在评估结束后等待 120 秒再发起查询，确保数据完整。

### Claude 3.5 Sonnet Bedrock 定价 (us-east-1)

| Token 类型 | 每 1M tokens 价格 |
|-----------|-----------------|
| 标准输入 (Input) | $3.00 |
| 缓存写入 (Cache Write) | $3.75 |
| 缓存读取 (Cache Read) | $0.30 |
| 输出 (Output) | $15.00 |

脚本内置这些价格作为默认值，用户可通过命令行参数覆盖。

## Correctness Properties

### Property 1: 缓存成本计算正确性

*对于任意*有效的 CloudWatch 缓存指标（cache_read_tokens ≥ 0, cache_write_tokens ≥ 0, input_tokens ≥ 0），`compute_cache_statistics` 函数计算的结果应满足：
- `total_all_input_tokens` = input_tokens + cache_read_tokens + cache_write_tokens
- `cache_hit_ratio` = cache_read_tokens / total_all_input_tokens（当 total_all_input_tokens > 0）
- `cost_without_cache` = total_all_input_tokens × standard_input_price
- `cost_with_cache` = input_tokens × standard_input_price + cache_read_tokens × cached_read_price + cache_write_tokens × cache_write_price
- `estimated_savings_pct` = (cost_without_cache - cost_with_cache) / cost_without_cache × 100

**Validates: Requirements 5.3, 5.5**

### Property 2: CloudWatch 查询时间窗口正确性

*对于任意*评估的 start_time 和 end_time，CloudWatch 查询应使用 start_time 和 end_time + 2 分钟作为时间范围，且 Period 为 60 秒。

**Validates: Requirements 5.2**

### Property 3: JSON 报告结构完整性

*对于任意*有效的评估结果（pass@1 分数、缓存统计、配置），`generate_json_report` 生成的 JSON 应包含：`results` 字典（含 pass@1 分数）、`cache_statistics` 字典、`config` 字典（含 model_id、task_version）、`total_samples` 数量。

**Validates: Requirements 6.2**

### Property 4: HTML 报告自包含性

*对于任意*有效输入数据生成的 HTML 报告文件，该文件不应包含任何指向外部 URL 的 `<link>`、`<script src="...">` 或 `<img src="http...">` 标签。所有样式应为内联 `<style>` 标签，所有脚本应为内联 `<script>` 标签，所有图表应为内联 SVG。

**Validates: Requirements 8.2**

### Property 5: HTML 报告各区段内容完整性

*对于任意*有效的评估结果数据，生成的 HTML 报告应包含以下所有信息：
- 模型性能区段：pass@1 百分比值、总题目数、通过数、失败数、与 93.7% 基准的对比
- 缓存节省区段（如有数据）：cache hit ratio、savings percentage、各类 token 总数、SVG 饼图
- 逐题结果区段：每道题的 problem ID、函数名、pass/fail 状态（绿色/红色标识）
- 配置区段：model_id、temperature、max_gen_toks、stop sequences、task name/version、timestamp、duration

**Validates: Requirements 8.3, 8.4, 8.5, 8.6**

### Property 6: 失败题目可折叠详情渲染

*对于任意*包含失败题目详情的数据（生成代码、预期输出、实际输出），HTML 报告应为每道失败题目生成一个可折叠（collapsible）的 HTML 元素，其中包含该题的生成代码、预期输出和实际输出内容。

**Validates: Requirements 8.9**

### Property 7: 配置扫描最优选择正确性

*对于任意*有效的 sweep 结果列表（每个结果包含 pass@1 分数和 total_tokens），`select_best` 函数应满足：
- 返回的结果的 pass@1 分数等于所有结果中的最大 pass@1 分数
- 如果多个结果具有相同的最大 pass@1 分数，返回的结果的 total_tokens 应等于这些同分结果中的最小值
- 返回的结果必须是输入列表中的一个元素（不是新创建的对象）

**Validates: Requirements 9.6, 9.7**

### Property 8: Sweep 配置组合完整性

*对于任意*默认 sweep 运行，生成的配置组合应恰好为 2 × 2 × 3 = 12 个不重复组合，覆盖 `apply_chat_template` ∈ {True, False}、`thinking` ∈ {None, "adaptive"}、`max_gen_toks` ∈ {512, 1024, 2048} 的全部笛卡尔积。

**Validates: Requirements 9.3**

## 8. 配置扫描模块 (`ConfigurationSweep`)

```python
@dataclass
class SweepConfig:
    """单个 sweep 配置组合。"""
    apply_chat_template: bool
    thinking: str | None  # None or "adaptive"
    max_gen_toks: int  # 512, 1024, or 2048


@dataclass
class SweepResult:
    """单个配置的 sweep 评估结果。"""
    config: SweepConfig
    pass_at_1: float
    duration_seconds: float
    total_tokens: int


DEFAULT_SWEEP_CONFIGS = [
    SweepConfig(apply_chat_template=act, thinking=th, max_gen_toks=mgt)
    for act in [True, False]
    for th in [None, "adaptive"]
    for mgt in [512, 1024, 2048]
]  # 2 × 2 × 3 = 12 组合


class ConfigurationSweep:
    """配置扫描模式：在小子集上测试多种参数组合，找到最优配置。"""

    def __init__(
        self,
        model: str,
        sweep_limit: int = 20,
        num_concurrent: int = 5,
        max_retries: int = 3,
        configs: list[SweepConfig] | None = None,
    ):
        self.model = model
        self.sweep_limit = sweep_limit
        self.num_concurrent = num_concurrent
        self.max_retries = max_retries
        self.configs = configs or DEFAULT_SWEEP_CONFIGS

    def run_sweep(self) -> list[SweepResult]:
        """
        对每个配置组合运行子集评估，返回所有结果。
        
        对每个 SweepConfig:
        1. 构建 model_args（含 max_gen_toks, thinking）
        2. 调用 lm_eval.simple_evaluate(
               model="litellm",
               model_args=model_args,
               tasks=["humaneval_instruct"],
               limit=self.sweep_limit,
               apply_chat_template=config.apply_chat_template,
           )
        3. 提取 pass@1 分数、耗时、token 用量
        4. 收集为 SweepResult
        """

    def select_best(self, results: list[SweepResult]) -> SweepResult:
        """
        选择最优配置。
        
        规则:
        - 按 pass@1 降序排序
        - 如果 pass@1 相同，选 total_tokens 最少的
        """

    def print_comparison_table(self, results: list[SweepResult], best: SweepResult):
        """
        输出对比表格到 stdout。
        
        列: Index | apply_chat_template | thinking | max_gen_toks | pass@1 | duration | tokens
        最优行用 ★ 标记
        按 pass@1 降序排列
        """

    def save_results(self, results: list[SweepResult], output_path: str) -> str:
        """保存 sweep_results.json，返回文件路径。"""

    @staticmethod
    def load_custom_configs(json_path: str) -> list[SweepConfig]:
        """从 JSON 文件加载自定义配置组合。"""
```

### 配置扫描数据流

```mermaid
sequenceDiagram
    participant User as 用户
    participant Script as run_humaneval_bedrock.py
    participant LmEval as lm_eval.simple_evaluate
    participant Bedrock as AWS Bedrock API

    User->>Script: --mode sweep --sweep_limit 20
    
    loop 12 配置组合
        Script->>LmEval: simple_evaluate(config_i, limit=20)
        LmEval->>Bedrock: 20 requests
        Bedrock-->>LmEval: responses
        LmEval-->>Script: pass@1 for config_i
    end
    
    Script->>Script: 排序结果，选择最优配置
    Script->>User: 输出对比表格 + 最优配置
    Script->>User: 提示确认是否运行完整评估
    
    alt 用户确认
        User->>Script: yes
        Script->>LmEval: simple_evaluate(best_config, limit=None)
        LmEval->>Bedrock: 164 requests
        Bedrock-->>LmEval: responses
        LmEval-->>Script: 完整评估结果
        Script->>Script: 生成 JSON + HTML 报告
    else 用户拒绝
        User->>Script: no
        Script->>Script: 保存 sweep_results.json 并退出
    end
```

## Error Handling

| 错误场景 | 处理策略 |
|----------|----------|
| AWS 凭证无效或过期 | LiteLLM 抛出 `AuthenticationError`，脚本捕获并打印友好提示 |
| Bedrock 模型不可用 | LiteLLM 抛出 `NotFoundError`，脚本提示用户检查模型访问权限 |
| API 限流 (ThrottlingException) | LiteLLM 内置指数退避重试（由 `max_retries` 控制） |
| code_eval 模块未安装 | utils.py 模块级检查在 import 时抛出，脚本捕获并提示安装命令 |
| CloudWatch 查询无数据 | 可能因延迟不足或指标未启用；报告显示"缓存数据不可用"，其他部分正常 |
| CloudWatch 权限不足 | 捕获 `AccessDeniedException`，提示用户需要 `cloudwatch:GetMetricStatistics` 权限 |
| 评估中途失败（部分题目完成） | 脚本捕获异常，尝试生成已完成部分的报告（降级模式） |
| 输出目录不存在 | 脚本使用 `os.makedirs(output_path, exist_ok=True)` 自动创建 |
| HTML 模板渲染失败 | 使用 Python f-string 模板，避免外部模板引擎依赖；异常时回退为纯文本报告 |
| Sweep 模式某配置评估失败 | 记录该配置为失败状态（pass@1=N/A），继续评估其他配置 |
| 自定义 sweep_configs JSON 格式无效 | 捕获 JSON 解析错误，提示格式要求并退出 |
| Sweep 后用户未确认完整评估 | 保存已有 sweep 结果后正常退出 |

## Testing Strategy

### 单元测试（example-based）

| 测试目标 | 覆盖的需求 |
|----------|-----------|
| `compute_cache_statistics` 对已知输入的精确结果 | 5.3, 5.5 |
| `generate_cache_summary_svg` 输出有效 SVG | 8.7 |
| HTML 报告在缓存数据为 None 时显示"缓存数据不可用" | 8.10 |
| JSON 报告包含 task_version = "4.0" | 6.3 |
| 参数解析对无效输入的错误处理 | 7.4 |
| CloudWatch 查询构建（time range, dimensions） | 5.2 |

### 属性测试（property-based）

- **框架**: `hypothesis`（Python 生态最成熟的 PBT 库）
- **每个属性最少 100 次迭代**
- **标签格式**: `# Feature: bedrock-coding-benchmark, Property {N}: {description}`

| 属性 | 生成器策略 |
|------|-----------|
| Property 1: 缓存成本计算 | 生成随机 token 数（0-500000）和随机定价（$0.001-$100/M tokens） |
| Property 2: 时间窗口 | 生成随机 start/end datetime pairs，验证查询参数 |
| Property 3: JSON 结构 | 生成随机 pass@1 分数（0.0-1.0）、随机缓存统计、随机配置 |
| Property 4: HTML 自包含 | 生成随机组合的输入数据，检查输出 HTML 无外部引用 |
| Property 5: 区段完整性 | 生成随机题目数（1-164）、随机 pass/fail 分布、随机缓存数据 |
| Property 6: 失败详情 | 生成随机失败题目列表（含随机代码字符串），验证可折叠元素 |
| Property 7: 最优选择 | 生成随机 SweepResult 列表（1-20个，随机 pass@1 和 token 数），验证 select_best 选择正确 |
| Property 8: 配置组合 | 验证 DEFAULT_SWEEP_CONFIGS 包含 12 个不重复组合，覆盖全部笛卡尔积 |

### 集成测试

| 测试场景 | 方式 |
|----------|------|
| 端到端评估（`--limit 2`） | 实际调用 Bedrock API，验证 pass@1 > 0 |
| CloudWatch 缓存指标查询 | `--limit 10`，等待 2 分钟后查询，验证 CacheReadInputTokens > 0 |
| 完整 HTML 报告生成 | 生成报告后验证 HTML 结构和内容 |
| JSON 文件存在性和结构 | 验证输出目录包含 results.json 和 report.html |
| Sweep 模式端到端 | `--mode sweep --sweep_limit 5`，验证输出对比表格和 sweep_results.json |
| Sweep 最优配置确认 | 验证 sweep 后确认流程正确调用完整评估 |
| 自定义 sweep 配置加载 | 提供 JSON 配置文件，验证正确加载并执行 |
