# Requirements Document

## Introduction

本功能使用户能够通过 lm-evaluation-harness 框架对 AWS Bedrock 上的 Claude 模型运行 HumanEval 编程基准测试，并验证模型的代码生成能力是否达到 Anthropic 官方公布的水平（Claude 3.5 Sonnet 在 HumanEval 上的 pass@1 约为 93.7%）。此外，本功能还将测量 Bedrock Auto Caching 带来的成本节省效果，并生成 HTML 可视化报告。

**无需修改 lm-evaluation-harness 原始代码。** 现有的 `LiteLLMChatCompletion` 后端（litellm 1.84.5）已完整支持 Bedrock 路由，`humaneval_instruct` 任务配置已就绪，AWS default profile 认证已验证可用。本功能仅需编写一个独立的 Python 运行脚本来：
1. 调用现有 `lm_eval` CLI 运行 HumanEval 基准
2. 收集 Bedrock 响应中的缓存元数据（cache_creation_input_tokens / cache_read_input_tokens）
3. 生成自包含 HTML 可视化报告总结测试结果

评估流程利用现有的 LiteLLM 后端，使用 `humaneval_instruct` 任务变体（专为 Claude 等对话补全模型设计），通过代码执行进行 pass@1 评分。由于 164 道 HumanEval 题目共享相同的系统提示前缀，Bedrock 的自动提示缓存（Auto Caching）会在单次评估运行中自动缓存该共享前缀，用户可通过响应元数据中的缓存 token 分类来量化成本节省。

## Glossary

- **Evaluation_Harness**: EleutherAI lm-evaluation-harness 框架，提供对标准化基准测试评估语言模型的统一接口。
- **LiteLLM_Backend**: Evaluation_Harness 内的 `litellm` 模型后端，通过 LiteLLM SDK 将请求路由到 AWS Bedrock 等 LLM 服务商。
- **AWS_Bedrock**: Amazon 的托管服务，通过 API 提供基础模型（包括 Claude）的访问，使用 AWS 凭证进行身份验证。
- **Default_AWS_Profile**: 存储在 `~/.aws/credentials` 和 `~/.aws/config` 中 `[default]` 配置文件下的 AWS 凭证和配置，由 AWS SDK 自动使用。
- **HumanEval**: OpenAI 发布的代码生成基准测试，包含 164 道 Python 编程题，每道题给出函数签名和文档字符串，要求模型生成函数实现，通过运行测试用例验证正确性。
- **HumanEval_Instruct**: HumanEval 的指令调优变体（`humaneval_instruct` 任务），专为对话补全模型（如 Claude）设计，使用自然语言指令格式提供题目，并通过 `gen_prefix` 引导模型输出代码。
- **Pass_At_K**: 代码生成基准的核心指标，pass@1 表示模型在单次生成中产出正确代码的比率，通过执行预设测试用例进行验证。
- **Bedrock_Model_ID**: AWS Bedrock 用于路由请求到 Claude 模型的标识符，格式为 `anthropic.claude-<variant>`（LiteLLM 前缀格式：`bedrock/anthropic.claude-<variant>`）。
- **Prompt_Caching**: AWS Bedrock 提供的自动提示缓存功能（Auto Caching），自动检测并缓存多个请求间重复的提示前缀，无需手动开启或配置。当后续请求命中缓存时，Bedrock 响应元数据中会返回 `cache_creation_input_tokens`（缓存写入）和 `cache_read_input_tokens`（缓存读取）字段，读取缓存的 token 按较低价格计费。
- **Code_Eval**: Hugging Face `evaluate` 库中的代码评估模块，负责在沙箱环境中执行模型生成的代码并验证测试用例通过率。
- **HTML_Report**: 评估完成后生成的自包含 HTML 文件，在浏览器中以可视化方式呈现模型性能、缓存统计、逐题结果和评估配置信息，无需外部依赖即可打开查看。
- **Configuration_Sweep**: 配置扫描模式，在完整评估之前先在小子集上自动测试多种参数配置组合（apply_chat_template、thinking、max_gen_toks），找到最优 pass@1 配置后再运行完整评估，以节省 API 成本。

## Requirements

### Requirement 1: 运行 HumanEval Instruct 编程基准测试

**User Story:** 作为开发者，我希望对 Bedrock 上的 Claude 模型运行 HumanEval Instruct 编程基准测试，以验证模型的代码生成能力是否达到 Anthropic 官方公布的约 93.7% pass@1 水平。

#### Acceptance Criteria

1. WHEN the user invokes `lm_eval --model litellm --model_args model=bedrock/anthropic.claude-3-5-sonnet-20241022 --tasks humaneval_instruct`, THE Evaluation_Harness SHALL load the HumanEval_Instruct task configuration and execute the evaluation against all 164 HumanEval problems.
2. WHEN the HumanEval_Instruct evaluation completes, THE Evaluation_Harness SHALL compute the Pass_At_K metric with k=1 by executing the generated code against the provided test cases using the Code_Eval module.
3. WHEN a HumanEval_Instruct prompt is formatted, THE Evaluation_Harness SHALL wrap the function signature and docstring in a natural language instruction format and set `gen_prefix` to guide the model to output code within a Python code block.
4. WHEN a model response contains a markdown code fence (`` ``` ``), THE Evaluation_Harness SHALL truncate the response at the first closing code fence to extract only the function implementation.
5. THE Evaluation_Harness SHALL prepend the original function signature (`prompt` field) to each generated response before executing the test cases, forming a complete Python function for validation.
6. THE Evaluation_Harness SHALL use `do_sample: false` (greedy decoding) and `max_gen_toks: 1024` as default generation parameters for HumanEval_Instruct to ensure deterministic and complete code generation.
7. THE Evaluation_Harness SHALL use stop sequences `\nclass`, `\ndef`, `\n#`, `\nif`, `\nprint` to terminate generation when the model begins a new code block outside the target function.

### Requirement 2: 配置 Claude 模型参数以运行编程基准

**User Story:** 作为开发者，我希望能灵活配置 Claude 模型的 Bedrock 连接参数，以便在不同 Claude 模型版本间切换并控制评估行为。

#### Acceptance Criteria

1. WHEN the user specifies `--model_args model=bedrock/anthropic.claude-3-5-sonnet-20241022`, THE LiteLLM_Backend SHALL route requests to Claude 3.5 Sonnet on AWS_Bedrock for HumanEval_Instruct evaluation.
2. WHEN the user specifies `--model_args` with `num_concurrent`, `max_retries`, `max_gen_toks`, or `timeout` parameters, THE LiteLLM_Backend SHALL apply those parameters to the HumanEval_Instruct evaluation request configuration.
3. WHEN the user specifies `--model_args num_concurrent=N` where N is a positive integer, THE LiteLLM_Backend SHALL send up to N HumanEval_Instruct evaluation requests concurrently to AWS_Bedrock.
4. IF an API request to AWS_Bedrock fails due to throttling during HumanEval_Instruct evaluation, THEN THE LiteLLM_Backend SHALL retry the request with exponential backoff up to 3 retries by default, configurable via the `max_retries` model argument.
5. WHEN the user specifies `--apply_chat_template`, THE Evaluation_Harness SHALL format the HumanEval_Instruct prompts using the chat completion message format required by Claude on Bedrock.
6. IF the specified Bedrock_Model_ID is not available in the user's AWS account or region, THEN THE LiteLLM_Backend SHALL return an error message indicating model access is not enabled.

### Requirement 3: 验证 Pass@1 得分与官方基准一致

**User Story:** 作为开发者，我希望验证 Bedrock 上 Claude 的 HumanEval pass@1 得分是否与 Anthropic 官方公布的基准一致，以确认评估流程的正确性。

#### Acceptance Criteria

1. WHEN the HumanEval_Instruct evaluation on Claude 3.5 Sonnet completes with all 164 problems evaluated, THE Evaluation_Harness SHALL report a Pass_At_K (k=1) score, and the score SHALL be within 5 percentage points of Anthropic's published score of 93.7% (i.e., between 88.7% and 98.7%) to confirm evaluation correctness.
2. WHEN the evaluation completes, THE Evaluation_Harness SHALL output a results summary table to stdout showing the task name (`humaneval_instruct`), metric name (`pass@1`), metric value, and standard error.
3. WHEN the user specifies `--output_path` with a directory or file path, THE Evaluation_Harness SHALL save the full HumanEval_Instruct results as a JSON file containing the `pass@1` score, model configuration, and task metadata.
4. WHEN the user specifies `--log_samples`, THE Evaluation_Harness SHALL save each individual code generation response, input prompt, and per-sample test execution result for all 164 HumanEval problems.
5. IF the reported pass@1 score deviates more than 5 percentage points from the expected 93.7%, THE Evaluation_Harness SHALL still report the actual score without alteration, and the user SHALL investigate potential configuration issues (temperature, prompt format, stop sequences).

### Requirement 4: 安装代码执行评估依赖

**User Story:** 作为开发者，我希望安装 HumanEval 代码执行评估所需的依赖，以便框架能在沙箱中运行生成代码并计算 pass@1 得分。

#### Acceptance Criteria

1. WHEN the user runs `pip install "lm_eval[humaneval]"` or installs the `evaluate` and `code_eval` packages, THE Evaluation_Harness SHALL have access to the Code_Eval module required for executing generated Python code and computing Pass_At_K.
2. IF the Code_Eval module is not importable when starting a HumanEval_Instruct evaluation, THEN THE Evaluation_Harness SHALL raise an error indicating that the code evaluation dependencies are missing and provide installation guidance.
3. WHEN the Code_Eval module executes model-generated code, THE Code_Eval module SHALL execute the code in a restricted environment to prevent dangerous operations from generated code.
4. WHEN the `--tasks humaneval_instruct` task is loaded, THE Evaluation_Harness SHALL verify at initialization that the Code_Eval module is available and the `pass_at_k` metric function is callable.

### Requirement 5: 测量 Bedrock Auto Caching 的成本节省

**User Story:** 作为开发者，我希望在运行 HumanEval 评估时，利用 Bedrock 的自动提示缓存功能（Auto Caching）自动缓存 164 道题共享的系统提示前缀，并通过响应元数据中的缓存 token 分类来量化单次评估运行内的成本节省。

#### Acceptance Criteria

1. WHEN the HumanEval_Instruct evaluation sends 164 requests to AWS_Bedrock with a shared system prompt prefix, THE AWS_Bedrock Auto Caching SHALL automatically detect and cache the repeated prefix after the first request, and apply reduced input token pricing for subsequent requests that read from the cache.
2. WHEN the AWS_Bedrock API returns response metadata containing `cache_creation_input_tokens` and `cache_read_input_tokens` fields, THE Evaluation_Harness SHALL extract and accumulate these values across all 164 HumanEval requests within the evaluation run.
3. WHEN the HumanEval_Instruct evaluation completes, THE Evaluation_Harness SHALL log a cache statistics summary including: total `cache_creation_input_tokens`, total `cache_read_input_tokens`, total uncached input tokens, cache hit ratio (cache_read_input_tokens / total input tokens), and estimated cost savings percentage.
4. WHEN the first HumanEval_Instruct request is sent, THE Evaluation_Harness SHALL expect the response to contain `cache_creation_input_tokens` (cache write) with zero `cache_read_input_tokens`, and for subsequent requests THE Evaluation_Harness SHALL expect `cache_read_input_tokens` to increase as the shared prefix is served from cache.
5. THE Evaluation_Harness SHALL calculate estimated cost savings using the formula: savings = cache_read_input_tokens × (standard_input_price - cached_read_price) / (total_input_tokens × standard_input_price), where standard_input_price and cached_read_price are the per-token pricing tiers for the specified Bedrock model.
6. WHEN the user specifies `--log_samples`, THE Evaluation_Harness SHALL include per-request cache token breakdown (`cache_creation_input_tokens`, `cache_read_input_tokens`, `prompt_tokens`, `completion_tokens`) in the per-sample log if the LiteLLM_Backend returns this metadata from the Bedrock API response.

### Requirement 6: 生成结构化评估报告

**User Story:** 作为开发者，我希望获得结构化的 HumanEval 编程基准评估报告，以便分析模型性能并与其他模型/配置进行对比。

#### Acceptance Criteria

1. WHEN the HumanEval_Instruct evaluation completes, THE Evaluation_Harness SHALL output a results summary to stdout showing task name, metric (pass@1), score value, and standard error.
2. WHEN the user specifies `--output_path`, THE Evaluation_Harness SHALL save a JSON report containing: the `results` dict with pass@1 score, `configs` dict with task and model configuration, `model_args` string identifying the Bedrock model used, and the total number of evaluated samples (164).
3. THE JSON report SHALL include the task version number from the HumanEval_Instruct metadata (version 4.0) to ensure reproducibility.
4. WHEN the user specifies `--limit N` where N is a positive integer, THE Evaluation_Harness SHALL evaluate only the first N HumanEval problems and report pass@1 computed over that subset.
5. WHEN the user specifies `--limit N` where N is a float between 0 and 1 exclusive, THE Evaluation_Harness SHALL evaluate that fraction of the 164 HumanEval problems.

### Requirement 7: 支持快速验证模式

**User Story:** 作为开发者，我希望能够先用少量题目快速验证评估流程是否正常工作，再运行完整的 164 题评估，以节省调试时间和 API 成本。

#### Acceptance Criteria

1. WHEN the user specifies `--limit 10`, THE Evaluation_Harness SHALL evaluate only the first 10 HumanEval_Instruct problems and report pass@1 computed over that subset.
2. WHEN the user runs a limited evaluation (e.g., `--limit 10`) and it completes with a non-zero pass@1 score, THE user SHALL have confidence that the full evaluation pipeline (prompt formatting, code generation, code execution, scoring) is functioning correctly.
3. WHEN the user runs a limited evaluation, THE Evaluation_Harness SHALL produce the same output format (stdout table and optional JSON report) as the full 164-problem evaluation.
4. IF the user specifies `--limit 0`, THEN THE Evaluation_Harness SHALL raise an error indicating that the limit must be a positive integer or a float between 0 and 1 exclusive.

### Requirement 8: 生成 HTML 可视化评估报告

**User Story:** 作为开发者，我希望在 HumanEval 评估完成后获得一份自包含的 HTML 报告，以便在浏览器中直观地查看模型性能、缓存节省效果和逐题结果，方便与团队分享和归档。

#### Acceptance Criteria

1. WHEN the HumanEval_Instruct evaluation completes and the user specifies `--output_path`, THE Evaluation_Harness SHALL generate a self-contained HTML report file (named `report.html`) in the specified output directory, alongside the existing JSON results file.
2. THE HTML report SHALL embed all CSS 样式和 JavaScript 代码在单个 HTML 文件内，不依赖任何外部资源（CDN、外部样式表或脚本文件），确保用户可以在没有网络连接的情况下直接在浏览器中打开并查看完整报告。
3. WHEN the HTML report renders the model performance section, THE report SHALL display: the pass@1 score as百分比数值、评估的总题目数、通过的题目数、失败的题目数，以及与 Anthropic 官方公布基准（93.7%）的对比指示（高于/低于/持平及差值）。
4. WHEN the HTML report renders the cache cost savings section, THE report SHALL display: cache hit ratio（缓存命中率）、estimated savings percentage（预估节省百分比）、total cache_creation_input_tokens、total cache_read_input_tokens、total uncached input tokens，以及一个可视化图表展示 cache hit 随请求序号的变化趋势（cache hit progression chart）。
5. WHEN the HTML report renders the per-problem results section, THE report SHALL display a table listing each HumanEval problem with: problem ID、problem name、pass/fail 状态（使用绿色/红色视觉标识），用户可以快速识别哪些题目通过或失败。
6. WHEN the HTML report renders the evaluation configuration section, THE report SHALL display: Bedrock_Model_ID、generation parameters（temperature、max_gen_toks、stop sequences）、task name and version、num_concurrent 设置、evaluation timestamp，以及总评估耗时。
7. THE HTML report SHALL use inline SVG or HTML5 Canvas 生成 cache hit progression 可视化图表，展示每个请求的 cache_read_input_tokens 占比随请求序号递增的变化趋势，不依赖任何外部图表库。
8. WHEN the user opens the generated HTML report in any modern browser (Chrome, Firefox, Safari, Edge), THE report SHALL render correctly，具有清晰的排版层级、合理的配色方案和响应式布局，确保在不同屏幕尺寸下均可正常阅读。
9. IF the evaluation was run with `--log_samples`, THEN THE HTML report SHALL include a collapsible detail section for each failed problem, showing the generated code, expected output, and actual output to assist debugging.
10. IF cache statistics data is unavailable (e.g., the Bedrock API response did not include cache token metadata), THEN THE HTML report SHALL display the cache cost savings section with a message indicating "缓存数据不可用" and omit the cache progression chart, while still displaying all other sections normally.

### Requirement 9: 配置扫描模式（Configuration Sweep）

**User Story:** 作为开发者，我希望在运行完整 164 题评估之前，先在一个小子集上自动测试多种参数配置组合，找到最优配置后再运行完整评估，以节省 API 成本并获得最佳 pass@1 性能。

#### Acceptance Criteria

1. WHEN the user specifies `--mode sweep` or `--mode tune`, THE Evaluation_Harness SHALL enter configuration sweep mode,在指定子集上运行多种参数配置组合并比较 pass@1 得分。
2. WHEN the configuration sweep mode is active, THE Evaluation_Harness SHALL use `--limit 20` as the default subset size for sweep evaluation, and the user SHALL be able to override this via `--sweep_limit N` parameter.
3. THE Evaluation_Harness SHALL sweep the following parameter combinations:
   - `apply_chat_template`: True vs False
   - `thinking`: None vs "adaptive"（扩展思考模式）
   - `max_gen_toks`: 512 vs 1024 vs 2048
   generating a total of 2 × 2 × 3 = 12 configuration combinations.
4. WHEN each configuration combination is evaluated on the subset, THE Evaluation_Harness SHALL compute the pass@1 score for that configuration and record the evaluation duration and total token consumption.
5. WHEN all configuration combinations have been evaluated, THE Evaluation_Harness SHALL output a comparison table to stdout showing: configuration index, `apply_chat_template` value, `thinking` value, `max_gen_toks` value, pass@1 score, evaluation duration, and total tokens used, sorted by pass@1 score descending.
6. WHEN all configuration combinations have been evaluated, THE Evaluation_Harness SHALL automatically identify the best-performing configuration (highest pass@1 score) and highlight it in the comparison table output.
7. IF multiple configurations achieve the same highest pass@1 score, THEN THE Evaluation_Harness SHALL select the configuration with the lowest total token consumption as the best configuration.
8. WHEN the sweep completes and the best configuration is identified, THE Evaluation_Harness SHALL prompt the user for confirmation to proceed with the full 164-problem evaluation using the winning configuration.
9. WHEN the user confirms to proceed with the full evaluation, THE Evaluation_Harness SHALL automatically invoke the full HumanEval_Instruct evaluation with all 164 problems using the best-performing configuration parameters.
10. WHEN the user declines to proceed with the full evaluation, THE Evaluation_Harness SHALL save the sweep results as a JSON file (`sweep_results.json`) in the output directory and exit gracefully.
11. THE Evaluation_Harness SHALL save the sweep comparison table and results to `{output_path}/sweep_results.json` containing each configuration's parameters, pass@1 score, duration, and token count, regardless of whether the user proceeds with full evaluation.
12. IF the user specifies `--sweep_configs` with a JSON file path, THEN THE Evaluation_Harness SHALL load custom configuration combinations from that file instead of using the default 12 combinations, allowing the user to define arbitrary parameter sweep ranges.
