# Requirements Document

## Introduction

This feature enables users to evaluate the Claude Opus 4.8 model hosted on AWS Bedrock against the GPQA Diamond benchmark using the lm-evaluation-harness framework. GPQA Diamond is a graduate-level science Q&A benchmark containing 198 expert-crafted questions across biology, chemistry, and physics. The integration leverages the existing LiteLLM model backend (`litellm`) which already supports AWS Bedrock as a provider. The user authenticates via their default AWS profile and runs the GPQA Diamond benchmark (a `generate_until` task compatible with chat-completion models). Claude Opus 4.8 is known to score approximately 93.6% on this benchmark.

## Glossary

- **Evaluation_Harness**: The EleutherAI lm-evaluation-harness framework that provides a unified interface for evaluating language models on standardized benchmarks.
- **LiteLLM_Backend**: The model backend (`litellm`) within the Evaluation_Harness that routes requests to 100+ LLM providers, including AWS Bedrock, via the LiteLLM SDK.
- **AWS_Bedrock**: Amazon's managed service that provides access to foundation models (including Claude) via API, authenticated through AWS credentials.
- **Default_AWS_Profile**: The AWS credentials and configuration stored in `~/.aws/credentials` and `~/.aws/config` under the `[default]` profile, used automatically by the AWS SDK.
- **GPQA_Diamond**: The "Graduate-Level Google-Proof Q&A" Diamond subset benchmark (`gpqa_diamond_generative_n_shot`), containing 198 expert-crafted multiple-choice questions in biology, chemistry, and physics, using the `generate_until` output type.
- **Bedrock_Model_ID**: The model identifier used by AWS Bedrock to route requests to Claude Opus 4.8: `anthropic.claude-opus-4-8` (with LiteLLM prefix: `bedrock/anthropic.claude-opus-4-8`).
- **Generate_Until_Task**: A benchmark task type where the model generates text until a stop condition is met, scored without requiring logprobs. GPQA Diamond uses this output type.

## Requirements

### Requirement 1: Install LiteLLM Backend Dependencies

**User Story:** As a developer, I want to install the necessary dependencies for the LiteLLM backend, so that I can use it to route GPQA Diamond evaluation requests to AWS Bedrock.

#### Acceptance Criteria

1. WHEN the user runs `pip install "lm_eval[litellm]"`, THE Evaluation_Harness SHALL install the LiteLLM SDK (litellm>=1.60,<1.85) and its required dependencies (aiohttp, requests, tenacity, tqdm) without raising any installation errors.
2. IF the `litellm` Python package is not importable and the user attempts to instantiate a model with `--model litellm`, THEN THE Evaluation_Harness SHALL raise a ModuleNotFoundError with an error message indicating that the user should install via `pip install "lm_eval[litellm]"`.
3. WHEN the `lm_eval[litellm]` extra is installed, THE Evaluation_Harness SHALL allow importing and instantiating the `litellm` model type without raising any ImportError or ModuleNotFoundError.

### Requirement 2: Authenticate with AWS Bedrock via Default Profile

**User Story:** As a developer, I want the evaluation harness to authenticate with AWS Bedrock using my default AWS profile, so that I do not need to manage additional API keys for the GPQA Diamond evaluation.

#### Acceptance Criteria

1. WHEN the user has valid AWS credentials configured in the Default_AWS_Profile, THE LiteLLM_Backend SHALL use those credentials to authenticate requests to AWS_Bedrock without requiring additional environment variables.
2. WHEN the user specifies the Bedrock_Model_ID using the `bedrock/` prefix (`bedrock/anthropic.claude-opus-4-8`), THE LiteLLM_Backend SHALL route the request to the AWS_Bedrock service in the region configured in the Default_AWS_Profile.
3. IF the Default_AWS_Profile credentials are missing, invalid, or expired, THEN THE LiteLLM_Backend SHALL return an error message indicating that AWS credential authentication failed and referencing the Default_AWS_Profile as the credential source.
4. WHERE the user sets the `AWS_REGION_NAME` environment variable, THE LiteLLM_Backend SHALL use the `AWS_REGION_NAME` value as the target AWS region, taking precedence over the region configured in the Default_AWS_Profile.
5. IF no AWS region is configured in either the Default_AWS_Profile or the `AWS_REGION_NAME` environment variable, THEN THE LiteLLM_Backend SHALL return an error message indicating that no AWS region could be resolved.

### Requirement 3: Configure Claude Opus 4.8 for GPQA Diamond Evaluation

**User Story:** As a developer, I want to configure Claude Opus 4.8 on Bedrock for the GPQA Diamond benchmark, so that I can evaluate the model under standardized conditions.

#### Acceptance Criteria

1. WHEN the user specifies `--model litellm` with `--model_args model=bedrock/anthropic.claude-opus-4-8`, THE Evaluation_Harness SHALL initialize the LiteLLM_Backend targeting Claude Opus 4.8 on AWS_Bedrock.
2. WHEN the user specifies `--model_args` with supported generation parameters (max_gen_toks, temperature, seed, num_concurrent, max_retries, timeout), THE Evaluation_Harness SHALL pass those parameters to the LiteLLM_Backend for request configuration.
3. THE Evaluation_Harness SHALL default to temperature=0 for deterministic GPQA Diamond evaluation results.
4. THE Evaluation_Harness SHALL default to max_gen_toks=256 when the user does not specify a maximum generation token count, which is sufficient for GPQA Diamond single-letter answers.
5. IF the Bedrock_Model_ID `anthropic.claude-opus-4-8` is not available in the user's AWS account or region, THEN THE LiteLLM_Backend SHALL return an error indicating that model access is not enabled for the requested model identifier.
6. WHEN the user specifies `--tasks gpqa_diamond_generative_n_shot`, THE Evaluation_Harness SHALL load the GPQA Diamond task configuration from `lm_eval/tasks/gpqa/generative/` and execute the evaluation using the `generate_until` output type.

### Requirement 4: Run GPQA Diamond Benchmark Evaluation

**User Story:** As a developer, I want to run the GPQA Diamond benchmark against Claude Opus 4.8 on Bedrock, so that I can measure the model's graduate-level science reasoning performance.

#### Acceptance Criteria

1. WHEN the user invokes the evaluation with `--tasks gpqa_diamond_generative_n_shot`, THE Evaluation_Harness SHALL evaluate all 198 GPQA Diamond questions unless the user specifies a `--limit` flag.
2. WHEN the GPQA Diamond evaluation completes, THE Evaluation_Harness SHALL compute the `exact_match` metric using both the `strict-match` filter (regex pattern matching "The answer is (X)") and the `flexible-extract` filter (multi-choice regex extraction).
3. WHEN the user specifies `--num_fewshot N` where N is a non-negative integer, THE Evaluation_Harness SHALL prepend N few-shot examples to each GPQA Diamond evaluation prompt using the task's configured training split.
4. WHEN the user specifies `--limit N` where N is a positive integer, THE Evaluation_Harness SHALL evaluate only the first N examples from the GPQA Diamond dataset, and WHEN N is a float between 0 and 1 exclusive, THE Evaluation_Harness SHALL evaluate that fraction of the 198 questions.
5. WHEN the GPQA Diamond task executes, THE Evaluation_Harness SHALL use the generation stop sequences `</s>`, `Question:`, and `<|im_end|>` as defined in the task configuration, with temperature=0.0.
6. IF an API request to AWS_Bedrock fails due to throttling during GPQA Diamond evaluation, THEN THE LiteLLM_Backend SHALL retry the request with exponential backoff (minimum 1 second, maximum 10 seconds between attempts) up to 3 retries by default, configurable via the `max_retries` model argument.
7. IF all retry attempts for an API request are exhausted, THEN THE LiteLLM_Backend SHALL raise an error indicating the request failed after the maximum number of retries.

### Requirement 5: Produce Structured Evaluation Results

**User Story:** As a developer, I want structured output from the GPQA Diamond evaluation, so that I can analyze and compare Claude Opus 4.8's performance against expected benchmarks.

#### Acceptance Criteria

1. WHEN the GPQA Diamond evaluation completes, THE Evaluation_Harness SHALL output a results summary table to stdout showing the task name (`gpqa_diamond_generative_n_shot`), filter name, n-shot count, metric name (`exact_match`), metric value, and standard error.
2. WHEN the user specifies `--output_path` with a directory path, THE Evaluation_Harness SHALL save the full GPQA Diamond evaluation results as a JSON file within that directory, and WHEN the user specifies `--output_path` with a `.json` file path, THE Evaluation_Harness SHALL save the results directly to that file.
3. THE Evaluation_Harness SHALL include in the JSON output: the `results` dict with exact_match scores per filter, `configs` dict with task configuration, `versions` dict with task version number, and `model_args` string identifying the Bedrock model used.
4. WHEN the user specifies `--log_samples`, THE Evaluation_Harness SHALL save individual model responses, input prompts, and per-sample metrics for all 198 GPQA Diamond questions (or the limited subset) to the output path in addition to the aggregated results.
5. THE JSON results output SHALL include the `exact_match,strict-match` and `exact_match,flexible-extract` metric keys under the `gpqa_diamond_generative_n_shot` results entry.

### Requirement 6: Support Concurrent Request Configuration for GPQA Evaluation

**User Story:** As a developer, I want to configure the number of concurrent API requests for the GPQA Diamond evaluation, so that I can balance evaluation speed against Bedrock rate limits when evaluating all 198 questions.

#### Acceptance Criteria

1. WHEN the user specifies `--model_args num_concurrent=N` where N is an integer greater than or equal to 1, THE LiteLLM_Backend SHALL send up to N GPQA Diamond evaluation requests concurrently to AWS_Bedrock using an asyncio semaphore to limit in-flight requests.
2. IF num_concurrent is not specified in `--model_args`, THEN THE LiteLLM_Backend SHALL default to 1 concurrent request, sending GPQA Diamond requests sequentially.
3. IF a concurrent request to AWS_Bedrock receives a throttling response during GPQA Diamond evaluation, THEN THE LiteLLM_Backend SHALL retry the request using exponential backoff (starting at 1 second, up to a maximum of 10 seconds between attempts) for up to 3 retry attempts before reporting the individual request as failed.
4. IF all retry attempts for a throttled request are exhausted, THEN THE LiteLLM_Backend SHALL fail the evaluation run and report an error indicating the request could not be completed after the maximum retries.
5. IF the user specifies a num_concurrent value that is not a positive integer, THEN THE LiteLLM_Backend SHALL treat the value as 1 and disable concurrency.
