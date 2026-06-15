# Design Document

## Overview

This design describes how to evaluate Claude Opus 4.8 on AWS Bedrock against the **GPQA Diamond** benchmark using the lm-evaluation-harness framework. GPQA Diamond (`gpqa_diamond_generative_n_shot`) is a graduate-level science Q&A benchmark containing 198 expert-crafted multiple-choice questions across biology, chemistry, and physics. Claude Opus 4.8 is known to achieve approximately **93.6% exact_match** on this benchmark.

No new model backend is required — the existing `LiteLLMChatCompletion` class (`lm_eval/models/litellm_llms.py`) already supports Bedrock routing via the LiteLLM SDK's `bedrock/` prefix convention.

### GPQA Diamond Evaluation Flow

```mermaid
sequenceDiagram
    participant CLI as lm_eval CLI
    participant Eval as Evaluator
    participant Task as GPQA Diamond Task
    participant Model as LiteLLMChatCompletion
    participant LiteLLM as LiteLLM SDK
    participant Bedrock as AWS Bedrock (Claude Opus 4.8)

    CLI->>Eval: --tasks gpqa_diamond_generative_n_shot
    Eval->>Task: Load task config + dataset (198 questions)
    Task->>Task: process_docs(): shuffle choices, assign answer letter
    Task->>Eval: Return 198 Instance requests (generate_until)
    loop For each question (or concurrent batch)
        Eval->>Model: generate_until(prompt, stop=[</s>, Question:, <|im_end|>])
        Model->>LiteLLM: litellm.completion(model=bedrock/anthropic.claude-opus-4-8)
        LiteLLM->>Bedrock: Invoke model via boto3
        Bedrock-->>LiteLLM: Generated response
        LiteLLM-->>Model: OpenAI-format response
        Model-->>Eval: Extracted text answer
    end
    Eval->>Task: Apply filters (strict-match, flexible-extract)
    Task->>Task: Score: exact_match(predicted, gold_answer)
    Task-->>Eval: Aggregated results (~93.6%)
    Eval-->>CLI: Print results table + save JSON
```

### Design Rationale

The key decision is to **leverage the existing LiteLLM backend** rather than building a dedicated Bedrock model class. This is appropriate because:

- LiteLLM already handles Bedrock authentication, request formatting, and response parsing
- The `bedrock/` prefix convention is a LiteLLM standard that maps cleanly to Bedrock model IDs
- The `TemplateAPI` base class already provides retry logic, concurrency control, and caching
- GPQA Diamond is a `generate_until` task — fully compatible with chat-completion APIs (no logprobs needed)

### Sample CLI Invocation for GPQA Diamond

```bash
lm_eval --model litellm \
    --model_args model=bedrock/anthropic.claude-opus-4-8,num_concurrent=4,max_retries=5,max_gen_toks=256,temperature=0 \
    --tasks gpqa_diamond_generative_n_shot \
    --num_fewshot 0 \
    --apply_chat_template \
    --output_path ./results/claude-opus-4-8-gpqa-diamond \
    --log_samples
```

## Architecture

```mermaid
graph TD
    A[CLI: lm_eval --model litellm --tasks gpqa_diamond_generative_n_shot] --> B[LiteLLMChatCompletion]
    B --> C[TemplateAPI.generate_until]
    C --> D{Concurrent?}
    D -->|No| E[model_call + retry]
    D -->|Yes| F[get_batched_requests]
    F --> G[amodel_call + semaphore + retry]
    E --> H[litellm.completion]
    G --> I[litellm.acompletion]
    H --> J[LiteLLM SDK]
    I --> J
    J --> K[AWS Bedrock via boto3]
    K --> L[anthropic.claude-opus-4-8]

    subgraph "GPQA Diamond Task Pipeline"
        M[Load dataset: gpqa_diamond 198 Qs] --> N[process_docs: shuffle choices]
        N --> O[doc_to_text: format prompt with choices A-D]
        O --> P[generate_until with stop sequences]
        P --> Q[Filter: strict-match regex]
        P --> R[Filter: flexible-extract regex]
        Q --> S[exact_match scoring]
        R --> S
    end

    subgraph "AWS Authentication"
        T[~/.aws/credentials default profile]
        U[AWS_REGION_NAME env var]
        T --> J
        U --> J
    end
```

### Class Hierarchy

```mermaid
classDiagram
    class LM {
        +generate_until(requests)
        +loglikelihood(requests)
        +loglikelihood_rolling(requests)
    }
    class TemplateAPI {
        +model: str
        +_concurrent: int
        +max_retries: int
        +_max_gen_toks: int
        +_seed: int
        +timeout: int
        +generate_until(requests)
        +model_call(messages, generate, gen_kwargs)
        +amodel_call(session, sem, messages, generate, gen_kwargs)
        +get_batched_requests(requests, cache_keys, generate)
    }
    class LocalCompletionsAPI {
        +_create_payload(messages, generate, gen_kwargs, seed, eos)
        +parse_generations(outputs)
        +parse_logprobs(outputs, tokens, ctxlens)
    }
    class LocalChatCompletion {
        +_create_payload(messages, generate, gen_kwargs, seed, eos)
        +parse_generations(outputs)
        +tok_encode(string)
        +loglikelihood(requests) raises NotImplementedError
    }
    class LiteLLMChatCompletion {
        +_litellm: module
        +model_call(messages, generate, gen_kwargs)
        +amodel_call(session, sem, messages, generate, gen_kwargs)
        +loglikelihood(requests) raises NotImplementedError
        +loglikelihood_rolling(requests) raises NotImplementedError
    }

    LM <|-- TemplateAPI
    TemplateAPI <|-- LocalCompletionsAPI
    LocalCompletionsAPI <|-- LocalChatCompletion
    LocalChatCompletion <|-- LiteLLMChatCompletion
```

### Request Flow for GPQA Diamond Generate Until

1. Evaluator loads `gpqa_diamond_generative_n_shot` task (includes `_gpqa_generative_n_shot_yaml` base config)
2. `process_docs()` shuffles choices for each of the 198 questions, assigns correct answer letter `(A)`–`(D)`
3. `doc_to_text` formats each question as: `"Question: {question}\nChoices:\n(A) {c1}\n(B) {c2}\n(C) {c3}\n(D) {c4}\nAnswer:"`
4. Evaluator calls `generate_until(requests)` on `TemplateAPI`
5. Requests are collated and grouped by `gen_kwargs` (stop sequences: `["</s>", "Question:", "<|im_end|>"]`, temperature: 0.0)
6. If `num_concurrent <= 1`: sequential calls via `model_call()` with tenacity retry
7. If `num_concurrent > 1`: async calls via `get_batched_requests()` → `amodel_call()` with asyncio semaphore
8. `LiteLLMChatCompletion.model_call()` calls `litellm.completion(**payload)`
9. LiteLLM SDK routes based on the `bedrock/` prefix to AWS Bedrock using default boto3 credentials
10. Response is parsed; text is passed through answer extraction filters

### GPQA Diamond Answer Extraction Filters

Two filter pipelines extract the answer letter from model output:

**Filter 1: `strict-match`**
- Regex: `(?<=The answer is )(.*)(?=.)`
- Expects model to say "The answer is (X)."
- Takes first match
- Best precision when model follows instruction format

**Filter 2: `flexible-extract`**
- Multi-choice regex: `(\([A-Z]\))`
- Selects last group match (`group_select: -1`)
- Case-insensitive, ignores punctuation
- Catches answers like "I think it's (B)" or "(C) is correct"

Both filters feed into `exact_match` scoring (case-insensitive, ignoring punctuation) against the gold answer.

## Components and Interfaces

### LiteLLMChatCompletion (existing — no modifications needed)

**File:** `lm_eval/models/litellm_llms.py`

The class is already fully functional for Bedrock. The `bedrock/` prefix in the model name is all that's needed to route requests to AWS Bedrock.

**Key interfaces:**

| Method | Purpose |
|--------|---------|
| `__init__(**kwargs)` | Imports litellm, delegates to `LocalChatCompletion.__init__`, sets `drop_params = True` |
| `model_call(messages, generate, gen_kwargs)` | Builds payload via `_create_payload`, calls `litellm.completion()` |
| `amodel_call(session, sem, messages, generate, gen_kwargs)` | Async variant using `litellm.acompletion()` with semaphore |
| `loglikelihood(requests)` | Raises `NotImplementedError` with guidance message |
| `loglikelihood_rolling(requests)` | Raises `NotImplementedError` with guidance message |

### TemplateAPI (existing — provides retry and concurrency)

**File:** `lm_eval/models/api_models.py`

Provides the infrastructure for:
- **Retry logic**: tenacity with exponential backoff (min=1s, max=10s), configurable `max_retries` (default 3)
- **Concurrency**: asyncio semaphore with `num_concurrent` limit, `TCPConnector` with matching connection limit
- **Result caching**: via `CacheHook` for partial results

### GPQA Diamond Task Configuration

**Files:**
- `lm_eval/tasks/gpqa/generative/gpqa_diamond_generative_n_shot.yaml` — task entry point
- `lm_eval/tasks/gpqa/generative/_gpqa_generative_n_shot_yaml` — shared base config
- `lm_eval/tasks/gpqa/generative/utils.py` — `process_docs()` answer shuffling

**Task parameters:**

| Parameter | Value |
|-----------|-------|
| `dataset_path` | `Idavidrein/gpqa` |
| `dataset_name` | `gpqa_diamond` |
| `output_type` | `generate_until` |
| `training_split` / `validation_split` | `train` (HF dataset only has train split) |
| `generation_kwargs.temperature` | `0.0` |
| `generation_kwargs.until` | `["</s>", "Question:", "<|im_end|>"]` |
| `metric_list` | `exact_match` (mean, higher_is_better, ignore_case, ignore_punctuation) |
| `version` | `2.2` |

### CLI Invocation Interface

```bash
lm_eval --model litellm \
    --model_args model=bedrock/anthropic.claude-opus-4-8,num_concurrent=4,max_retries=5,temperature=0,max_gen_toks=256 \
    --tasks gpqa_diamond_generative_n_shot \
    --num_fewshot 0 \
    --apply_chat_template \
    --output_path ./results/claude-opus-4-8-gpqa-diamond \
    --log_samples
```

**`--model_args` parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | required | `bedrock/anthropic.claude-opus-4-8` |
| `num_concurrent` | int | 1 | Max concurrent API requests to Bedrock |
| `max_retries` | int | 3 | Retry attempts on throttling/failure |
| `max_gen_toks` | int | 256 | Max tokens to generate (sufficient for GPQA single-letter answer + reasoning) |
| `temperature` | float | 0 | Sampling temperature (0 for deterministic) |
| `seed` | int | 1234 | Random seed for reproducibility |
| `timeout` | int | 300 | Request timeout in seconds |
| `batch_size` | int | 1 | Batch size (forced to 1 for chat completions) |

### AWS Authentication Flow (handled by LiteLLM SDK + boto3)

LiteLLM delegates Bedrock authentication entirely to boto3's credential resolution chain:

1. Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`)
2. Shared credentials file (`~/.aws/credentials`) — the default profile
3. AWS config file (`~/.aws/config`)
4. IAM role (for EC2/ECS/Lambda execution environments)

Region resolution:
1. `AWS_REGION_NAME` environment variable (highest priority)
2. `AWS_DEFAULT_REGION` environment variable
3. `~/.aws/config` default profile region

## Data Models

### GPQA Diamond Question (after `process_docs`)

```python
{
    "Question": "In a Diels-Alder reaction between cyclopentadiene and maleic anhydride...",
    "choice1": "endo-norbornene-5,6-dicarboxylic anhydride",
    "choice2": "exo-norbornene-5,6-dicarboxylic anhydride",
    "choice3": "bicyclo[2.2.1]hept-2-ene",
    "choice4": "a mixture of endo and exo products in equal amounts",
    "choices": ["endo-norbornene...", "exo-norbornene...", "bicyclo...", "a mixture..."],
    "answer": "(A)"
}
```

### GPQA Diamond Prompt (doc_to_text output)

```
Question: In a Diels-Alder reaction between cyclopentadiene and maleic anhydride...
Choices:
(A) endo-norbornene-5,6-dicarboxylic anhydride
(B) exo-norbornene-5,6-dicarboxylic anhydride
(C) bicyclo[2.2.1]hept-2-ene
(D) a mixture of endo and exo products in equal amounts
Answer:
```

### Request Payload (sent to litellm.completion)

```python
{
    "messages": [
        {"role": "user", "content": "Here are some example questions from experts...\n\nQuestion: In a Diels-Alder...\nChoices:\n(A) ...\n(B) ...\n(C) ...\n(D) ...\nAnswer:"}
    ],
    "model": "bedrock/anthropic.claude-opus-4-8",
    "max_tokens": 256,
    "temperature": 0,
    "stop": ["</s>", "Question:", "<|im_end|>"],
    "seed": 1234
}
```

### Response (from litellm.completion, OpenAI-compatible format)

```python
{
    "id": "chatcmpl-xxx",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": " The answer is (A)."},
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": 340,
        "completion_tokens": 8,
        "total_tokens": 348
    }
}
```

### Sample Expected Results Fixture (Claude Opus 4.8 on GPQA Diamond ~93.6%)

This fixture represents the expected JSON output when Claude Opus 4.8 completes the full GPQA Diamond benchmark. It can be used as a reference for integration test validation.

```json
{
    "results": {
        "gpqa_diamond_generative_n_shot": {
            "exact_match,strict-match": 0.9363,
            "exact_match_stderr,strict-match": 0.0174,
            "exact_match,flexible-extract": 0.9363,
            "exact_match_stderr,flexible-extract": 0.0174,
            "alias": "gpqa_diamond_generative_n_shot"
        }
    },
    "group_subtasks": {
        "gpqa": ["gpqa_diamond_generative_n_shot"]
    },
    "configs": {
        "gpqa_diamond_generative_n_shot": {
            "task": "gpqa_diamond_generative_n_shot",
            "dataset_path": "Idavidrein/gpqa",
            "dataset_name": "gpqa_diamond",
            "training_split": "train",
            "validation_split": "train",
            "test_split": null,
            "num_fewshot": 0,
            "output_type": "generate_until",
            "generation_kwargs": {
                "until": ["</s>", "Question:", "<|im_end|>"],
                "temperature": 0.0
            },
            "metric_list": [
                {
                    "metric": "exact_match",
                    "aggregation": "mean",
                    "higher_is_better": true,
                    "ignore_case": true,
                    "ignore_punctuation": true
                }
            ],
            "metadata": {
                "version": 2.2
            }
        }
    },
    "versions": {
        "gpqa_diamond_generative_n_shot": 2.2
    },
    "n-shot": {
        "gpqa_diamond_generative_n_shot": 0
    },
    "higher_is_better": {
        "gpqa_diamond_generative_n_shot": {
            "exact_match": true
        }
    },
    "n-samples": {
        "gpqa_diamond_generative_n_shot": 198
    },
    "model_args": "model=bedrock/anthropic.claude-opus-4-8,num_concurrent=4,max_retries=5,max_gen_toks=256,temperature=0",
    "model_name": "bedrock/anthropic.claude-opus-4-8",
    "date": 1750000000.0,
    "hash": "abc123def456"
}
```

**Key performance expectations:**
- `exact_match,strict-match`: ~0.936 (185/198 correct via "The answer is (X)" format)
- `exact_match,flexible-extract`: ~0.936 (same or slightly higher due to fallback regex)
- `exact_match_stderr`: ~0.0174 (standard error for binomial proportion: sqrt(0.936 × 0.064 / 198))
- Total samples: 198

### Task Compatibility

| Task Type | Compatible | Reason |
|-----------|-----------|--------|
| `generate_until` | Yes | GPQA Diamond uses this; no logprobs needed |
| `loglikelihood` | No | Claude/Bedrock does not expose token logprobs |
| `loglikelihood_rolling` | No | Same limitation as loglikelihood |

