# Implementation Plan: Claude Bedrock Evaluation

## Overview

This implementation plan covers verifying the existing LiteLLM backend works correctly for AWS Bedrock Claude models, expanding the test suite with unit tests, property-based tests, and integration tests, and creating documentation and run scripts for users. No new model code is needed — the existing `LiteLLMChatCompletion` class already supports Bedrock via the `bedrock/` prefix convention.

## Tasks

- [ ] 1. Expand unit tests for Bedrock-specific behavior
  - [ ] 1.1 Add Bedrock model initialization and configuration tests
    - Add test cases to `tests/models/test_litellm.py` that verify:
      - Initializing with `model="bedrock/anthropic.claude-opus-4-8"` stores the model string correctly
      - `drop_params` is set to `True` after initialization
      - Default `_concurrent` is 1 (sequential mode)
      - Default `_max_gen_toks` is 256
      - Default `_seed` is 1234
    - _Requirements: 3.1, 3.3, 3.4, 6.2_

  - [ ] 1.2 Add payload construction tests for Bedrock model IDs
    - Add test cases verifying `_create_payload` produces correct payload when model has `bedrock/` prefix
    - Test that generation kwargs (max_tokens, temperature, stop sequences) are properly passed through
    - Test that `until` kwarg is mapped to `stop` in the payload
    - Test that stop sequences are truncated to max 4 entries
    - _Requirements: 3.2, 3.3, 3.4_

  - [ ] 1.3 Add error handling tests
    - Test that `model_call` re-raises exceptions from `litellm.completion`
    - Test that `loglikelihood()` raises `NotImplementedError` with descriptive message
    - Test that `loglikelihood_rolling()` raises `NotImplementedError` with descriptive message
    - _Requirements: 4.2, 2.3_

  - [ ]* 1.4 Write property test for payload construction (Property 1)
    - **Property 1: Payload construction preserves generation parameters**
    - Use `hypothesis` to generate random valid gen_kwargs (max_tokens as positive int, temperature as float in [0,2], list of stop sequences, seed)
    - Verify `_create_payload` output contains all specified parameters without loss or incorrect transformation
    - Run with `@settings(max_examples=100)`
    - **Validates: Requirements 3.2, 3.3, 3.4**

  - [ ]* 1.5 Write property test for parse_generations (Property 2)
    - **Property 2: Parse generations extracts choices in index order**
    - Use `hypothesis` to generate valid OpenAI-format responses with N choices (1-5), each with index and message content
    - Verify `parse_generations` returns exactly N strings in index order
    - Run with `@settings(max_examples=100)`
    - **Validates: Requirements 5.1**

  - [ ]* 1.6 Write property test for non-positive num_concurrent (Property 3)
    - **Property 3: Non-positive num_concurrent defaults to sequential mode**
    - Use `hypothesis` to generate integers ≤ 1 as `num_concurrent`
    - Verify `_concurrent` is set to that value and the model would execute sequentially
    - Run with `@settings(max_examples=100)`
    - **Validates: Requirements 6.2, 6.5**

- [ ] 2. Checkpoint - Ensure all unit and property tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 3. Create integration test suite
  - [ ] 3.1 Create integration test file with Bedrock end-to-end test
    - Create `tests/models/test_litellm_bedrock_integration.py`
    - Mark all tests with `@pytest.mark.integration` so they are excluded from CI by default
    - Write `test_bedrock_end_to_end`: runs a minimal evaluation with `gsm8k --limit 5` against a real Bedrock Claude model
    - Verify results dict contains expected keys (`results`, `configs`, `versions`)
    - _Requirements: 2.1, 4.1, 5.1_

  - [ ] 3.2 Add integration tests for output and region configuration
    - Write `test_output_path_json`: verify results are saved to a specified output path as JSON
    - Write `test_region_from_env`: verify `AWS_REGION_NAME` env var overrides profile region
    - Write `test_invalid_credentials`: verify appropriate error with bad/missing AWS credentials
    - _Requirements: 5.2, 2.4, 2.3_

- [ ] 4. Create documentation and run scripts
  - [ ] 4.1 Create a Bedrock evaluation guide document
    - Create `docs/bedrock_claude_eval_guide.md`
    - Document prerequisites (AWS account, Bedrock model access, default profile setup)
    - Document installation steps (`pip install "lm_eval[litellm]"`)
    - Document CLI invocation examples for different Claude models and benchmarks
    - Document supported `--model_args` parameters with descriptions and defaults
    - Document compatible benchmarks (generate_until only) and explain logprobs limitation
    - Document concurrency tuning and retry configuration
    - _Requirements: 1.1, 1.2, 2.1, 2.2, 3.1, 3.2, 4.1, 4.2, 6.1_

  - [ ] 4.2 Create example run scripts
    - Create `scripts/run_bedrock_claude_eval.sh` with example invocations:
      - Basic single-task run (gsm8k)
      - Multi-task run (gsm8k, ifeval, gpqa)
      - Concurrent run with `num_concurrent=4`
      - Run with custom output path and `--log_samples`
    - Include comments explaining each parameter
    - Include a prerequisites check (aws sts get-caller-identity)
    - _Requirements: 2.1, 4.1, 5.2, 5.7, 6.1_

- [ ] 5. Wire integration: verify full pipeline with a conftest marker
  - [ ] 5.1 Add pytest marker registration and conftest for integration tests
    - Update `tests/conftest.py` to register the `integration` marker
    - Add a CLI option `--run-integration` to opt in to integration tests
    - Ensure integration tests are skipped by default without the flag
    - _Requirements: 2.1, 4.1_

  - [ ]* 5.2 Write a smoke test verifying LiteLLM model registration
    - Verify `litellm` is in the model registry (`lm_eval.api.registry`)
    - Verify instantiation with a `bedrock/` prefixed model name succeeds (mocked litellm)
    - _Requirements: 1.3, 3.1_

- [ ] 6. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- Integration tests require real AWS credentials and Bedrock model access — they are excluded from CI
- The existing `tests/models/test_litellm.py` already has foundational tests; new tests extend coverage for Bedrock-specific scenarios
- Python is the implementation language (matching the existing codebase and design document)

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3"] },
    { "id": 1, "tasks": ["1.4", "1.5", "1.6"] },
    { "id": 2, "tasks": ["3.1", "4.1", "5.1"] },
    { "id": 3, "tasks": ["3.2", "4.2", "5.2"] }
  ]
}
```
