"""
Test Bedrock prompt caching (auto cache) via Converse API.

This script:
1. Enables prompt caching by adding cachePoint in the system prompt
2. Sends the same request twice to verify cache hit on the second call
3. Checks response usage fields for cache-related tokens:
   - cacheReadInputTokens (or cacheReadInputTokenCount)
   - cacheWriteInputTokens (or cacheWriteInputTokenCount)
"""

import json
import boto3
import time

# --- Configuration ---
REGION = "us-east-1"
# Claude 3.5 Sonnet supports prompt caching on Bedrock
MODEL_ID = "us.anthropic.claude-sonnet-4-6"

# Create Bedrock Runtime client
client = boto3.client("bedrock-runtime", region_name=REGION)

# System prompt - needs to be long enough to trigger caching (minimum ~1024 tokens for Claude)
LONG_SYSTEM_PROMPT = """You are an expert Python developer and code reviewer. 
You have deep expertise in software architecture, design patterns, testing strategies, 
performance optimization, security best practices, and clean code principles.

When reviewing code, you should:
1. Check for correctness and potential bugs
2. Evaluate code structure and organization
3. Look for security vulnerabilities
4. Assess performance implications
5. Verify error handling completeness
6. Check naming conventions and documentation
7. Suggest improvements and alternatives

You follow PEP 8 style guidelines strictly. You understand asyncio, type hints, 
dataclasses, and modern Python idioms thoroughly. You can identify race conditions, 
memory leaks, and other subtle issues that junior developers might miss.

Additional context about the codebase:
- It's a large-scale machine learning evaluation framework
- It supports 100+ LLM providers through various backends
- Tasks are defined as YAML configurations with Python metric functions
- The codebase uses extensive caching for API responses
- Models can be evaluated on multiple tasks simultaneously
- Results are aggregated and reported in standardized formats

Architecture principles:
- Registry pattern for models and tasks
- Abstract base classes define interfaces
- Dependency injection for flexibility
- Async support for high-throughput evaluation
- Comprehensive logging and error tracking

""" + ("This is padding text to ensure the prompt is long enough for caching. " * 50)


def test_prompt_caching():
    """Send two identical requests and check for cache usage in response."""

    # Build system content WITH cachePoint to enable caching
    system = [
        {
            "text": LONG_SYSTEM_PROMPT
        },
        {
            "cachePoint": {
                "type": "default"
            }
        }
    ]

    messages = [
        {
            "role": "user",
            "content": [{"text": "What is 2+2? Reply in one word."}]
        }
    ]

    print("=" * 60)
    print("TEST: Bedrock Prompt Caching (Converse API)")
    print("=" * 60)
    print(f"Model: {MODEL_ID}")
    print(f"Region: {REGION}")
    print()

    # --- First request (should write to cache) ---
    print("-" * 40)
    print("Request 1 (expect cache WRITE):")
    print("-" * 40)

    try:
        response1 = client.converse(
            modelId=MODEL_ID,
            system=system,
            messages=messages,
            inferenceConfig={"maxTokens": 100, "temperature": 0.0}
        )

        print(f"Status: {response1['ResponseMetadata']['HTTPStatusCode']}")
        print(f"\nFull usage field:")
        print(json.dumps(response1.get("usage", {}), indent=2))
        print(f"\nOutput: {response1['output']['message']['content'][0]['text']}")

        # Check for cache fields
        usage1 = response1.get("usage", {})
        print(f"\n--- Cache fields in response 1 ---")
        print(f"  inputTokens: {usage1.get('inputTokens', 'N/A')}")
        print(f"  outputTokens: {usage1.get('outputTokens', 'N/A')}")
        print(f"  cacheReadInputTokens: {usage1.get('cacheReadInputTokens', 'NOT PRESENT')}")
        print(f"  cacheWriteInputTokens: {usage1.get('cacheWriteInputTokens', 'NOT PRESENT')}")
        # Alternative field names (count suffix)
        print(f"  cacheReadInputTokenCount: {usage1.get('cacheReadInputTokenCount', 'NOT PRESENT')}")
        print(f"  cacheWriteInputTokenCount: {usage1.get('cacheWriteInputTokenCount', 'NOT PRESENT')}")

    except Exception as e:
        print(f"ERROR: {e}")
        return

    # Wait a moment before second request
    print("\n... waiting 2 seconds before second request ...\n")
    time.sleep(2)

    # --- Second request (should read from cache) ---
    print("-" * 40)
    print("Request 2 (expect cache READ):")
    print("-" * 40)

    try:
        response2 = client.converse(
            modelId=MODEL_ID,
            system=system,
            messages=messages,
            inferenceConfig={"maxTokens": 100, "temperature": 0.0}
        )

        print(f"Status: {response2['ResponseMetadata']['HTTPStatusCode']}")
        print(f"\nFull usage field:")
        print(json.dumps(response2.get("usage", {}), indent=2))
        print(f"\nOutput: {response2['output']['message']['content'][0]['text']}")

        usage2 = response2.get("usage", {})
        print(f"\n--- Cache fields in response 2 ---")
        print(f"  inputTokens: {usage2.get('inputTokens', 'N/A')}")
        print(f"  outputTokens: {usage2.get('outputTokens', 'N/A')}")
        print(f"  cacheReadInputTokens: {usage2.get('cacheReadInputTokens', 'NOT PRESENT')}")
        print(f"  cacheWriteInputTokens: {usage2.get('cacheWriteInputTokens', 'NOT PRESENT')}")
        print(f"  cacheReadInputTokenCount: {usage2.get('cacheReadInputTokenCount', 'NOT PRESENT')}")
        print(f"  cacheWriteInputTokenCount: {usage2.get('cacheWriteInputTokenCount', 'NOT PRESENT')}")

    except Exception as e:
        print(f"ERROR: {e}")
        return

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    # Dump all keys present in usage for discovery
    all_keys = set(list(usage1.keys()) + list(usage2.keys()))
    print(f"\nAll keys found in usage responses: {sorted(all_keys)}")

    # Check if caching worked
    cache_write = usage1.get("cacheWriteInputTokens") or usage1.get("cacheWriteInputTokenCount")
    cache_read = usage2.get("cacheReadInputTokens") or usage2.get("cacheReadInputTokenCount")

    if cache_write:
        print(f"\n✅ Cache WRITE detected in request 1: {cache_write} tokens written")
    else:
        print("\n❌ No cache write detected in request 1")

    if cache_read:
        print(f"✅ Cache READ detected in request 2: {cache_read} tokens read from cache")
    else:
        print("❌ No cache read detected in request 2")


if __name__ == "__main__":
    test_prompt_caching()
