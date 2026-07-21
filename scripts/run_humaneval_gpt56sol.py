#!/usr/bin/env python3
"""Run HumanEval benchmark on GPT-5.6 Sol via Bedrock Mantle Responses API.

GPT-5.6 Sol only supports the /openai/v1/responses endpoint (not chat/completions),
so we implement a custom evaluation loop using the HumanEval dataset directly.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import boto3
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

os.environ["HF_ALLOW_CODE_EVAL"] = "1"


@dataclass
class EvalConfig:
    model_id: str = "openai.gpt-5.6-sol"
    region: str = "us-east-1"
    max_output_tokens: int = 1024
    num_concurrent: int = 5
    max_retries: int = 3
    output_path: str = "./results_gpt56sol"


def get_humaneval_problems():
    """Load HumanEval problems from the datasets library."""
    from datasets import load_dataset
    ds = load_dataset("openai_humaneval", split="test")
    return list(ds)


def call_gpt56sol(prompt: str, config: EvalConfig) -> dict:
    """Call GPT-5.6 Sol via Bedrock Mantle Responses API with SigV4 auth."""
    session = boto3.Session(region_name=config.region)
    credentials = session.get_credentials().get_frozen_credentials()

    url = f"https://bedrock-mantle.{config.region}.api.aws/openai/v1/responses"
    payload = {
        "model": config.model_id,
        "input": prompt,
        "max_output_tokens": config.max_output_tokens,
        "temperature": 1.0,  # GPT-5.6 Sol default
    }
    body = json.dumps(payload)

    for attempt in range(config.max_retries):
        try:
            request = AWSRequest(
                method="POST", url=url, data=body,
                headers={"Content-Type": "application/json"}
            )
            SigV4Auth(credentials, "bedrock", config.region).add_auth(request)

            response = requests.post(
                url, headers=dict(request.headers), data=body, timeout=120
            )
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                wait = 2 ** attempt
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"  Error {response.status_code}: {response.text[:200]}")
                if attempt < config.max_retries - 1:
                    time.sleep(1)
        except Exception as e:
            print(f"  Exception: {e}")
            if attempt < config.max_retries - 1:
                time.sleep(1)

    return {}


def extract_code(response_data: dict) -> str:
    """Extract generated code from GPT-5.6 Sol response."""
    output = response_data.get("output", [])
    for item in output:
        for content in item.get("content", []):
            text = content.get("text", "")
            if text:
                # Remove markdown code fences if present
                if "```python" in text:
                    text = text.split("```python", 1)[1]
                    if "```" in text:
                        text = text.split("```", 1)[0]
                elif "```" in text:
                    parts = text.split("```")
                    if len(parts) >= 3:
                        text = parts[1]
                        # Remove language identifier on first line
                        if text.startswith("\n"):
                            text = text[1:]
                # Don't strip leading whitespace - preserve indentation
                text = text.rstrip()
                return text
    return ""


def run_test(problem: dict, generated_code: str) -> bool:
    """Run the test cases for a HumanEval problem."""
    import tempfile
    import subprocess

    prompt = problem["prompt"]
    test = problem["test"]
    entry_point = problem["entry_point"]

    # Build the full test program
    full_code = prompt + generated_code + "\n\n" + test + f"\n\ncheck({entry_point})\n"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        f.flush()
        try:
            result = subprocess.run(
                ["python", f.name],
                capture_output=True, text=True, timeout=10
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, Exception):
            return False
        finally:
            os.unlink(f.name)


def evaluate_single(problem: dict, config: EvalConfig) -> dict:
    """Evaluate a single HumanEval problem."""
    task_id = problem["task_id"]
    prompt = problem["prompt"]
    entry_point = problem["entry_point"]

    # Build the instruction prompt
    instruction = (
        f"Complete the following Python function. Write ONLY the function body "
        f"(the implementation after the docstring). Do NOT repeat the function signature, "
        f"imports, or docstring. Do NOT wrap your answer in markdown code fences. "
        f"Use exactly 4 spaces of indentation for the top-level function body.\n\n"
        f"{prompt}"
    )

    response_data = call_gpt56sol(instruction, config)
    generated = extract_code(response_data)

    # If the generated code doesn't start with indentation but should be a function body,
    # add 4 spaces to each line
    if generated and not generated.startswith(" ") and not generated.startswith("\t"):
        lines = generated.split("\n")
        generated = "\n".join("    " + line if line.strip() else line for line in lines)

    # Run tests
    passed = run_test(problem, generated)

    # Extract usage
    usage = response_data.get("usage", {})

    return {
        "task_id": task_id,
        "entry_point": entry_point,
        "passed": passed,
        "generated_code": generated,
        "usage": usage,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", default="./results_gpt56sol")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num_concurrent", type=int, default=5)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    config = EvalConfig(
        output_path=args.output_path,
        num_concurrent=args.num_concurrent,
        region=args.region,
    )

    print(f"🚀 Starting HumanEval evaluation on GPT-5.6 Sol (bedrock-mantle)")
    problems = get_humaneval_problems()

    if args.limit:
        problems = problems[:args.limit]
        print(f"   Limit: {args.limit} problems")
    else:
        print(f"   Limit: all {len(problems)} problems")
    print(f"   Concurrent requests: {config.num_concurrent}")

    start_time = datetime.now(timezone.utc)
    wall_start = time.time()

    # Run evaluations with thread pool
    results = []
    from tqdm import tqdm

    with ThreadPoolExecutor(max_workers=config.num_concurrent) as executor:
        futures = [
            executor.submit(evaluate_single, p, config) for p in problems
        ]
        for f in tqdm(futures, desc="Evaluating"):
            results.append(f.result())

    wall_end = time.time()
    duration = wall_end - wall_start

    # Compute metrics
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pass_at_1 = passed / total if total > 0 else 0

    # Aggregate usage
    total_input_tokens = sum(r["usage"].get("input_tokens", 0) for r in results)
    total_output_tokens = sum(r["usage"].get("output_tokens", 0) for r in results)
    total_cached_tokens = sum(
        r["usage"].get("input_tokens_details", {}).get("cached_tokens", 0)
        for r in results
    )

    print(f"\n📊 Results: pass@1 = {pass_at_1*100:.1f}%")
    print(f"   Passed: {passed}/{total}")
    print(f"   Duration: {duration:.1f} seconds")
    print(f"   Total input tokens: {total_input_tokens:,}")
    print(f"   Total output tokens: {total_output_tokens:,}")

    # Save results
    output_dir = Path(config.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_data = {
        "results": {"pass@1": pass_at_1},
        "cache_statistics": {
            "total_cache_read_tokens": total_cached_tokens,
            "total_cache_write_tokens": 0,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "invocation_count": total,
            "total_all_input_tokens": total_input_tokens,
            "cache_hit_ratio": total_cached_tokens / total_input_tokens if total_input_tokens > 0 else 0,
            "estimated_savings_pct": 0,
            "cost_without_cache": 0,
            "cost_with_cache": 0,
        },
        "config": {
            "model_id": config.model_id,
            "temperature": 1.0,
            "max_gen_toks": config.max_output_tokens,
            "task_name": "humaneval",
            "num_concurrent": config.num_concurrent,
            "timestamp": start_time.isoformat(),
            "duration_seconds": duration,
            "limit": args.limit,
        },
        "total_samples": {"original": 164, "effective": total},
        "per_problem": [
            {"task_id": r["task_id"], "passed": r["passed"]}
            for r in results
        ],
        "timestamp": start_time.isoformat(),
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results_data, f, indent=2)

    # Generate simple HTML report
    failed_problems = [r for r in results if not r["passed"]]
    html = _generate_report_html(
        pass_at_1, total, passed, len(failed_problems),
        total_input_tokens, total_output_tokens, total_cached_tokens,
        duration, config, results
    )
    with open(output_dir / "report.html", "w") as f:
        f.write(html)

    print(f"\n✅ Reports saved:")
    print(f"   JSON: {output_dir}/results.json")
    print(f"   HTML: {output_dir}/report.html")


def _generate_report_html(pass_at_1, total, passed, failed,
                          input_tokens, output_tokens, cached_tokens,
                          duration, config, results):
    rows = ""
    for i, r in enumerate(results, 1):
        status_class = "status-pass" if r["passed"] else "status-fail"
        status_text = "✓ 通过" if r["passed"] else "✗ 失败"
        rows += f'<tr><td>{i}</td><td>{r["task_id"]}</td><td>{r["entry_point"]}</td><td class="{status_class}">{status_text}</td></tr>\n'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>GPT-5.6 Sol HumanEval 评估报告</title>
    <style>
        body {{ font-family: -apple-system, sans-serif; background: #f3f4f6; color: #1f2937; line-height: 1.6; }}
        .header {{ background: linear-gradient(135deg, #1e293b, #334155); color: white; padding: 2rem; text-align: center; }}
        .header h1 {{ font-size: 1.75rem; margin-bottom: 0.5rem; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 1.5rem; }}
        .card {{ background: white; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; padding: 1.5rem; }}
        .card-title {{ font-size: 1.1rem; font-weight: 600; margin-bottom: 1rem; padding-bottom: 0.5rem; border-bottom: 2px solid #e5e7eb; }}
        .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; }}
        .metric-item {{ text-align: center; padding: 1rem; background: #f9fafb; border-radius: 8px; }}
        .metric-value {{ font-size: 2rem; font-weight: 700; }}
        .metric-value.large {{ font-size: 3rem; }}
        .metric-label {{ font-size: 0.8rem; color: #6b7280; text-transform: uppercase; }}
        .metric-value.green {{ color: #10b981; }}
        .metric-value.red {{ color: #ef4444; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
        th {{ background: #f9fafb; padding: 0.75rem 1rem; text-align: left; font-weight: 600; border-bottom: 2px solid #e5e7eb; }}
        td {{ padding: 0.6rem 1rem; border-bottom: 1px solid #f3f4f6; }}
        .status-pass {{ color: #10b981; font-weight: 600; }}
        .status-fail {{ color: #ef4444; font-weight: 600; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>GPT-5.6 Sol HumanEval 评估报告</h1>
        <div style="font-size:0.9rem;opacity:0.8">{config.model_id} | {config.region} | {datetime.now(timezone.utc).isoformat()}</div>
    </div>
    <div class="container">
        <div class="card">
            <div class="card-title">📊 模型性能面板</div>
            <div class="metrics-grid">
                <div class="metric-item"><div class="metric-value large green">{pass_at_1*100:.1f}%</div><div class="metric-label">Pass@1 得分</div></div>
                <div class="metric-item"><div class="metric-value">{total}</div><div class="metric-label">总题目数</div></div>
                <div class="metric-item"><div class="metric-value green">{passed}</div><div class="metric-label">通过</div></div>
                <div class="metric-item"><div class="metric-value red">{failed}</div><div class="metric-label">失败</div></div>
            </div>
        </div>
        <div class="card">
            <div class="card-title">📈 Token 统计</div>
            <div class="metrics-grid">
                <div class="metric-item"><div class="metric-value">{input_tokens:,}</div><div class="metric-label">输入 Tokens</div></div>
                <div class="metric-item"><div class="metric-value">{output_tokens:,}</div><div class="metric-label">输出 Tokens</div></div>
                <div class="metric-item"><div class="metric-value">{cached_tokens:,}</div><div class="metric-label">缓存 Tokens</div></div>
                <div class="metric-item"><div class="metric-value">{duration:.1f}s</div><div class="metric-label">运行时长</div></div>
            </div>
        </div>
        <div class="card">
            <div class="card-title">📋 逐题结果</div>
            <table><thead><tr><th>#</th><th>Problem ID</th><th>Function</th><th>Status</th></tr></thead>
            <tbody>{rows}</tbody></table>
        </div>
    </div>
</body>
</html>"""


if __name__ == "__main__":
    main()
