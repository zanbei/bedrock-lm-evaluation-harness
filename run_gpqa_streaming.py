"""Run GPQA Diamond evaluation with Claude Opus 4.8 + extended thinking,
printing intermediate metrics every 10 questions."""

import asyncio
import copy
import json
import os
import re
import sys
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import litellm

# ─── Configuration ───────────────────────────────────────────────────────────
MODEL = "bedrock/us.anthropic.claude-opus-4-8"
NUM_CONCURRENT = 5
MAX_RETRIES = 5
MAX_GEN_TOKS = 16000
REPORT_EVERY = 10
OUTPUT_DIR = "./results/claude_opus_4_8_gpqa_diamond_thinking"
# ─────────────────────────────────────────────────────────────────────────────

litellm.drop_params = True


def load_gpqa_diamond():
    """Load and process the GPQA Diamond dataset."""
    import random

    import datasets

    random.seed(0)

    ds = datasets.load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")

    def preprocess(text):
        if text is None:
            return " "
        text = text.strip()
        text = text.replace(" [title]", ". ")
        text = text.replace("  ", " ")
        return text

    processed = []
    for doc in ds:
        choices = [
            preprocess(doc["Incorrect Answer 1"]),
            preprocess(doc["Incorrect Answer 2"]),
            preprocess(doc["Incorrect Answer 3"]),
            preprocess(doc["Correct Answer"]),
        ]
        random.shuffle(choices)
        correct_answer_index = choices.index(preprocess(doc["Correct Answer"]))
        correct_letter = f"({chr(65 + correct_answer_index)})"

        question_text = doc["Question"]
        prompt = (
            f"What is the correct answer to this question:{question_text}\n"
            f"Choices:\n"
            f"(A) {choices[0]}\n"
            f"(B) {choices[1]}\n"
            f"(C) {choices[2]}\n"
            f"(D) {choices[3]}\n"
            f"Answer:"
        )
        processed.append({
            "prompt": prompt,
            "correct_answer": correct_letter,
            "question": question_text[:80] + "...",
        })

    return processed


def extract_answer_flexible(response_text):
    """Extract answer using flexible regex (multi_choice_regex pattern)."""
    pattern = r"\(([A-D])\)"
    matches = re.findall(pattern, response_text, re.IGNORECASE)
    if matches:
        return f"({matches[-1].upper()})"
    return None


def extract_answer_strict(response_text):
    """Extract answer using strict regex (The answer is X pattern)."""
    pattern = r"(?<=The answer is )(.*)(?=\.)"
    match = re.search(pattern, response_text)
    if match:
        result = match.group(1).strip()
        # Normalize to (X) format
        letter_match = re.search(r"\(?([A-D])\)?", result, re.IGNORECASE)
        if letter_match:
            return f"({letter_match.group(1).upper()})"
    return None


async def call_model(prompt, semaphore):
    """Call Claude Opus 4.8 with adaptive thinking."""
    async with semaphore:
        for attempt in range(MAX_RETRIES):
            try:
                response = await litellm.acompletion(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=MAX_GEN_TOKS,
                    thinking={"type": "adaptive"},
                    stop=["</s>", "Question:", "<|im_end|>"],
                )
                return response.choices[0].message.content
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    wait = 2 ** attempt
                    print(f"  [Retry {attempt+1}] {type(e).__name__}: {e}", file=sys.stderr)
                    await asyncio.sleep(wait)
                else:
                    print(f"  [FAILED] {type(e).__name__}: {e}", file=sys.stderr)
                    return ""


def compute_metrics(results):
    """Compute flexible-extract and strict-match accuracy."""
    flex_correct = sum(1 for r in results if r["flexible_correct"])
    strict_correct = sum(1 for r in results if r["strict_correct"])
    total = len(results)
    return {
        "flexible_extract_acc": flex_correct / total if total > 0 else 0,
        "strict_match_acc": strict_correct / total if total > 0 else 0,
        "total": total,
        "flex_correct": flex_correct,
        "strict_correct": strict_correct,
    }


def print_metrics(metrics, elapsed):
    """Print metrics in a formatted way."""
    print(f"\n{'='*70}")
    print(f"  Progress: {metrics['total']}/198 questions | Elapsed: {elapsed:.1f}s")
    print(f"  flexible-extract accuracy: {metrics['flexible_extract_acc']:.4f} "
          f"({metrics['flex_correct']}/{metrics['total']})")
    print(f"  strict-match accuracy:     {metrics['strict_match_acc']:.4f} "
          f"({metrics['strict_correct']}/{metrics['total']})")
    print(f"{'='*70}\n")


async def main():
    print(f"Loading GPQA Diamond dataset...")
    questions = load_gpqa_diamond()
    print(f"Loaded {len(questions)} questions.")
    print(f"Model: {MODEL}")
    print(f"Extended thinking: adaptive")
    print(f"Concurrency: {NUM_CONCURRENT}")
    print(f"Reporting every: {REPORT_EVERY} questions\n")

    semaphore = asyncio.Semaphore(NUM_CONCURRENT)
    results = []
    start_time = time.time()

    # Process in batches of REPORT_EVERY
    for batch_start in range(0, len(questions), REPORT_EVERY):
        batch_end = min(batch_start + REPORT_EVERY, len(questions))
        batch = questions[batch_start:batch_end]

        print(f"Processing questions {batch_start+1}-{batch_end}...")

        # Run batch concurrently
        tasks = [call_model(q["prompt"], semaphore) for q in batch]
        responses = await asyncio.gather(*tasks)

        # Evaluate each response
        for q, response in zip(batch, responses):
            flex_answer = extract_answer_flexible(response)
            strict_answer = extract_answer_strict(response)

            flex_correct = (flex_answer == q["correct_answer"]) if flex_answer else False
            strict_correct = (strict_answer == q["correct_answer"]) if strict_answer else False

            results.append({
                "question": q["question"],
                "correct_answer": q["correct_answer"],
                "model_response": response[:200],  # truncate for display
                "flexible_extracted": flex_answer,
                "strict_extracted": strict_answer,
                "flexible_correct": flex_correct,
                "strict_correct": strict_correct,
            })

        # Print intermediate metrics
        elapsed = time.time() - start_time
        metrics = compute_metrics(results)
        print_metrics(metrics, elapsed)

    # Final results
    elapsed = time.time() - start_time
    print(f"\n{'#'*70}")
    print(f"  FINAL RESULTS")
    print(f"{'#'*70}")
    final_metrics = compute_metrics(results)
    print_metrics(final_metrics, elapsed)

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, "results_with_thinking.json")
    with open(output_file, "w") as f:
        json.dump({
            "model": MODEL,
            "thinking": "adaptive",
            "metrics": final_metrics,
            "elapsed_seconds": elapsed,
            "samples": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
