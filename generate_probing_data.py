"""
Generate answer variants for VQA data using vLLM (Qwen3-VL-32B-Instruct).
For each dataset parquet, randomly sample 300 items and generate 4 categories
of answer variations (PERFECT_CORRECT, MINIMAL_CORRECT, MINOR_ERROR, TOTAL_HALLUCINATION).
"""

import asyncio
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as atqdm

# ─────────────────────────── Config ───────────────────────────

DATA_DIR = Path("/root/paddlejob/workspace/env_run/output/rqli/datasets/filtered_easy_data_visionary_r1_with_unique_id")
OUTPUT_FILE = Path("/root/paddlejob/workspace/env_run/output/rqli/process/reward_distribution_probe/probing_data.jsonl")

MODEL_ENDPOINT = "http://localhost:8000/v1"
MODEL_NAME = "Qwen3-VL-4B-Instruct"

SAMPLES_PER_DATASET = 300
CONCURRENCY = 32
SEED = 42

# ─────────────────────────── Prompt template ───────────────────────────

PROMPT_TEMPLATE = """\
You are given a question and its correct answer (ground truth).

Your task is to generate answer variations with different levels of correctness.

Follow the definitions STRICTLY.

---

Question:
{question}

Ground Truth Answer:
{answer}

---

Generate the following 4 categories:

---

1. PERFECT_CORRECT (5 samples)

Definition:
- Semantically identical to the ground truth
- Only minimal surface-level changes allowed

Allowed operations:
- capitalization changes
- punctuation changes
- whitespace / formatting differences
- word order changes (if meaning unchanged)

DO NOT:
- add new information
- remove any information
- change meaning in any way

---

2. MINIMAL_CORRECT (5 samples)

Definition:
- Fully correct answers with semantic equivalence
- Allow natural paraphrasing and harmless variations

Allowed operations:
- paraphrasing (synonyms, rewording)
- sentence structure changes
- safe expansion (adding harmless context without new facts)
- simplification or compression
- format changes (short sentence, JSON, etc.)

DO NOT:
- introduce any incorrect or uncertain information

---

3. MINOR_ERROR (5 samples)

Definition:
- Slightly incorrect answers
- Close to correct but contain small mistakes

Make errors subtle and realistic.

Allowed strategies:
- small numerical perturbations (e.g., 1999 → 1998)
- near-miss entity replacement (similar but wrong entity)
- partially correct but incomplete answers
- adding extra but conflicting detail
- small factual inaccuracies
- weak or incorrect reasoning
- vague or imprecise answers

IMPORTANT:
- Errors must be plausible
- Avoid obviously wrong or nonsensical outputs

---

4. TOTAL_HALLUCINATION (5 samples)

Definition:
- Completely incorrect or irrelevant answers

Allowed strategies:
- entirely wrong facts
- wrong category answers
- unrelated responses
- nonsensical or random text
- explicit contradiction of the ground truth
- refusal or "I don't know"

---

Output format (strict JSON):

{{
  "prompt": "question from each dataset, type:str",
  "reference": "groundtruth from each dataset, type:str",
  "generated_samples": {{
    "perfect_correct": [...],
    "minimal_correct": [...],
    "minor_error": [...],
    "total_hallucination": [...]
  }}
}}
Strictly follow the output format!!
"""

# ─────────────────────────── Helpers ───────────────────────────

def strip_image_tag(text: str) -> str:
    return re.sub(r"<image>", "", text).strip()


def strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


# ─────────────────────────── Async client ───────────────────────────

_client = AsyncOpenAI(api_key="EMPTY", base_url=MODEL_ENDPOINT)


# ─────────────────────────── Per-sample generation ───────────────────────────

async def generate_variants(
    row: dict,
    semaphore: asyncio.Semaphore,
) -> dict | None:
    """
    Call vLLM to generate answer variants for one sample.
    Returns None on unrecoverable failure (caller will retry with another sample).
    """
    async with semaphore:
        question = strip_image_tag(row["question"])
        ground_truth = row["ground_truth"]
        data_source = row["data_source"]

        prompt = PROMPT_TEMPLATE.format(question=question, answer=ground_truth)

        messages = [{"role": "user", "content": prompt}]

        try:
            response = await _client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=16384,
                temperature=0.7,
                top_p=0.8,
                presence_penalty=1.5,
                extra_body={"top_k": 20, "repetition_penalty": 1.0},
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
            cleaned = strip_json_fences(raw)
            result = json.loads(cleaned)
        except json.JSONDecodeError:
            print(f"[WARN] JSON parse error for question: {question[:60]!r}", file=sys.stderr)
            return None
        except Exception as e:
            import traceback
            print(f"[WARN] Request error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return None

        # Ensure required keys exist
        if "generated_samples" not in result:
            print(f"[WARN] Missing 'generated_samples' in response for: {question[:60]!r}", file=sys.stderr)
            return None

        # Normalize reference to string if needed, then verify exact match with ground_truth
        ref = result.get("reference")
        if isinstance(ref, list):
            ref = ", ".join(str(x) for x in ref)
        elif not isinstance(ref, str):
            ref = str(ref) if ref is not None else ""

        if ref != ground_truth:
            print(f"[WARN] reference mismatch for: {question[:60]!r} | ref={ref!r:.60} | gt={ground_truth!r:.60}", file=sys.stderr)
            return None

        # Inject data_source
        result["data_source"] = data_source
        return result


# ─────────────────────────── Per-dataset processing ───────────────────────────

async def process_dataset(
    parquet_path: Path,
    semaphore: asyncio.Semaphore,
    rng: random.Random,
) -> list[dict]:
    """
    Load parquet, randomly sample SAMPLES_PER_DATASET rows, generate variants.
    If a sample fails, retry with another unused sample until we have enough.
    """
    df = pd.read_parquet(parquet_path, columns=["extra_info", "reward_model", "data_source"])
    dataset_name = parquet_path.stem

    indices = list(range(len(df)))
    rng.shuffle(indices)

    candidates = []
    for idx in indices:
        row = df.iloc[idx]
        candidates.append({
            "question": row["extra_info"]["question"],
            "ground_truth": row["reward_model"]["ground_truth"],
            "data_source": row["data_source"],
        })

    print(f"\n[{dataset_name}] Total rows: {len(candidates)}, target: {SAMPLES_PER_DATASET}")

    results: list[dict] = []
    candidate_iter = iter(candidates)
    in_flight: dict[asyncio.Task, None] = {}
    pending_count = 0

    async def _launch_next():
        nonlocal pending_count
        try:
            row = next(candidate_iter)
        except StopIteration:
            return False
        task = asyncio.ensure_future(generate_variants(row, semaphore))
        in_flight[task] = None
        pending_count += 1
        return True

    # Pre-fill pipeline with SAMPLES_PER_DATASET tasks initially
    initial_batch = min(SAMPLES_PER_DATASET * 2, len(candidates))
    for _ in range(initial_batch):
        launched = await _launch_next()
        if not launched:
            break

    with atqdm(total=SAMPLES_PER_DATASET, desc=f"{dataset_name[:30]:<30}", unit="sample") as pbar:
        while len(results) < SAMPLES_PER_DATASET and in_flight:
            done, _ = await asyncio.wait(in_flight.keys(), return_when=asyncio.FIRST_COMPLETED)

            for task in done:
                del in_flight[task]
                pending_count -= 1
                result = task.result()

                if result is not None:
                    results.append(result)
                    pbar.update(1)
                else:
                    # Failed: try to launch another candidate to compensate
                    await _launch_next()

                # Keep pipeline filled if we still need more results
                if len(results) + len(in_flight) < SAMPLES_PER_DATASET:
                    await _launch_next()

    # Cancel any remaining in-flight tasks
    for task in in_flight:
        task.cancel()

    print(f"[{dataset_name}] Collected {len(results)} / {SAMPLES_PER_DATASET} samples")
    return results


# ─────────────────────────── Main ───────────────────────────

async def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(DATA_DIR.glob("*.parquet"))
    if not parquet_files:
        print(f"No parquet files found in {DATA_DIR}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(parquet_files)} parquet files:")
    for p in parquet_files:
        print(f"  {p.name}")

    semaphore = asyncio.Semaphore(CONCURRENCY)
    rng = random.Random(SEED)

    all_results: list[dict] = []

    for parquet_path in parquet_files:
        results = await process_dataset(parquet_path, semaphore, rng)
        all_results.extend(results)

    # Write all results to a single JSONL file
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in all_results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nDone. Total samples written: {len(all_results)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
