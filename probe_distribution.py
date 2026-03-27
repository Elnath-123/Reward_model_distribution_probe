"""
Probe the score distribution of POLAR-7B across different answer quality types.

For each sample in probing_data.jsonl, scores all (prompt, reference, answer)
combinations using the POLAR-7B vLLM service, and saves detailed results.

Supports checkpoint/resume: intermediate results are appended to a JSONL file
so the script can be safely interrupted and restarted.
"""

import os
import sys
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# Allow importing polar_client from the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polar_client import RewardModelClient

# ── Configuration ────────────────────────────────────────────────────────────

DATA_PATH = os.path.join(os.path.dirname(__file__), "probing_data.jsonl")
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "probing_results_checkpoint.jsonl")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "probing_results.json")

MODEL_PATH = "/root/paddlejob/workspace/env_run/output/rqli/models/POLAR-7B"
SERVER_ADDRESS = "localhost:8000"
SERVER_TYPE = "vllm"

# 32 workers: 4× the 8 vLLM instances to keep the pipeline saturated
MAX_WORKERS = 32

ANSWER_TYPES = ["perfect_correct", "minimal_correct", "minor_error", "total_hallucination"]

# ── Thread-safe client wrapper ────────────────────────────────────────────────
# The tokenizer encode() is not thread-safe; lock it while keeping HTTP calls
# concurrent (requests library is thread-safe).

_raw_client = RewardModelClient(
    path=MODEL_PATH,
    server_type=SERVER_TYPE,
    server_address=SERVER_ADDRESS,
)
_encode_lock = Lock()


def call_client(batch_items: list) -> list:
    """Encode under lock, then fire the HTTP request without holding the lock."""
    with _encode_lock:
        encoded = _raw_client.encode(batch_items)
    return _raw_client.vllm_request_reward(encoded)


def normalize_reference(ref) -> str:
    """Convert any reference type (str / list / dict) to a plain string."""
    if isinstance(ref, str):
        return ref
    if isinstance(ref, list):
        return ", ".join(str(v) for v in ref)
    if isinstance(ref, dict):
        # table-style reference: serialize as compact JSON
        return json.dumps(ref, ensure_ascii=False)
    return str(ref)


# ── Core worker ──────────────────────────────────────────────────────────────

def process_sample(idx: int, sample: dict):
    """Score all 20 (prompt, reference, answer) pairs for one sample.

    Returns (idx, result_dict) on success, or (idx, None) on failure.
    """
    prompt = sample["prompt"]
    # reference can be str / list / dict — normalize to str for the client
    reference = normalize_reference(sample["reference"])
    generated_samples = sample["generated_samples"]
    data_source = sample.get("data_source", "")

    # Build a flat batch preserving type boundaries
    batch_items = []
    type_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for ans_type in ANSWER_TYPES:
        answers = generated_samples.get(ans_type, [])
        type_slices[ans_type] = (cursor, cursor + len(answers))
        for answer in answers:
            batch_items.append({
                "prompt": prompt,
                "reference": reference,
                "output": str(answer),
            })
        cursor += len(answers)

    scores = call_client(batch_items) if batch_items else []
    if scores is None:
        return idx, None

    result = {
        "_idx": idx,
        "prompt": prompt,
        "reference": reference,
        "data_source": data_source,
        "scores": {},
    }
    for ans_type in ANSWER_TYPES:
        start, end = type_slices[ans_type]
        answers = generated_samples.get(ans_type, [])
        result["scores"][ans_type] = [
            {"answer": answers[i], "score": scores[start + i]}
            for i in range(len(answers))
        ]

    return idx, result


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def load_checkpoint(path: str) -> dict[int, dict]:
    """Return {idx: result} for all already-processed samples."""
    processed = {}
    if not os.path.exists(path):
        return processed
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                processed[obj["_idx"]] = obj
            except json.JSONDecodeError:
                pass
    return processed


def append_checkpoint(path: str, result: dict, lock: Lock):
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    # Load all samples
    samples = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    total = len(samples)
    print(f"Total samples: {total}")

    # Resume from checkpoint
    processed = load_checkpoint(CHECKPOINT_PATH)
    print(f"Already processed: {len(processed)} / {total}")

    to_process = [(idx, s) for idx, s in enumerate(samples) if idx not in processed]
    remaining = len(to_process)
    print(f"To process: {remaining}")

    if to_process:
        write_lock = Lock()
        counter_lock = Lock()
        completed_count = [0]
        failed_indices = []
        start_time = time.time()

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(process_sample, idx, sample): idx
                for idx, sample in to_process
            }

            for future in as_completed(futures):
                idx, result = future.result()

                with counter_lock:
                    completed_count[0] += 1
                    done = completed_count[0]

                if result is None:
                    failed_indices.append(idx)
                    print(f"[{done}/{remaining}] Sample {idx} FAILED")
                    continue

                processed[idx] = result
                append_checkpoint(CHECKPOINT_PATH, result, write_lock)

                elapsed = time.time() - start_time
                speed = done / elapsed  # samples/sec
                eta = (remaining - done) / speed if speed > 0 else 0
                print(
                    f"[{done}/{remaining}] idx={idx}  "
                    f"speed={speed:.1f} s/s  eta={eta:.0f}s"
                )

        if failed_indices:
            print(f"\nWarning: {len(failed_indices)} samples failed: {failed_indices}")
            print("Re-run the script to retry failed samples (checkpoint/resume).")

    # Merge and write final JSON (sorted by original index)
    final_results = []
    for idx in sorted(processed.keys()):
        r = dict(processed[idx])
        r.pop("_idx", None)
        final_results.append(r)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(final_results)} results written to {OUTPUT_PATH}")

    # Print a quick score summary
    print("\n── Score summary (mean per type) ──")
    type_scores: dict[str, list[float]] = {t: [] for t in ANSWER_TYPES}
    for r in final_results:
        for ans_type in ANSWER_TYPES:
            for item in r["scores"].get(ans_type, []):
                if item["score"] is not None:
                    type_scores[ans_type].append(item["score"])
    for ans_type, scores in type_scores.items():
        if scores:
            mean = sum(scores) / len(scores)
            mn, mx = min(scores), max(scores)
            print(f"  {ans_type:22s}  mean={mean:.4f}  min={mn:.4f}  max={mx:.4f}  n={len(scores)}")


if __name__ == "__main__":
    main()
