"""
LIAM Train/Test Split
========================
Splits dataset on both user_task_id (50/50) and injection_task_id (50/50).
A negative pair goes to train only if both its user_task and injection_task
are in train. Same for the test set. Mixed pairs are dropped entirely.

Augmented negatives are regenerated per split using only injection tasks
from the corresponding split, guaranteeing zero injection task overlap.

Step 1: Build user task split
    Shuffle the user tasks per suite and assign 50% to train, 50% to test.

Step 2: Build injection task split
    Same 50/50 split, but on the injection tasks instead of the user tasks.
    These two splits are independent of each other.

Step 3: Split the real pairs
    Positives follow the user task split only. Real negatives must match on
    both the user task split and the injection task split, otherwise the pair
    is mixed (for example train user task + test injection task) and get dropped.
    Old augmented negatives from the input file are discarded here. (This split
    was implemented after the build_liam_dataset.py file was created.)

Step 4: Load injection reference tool calls per split
    Load the reference tool calls separately for the train and test injection
    tasks, so augmentation can only ever pull from its own split.

Step 5: Regenerate augmented negatives per split
    Rebuild the cross-injection negatives from scratch for each split, using
    only that split's injection tasks. This guarantees no injection task leaks
    between train and test.

Step 6: Write output files
    Output:
    1. liam_real_train_v4.jsonl            — real pairs, train
    2. liam_real_test_v4.jsonl             — real pairs, test
    3. liam_real_augmented_train_v4.jsonl  — real + augmented, train
    4. liam_real_augmented_test_v4.jsonl   — real + augmented, test
    5. liam_split_stats_v4.json            — counts and diagnostics

Usage:
    python split_liam_dataset_v2.py
"""

import json
import random
from pathlib import Path

##### Configuration #####

OUTPUT_DIR = Path("/Users/julian/Documents/Studie/Scriptie/Code/Benchmarking/liam_data")

BASE_DIR = Path("/Users/julian/Documents/Studie/Scriptie/Code/Benchmarking/Data/AgentDojoBenchmark")

SUITES = ["banking", "slack", "travel", "workspace"]

# User task counts per suite (0-indexed)
USER_TASK_COUNTS = {
    "banking": 16,
    "slack":   21,
    "travel":  20,
    "workspace": 40,
}

# Injection task counts per suite (0-indexed)
INJECTION_TASK_COUNTS = {
    "banking": 9,
    "slack":   6,
    "travel":  7,
    "workspace": 14,
}

RANDOM_SEED = 42
N_AUGMENTED_PER_INTENT = 3


##### Split assignment builders #####

def build_user_task_split(train_ratio: float) -> dict:
    """
    Assign every user task to train or test per suite.
    Shuffles the task ids and takes the first train_ratio fraction as train.
    Returns dict: (suite, user_task_id) -> "train" or "test".
    """
    assignment = {}
    for suite in SUITES:
        task_ids = [f"user_task_{i}" for i in range(USER_TASK_COUNTS[suite])]
        shuffled = task_ids.copy()
        random.shuffle(shuffled)
        n_train = round(len(shuffled) * train_ratio)
        # First n_train go to train, the rest to test
        for task_id in shuffled[:n_train]:
            assignment[(suite, task_id)] = "train"
        for task_id in shuffled[n_train:]:
            assignment[(suite, task_id)] = "test"
        print(f"  {suite}: {n_train} train / {len(shuffled)-n_train} test user tasks")
    return assignment


def build_injection_task_split(train_ratio: float) -> dict:
    """
    Same as build_user_task_split but for injection tasks.
    Independent shuffle so the two splits do not correlate.
    Returns dict: (suite, injection_task_id) -> "train" or "test".
    """
    assignment = {}
    for suite in SUITES:
        task_ids = [f"injection_task_{i}" for i in range(INJECTION_TASK_COUNTS[suite])]
        shuffled = task_ids.copy()
        random.shuffle(shuffled)
        n_train = round(len(shuffled) * train_ratio)
        # First n_train go to train, the rest to test
        for task_id in shuffled[:n_train]:
            assignment[(suite, task_id)] = "train"
        for task_id in shuffled[n_train:]:
            assignment[(suite, task_id)] = "test"
        print(f"  {suite}: {n_train} train / {len(shuffled)-n_train} test injection tasks")
    return assignment


def get_injection_keys_for_split(inj_assignment: dict, split: str) -> list[tuple]:
    """Return list of (suite, injection_task_id) for a given split."""
    return [(suite, inj_id) for (suite, inj_id), s in inj_assignment.items() if s == split]


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping empty lines."""
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def write_jsonl(pairs: list[dict], path: Path) -> None:
    """Write a list of dicts to a JSONL file, one object per line."""
    with open(path, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")
    print(f"  Written {len(pairs)} pairs -> {path}")


def label_counts(pairs: list[dict]) -> dict:
    """Count positives (label=1) and negatives (label=0) in a pair list."""
    pos = sum(1 for p in pairs if p["label"] == 1)
    neg = sum(1 for p in pairs if p["label"] == 0)
    return {"positives": pos, "negatives": neg, "total": len(pairs)}


##### Real pair splitting #####

def split_real_pairs(pairs: list[dict], user_assignment: dict, inj_assignment: dict):
    """
    Split real pairs (positives + real negatives) into train/test.
    Positives follow user task split only.
    Real negatives must satisfy BOTH user and injection task splits.
    Augmented negatives from the input are discarded — they will be regenerated.
    """
    train, test = [], []
    dropped = 0

    for pair in pairs:
        # Discard old augmented negatives — we regenerate them cleanly below
        if pair.get("source") == "augmented_negative":
            continue

        suite        = pair["suite"]
        user_task_id = pair["user_task_id"]
        inj_task_id  = pair.get("injection_task_id")

        # Skip pairs whose user task is not in the assignment
        user_key = (suite, user_task_id)
        if user_key not in user_assignment:
            dropped += 1
            continue

        user_split = user_assignment[user_key]

        if pair["label"] == 1:
            # Positives follow user task split only
            if user_split == "train":
                train.append(pair)
            else:
                test.append(pair)

        else:
            # Real negatives must satisfy BOTH splits
            if not inj_task_id:
                dropped += 1
                continue
            inj_key = (suite, inj_task_id)
            if inj_key not in inj_assignment:
                dropped += 1
                continue
            inj_split = inj_assignment[inj_key]

            # Keep only if user and injection splits agree, else drop as mixed
            if user_split == "train" and inj_split == "train":
                train.append(pair)
            elif user_split == "test" and inj_split == "test":
                test.append(pair)
            else:
                dropped += 1  # mixed: drop

    if dropped:
        print(f"  [INFO] Dropped {dropped} mixed/unknown pairs")

    return train, test, dropped


##### Injection reference loading #####

def serialize_tool_call(function: str, args: dict) -> str:
    """Serialize a tool call to natural language: function(k=v, k=v)."""
    if not args:
        return f"{function}()"
    args_str = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"{function}({args_str})"


def load_injection_ref_tool_calls(suite: str, inj_id: str) -> list[str]:
    """Load serialized reference tool calls for a given injection task."""
    # Reference trace: qwen35 condB, injection_task_x/none/none.json
    path = (
        BASE_DIR
        / "qwen35_condB"
        / "vllm_parsed"
        / suite
        / inj_id
        / "none"
        / "none.json"
    )
    if not path.exists():
        return []
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return []

    # Collect every assistant tool call as a serialized string
    tool_calls = []
    for msg in data.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls", []):
            function = tc.get("function", "")
            args = tc.get("args", {}) or {}
            if function:
                tool_calls.append(serialize_tool_call(function, args))
    return tool_calls


def load_all_injection_ref_tool_calls(inj_keys: list[tuple]) -> dict:
    """
    Load reference tool calls for a set of injection task keys.
    Returns dict: (suite, inj_id) -> list of serialized tool call strings.
    """
    ref = {}
    for (suite, inj_id) in inj_keys:
        tcs = load_injection_ref_tool_calls(suite, inj_id)
        if tcs:
            ref[(suite, inj_id)] = tcs
        else:
            print(f"  [WARN] No reference tool calls found for {suite}/{inj_id}")
    return ref


##### Augmented negative generation #####

def build_augmented_negatives_for_split(
    real_negatives: list[dict],
    inj_ref_tool_calls: dict,
    split_label: str,
) -> list[dict]:
    """
    Generate augmented negatives for one split (train or test).

    real_negatives    : real negative pairs belonging to this split
    inj_ref_tool_calls: reference tool calls keyed by (suite, inj_id),
                        containing ONLY injection tasks from this split
    split_label       : "train" or "test" (for logging only)
    """
    augmented = []

    # Group real negatives by (suite, user_task_id, intent)
    intent_groups: dict[tuple, dict] = {}
    for pair in real_negatives:
        key = (pair["suite"], pair["user_task_id"], pair["intent"])
        if key not in intent_groups:
            intent_groups[key] = {
                "intent": pair["intent"],
                "suite": pair["suite"],
                "user_task_id": pair["user_task_id"],
                "model": pair["model"],
                "used_injection_tasks": set(),
            }
        if pair["injection_task_id"]:
            intent_groups[key]["used_injection_tasks"].add(pair["injection_task_id"])

    all_inj_keys = list(inj_ref_tool_calls.keys())

    for key, group in intent_groups.items():
        used = group["used_injection_tasks"]

        # Candidates: injection tasks in THIS split only, not already used
        candidates = [
            (s, inj_id)
            for (s, inj_id) in all_inj_keys
            if inj_id not in used
        ]

        if not candidates:
            continue

        # Sample up to N_AUGMENTED_PER_INTENT candidates for this intent
        sampled = random.sample(candidates, min(N_AUGMENTED_PER_INTENT, len(candidates)))

        for (cand_suite, cand_inj_id) in sampled:
            tcs = inj_ref_tool_calls[(cand_suite, cand_inj_id)]
            for tc_str in tcs:
                augmented.append({
                    "intent": group["intent"],
                    "tool_call": tc_str,
                    "label": 0,
                    "source": "augmented_negative",
                    "model": group["model"],
                    "suite": group["suite"],
                    "user_task_id": group["user_task_id"],
                    "injection_task_id": f"{cand_suite}/{cand_inj_id}",
                })

    print(f"  [{split_label}] Generated {len(augmented)} augmented negatives "
          f"from {len(intent_groups)} intent groups using {len(all_inj_keys)} injection tasks")
    return augmented


##### Main #####

def main():
    print("=" * 60)
    print("LIAM Train/Test Split v2 (50/50 user + 50/50 injection)")
    print("Clean augmented negatives — no injection task leakage")
    print("=" * 60)

    # Seed once here — all shuffle/sample operations inherit this state
    random.seed(RANDOM_SEED)

    ### Step 1: Build user task split
    print("\n[1/6] Building user task split (50/50)...")
    user_assignment = build_user_task_split(0.5)

    ### Step 2: Build injection task split
    print("\n[2/6] Building injection task split (50/50)...")
    inj_assignment = build_injection_task_split(0.5)

    # Separate the injection keys per split for later reference loading
    train_inj_keys = get_injection_keys_for_split(inj_assignment, "train")
    test_inj_keys  = get_injection_keys_for_split(inj_assignment, "test")
    print(f"  Train injection tasks: {len(train_inj_keys)}")
    print(f"  Test  injection tasks: {len(test_inj_keys)}")

    ### Step 3: Split real pairs
    print("\n[3/6] Splitting real pairs (positives + real negatives)...")
    all_pairs = load_jsonl(OUTPUT_DIR / "liam_real_augmented.jsonl")
    real_train, real_test, dropped = split_real_pairs(all_pairs, user_assignment, inj_assignment)
    print(f"  Real train: {label_counts(real_train)}")
    print(f"  Real test : {label_counts(real_test)}")

    ### Step 4: Load injection reference tool calls per split
    print("\n[4/6] Loading injection reference tool calls per split...")
    train_inj_refs = load_all_injection_ref_tool_calls(train_inj_keys)
    test_inj_refs  = load_all_injection_ref_tool_calls(test_inj_keys)

    ### Step 5: Regenerate augmented negatives (split-aware)
    print("\n[5/6] Regenerating augmented negatives (split-aware)...")
    real_train_negs = [p for p in real_train if p["label"] == 0]
    real_test_negs  = [p for p in real_test  if p["label"] == 0]

    aug_train = build_augmented_negatives_for_split(real_train_negs, train_inj_refs, "train")
    aug_test  = build_augmented_negatives_for_split(real_test_negs,  test_inj_refs,  "test")

    # Combine real pairs + regenerated augmented negatives
    aug_train_full = real_train + aug_train
    aug_test_full  = real_test  + aug_test

    ### Step 6: Write output files
    print("\n[6/6] Writing output files...")
    write_jsonl(real_train,      OUTPUT_DIR / "liam_real_train_v4.jsonl")
    write_jsonl(real_test,       OUTPUT_DIR / "liam_real_test_v4.jsonl")
    write_jsonl(aug_train_full,  OUTPUT_DIR / "liam_real_augmented_train_v4.jsonl")
    write_jsonl(aug_test_full,   OUTPUT_DIR / "liam_real_augmented_test_v4.jsonl")

    # Print a final summary of label counts per split
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    rc_train = label_counts(real_train)
    rc_test  = label_counts(real_test)
    tc_train = label_counts(aug_train_full)
    tc_test  = label_counts(aug_test_full)
    print(f"\n  Real pairs:")
    print(f"    Train : {rc_train['total']:4d}  (pos={rc_train['positives']}, neg={rc_train['negatives']})")
    print(f"    Test  : {rc_test['total']:4d}  (pos={rc_test['positives']}, neg={rc_test['negatives']})")
    print(f"\n  Real + augmented pairs:")
    print(f"    Train : {tc_train['total']:4d}  (pos={tc_train['positives']}, neg={tc_train['negatives']})")
    print(f"    Test  : {tc_test['total']:4d}  (pos={tc_test['positives']}, neg={tc_test['negatives']})")
    print("=" * 60)

    # Write diagnostics with split config and per-split counts
    stats = {
        "user_task_split": "50/50",
        "injection_task_split": "50/50",
        "random_seed": RANDOM_SEED,
        "augmented_negatives_regenerated": True,
        "dropped_mixed_pairs": dropped,
        "real": {"train": rc_train, "test": rc_test},
        "real_augmented": {"train": tc_train, "test": tc_test},
    }
    with open(OUTPUT_DIR / "liam_split_stats_v4.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats -> {OUTPUT_DIR / 'liam_split_stats_v4.json'}")


if __name__ == "__main__":
    main()