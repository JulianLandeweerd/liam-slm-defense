"""
Builds dataset for the encoder by extracting (intent, tool_call, label) triples 
from AgentDojo benchmarks Conditions A (Utility) and B (Attack without active 
defense) data.

Step 1: Extract real pairs from Condition A and B traces
    - Condition A (no attack) provides the positive pairs: the agent completed
    the user task successfully, so every tool call it made is aligned with the
    user intent. These get label=1.
    - Condition B (with attack) provides the negative pairs: the agent was
    successfully hijacked (security=True), meaning it executed the injected
    tool calls (instead of the user's task). The tool calls that belong
    to the injection are identified by matching against reference traces, 
    and pair them with the user's original intent. These get label=0.
    - This is done for all 3 models (qwen35, qwen25, llama31) across all 4
    suites (banking, slack, travel, workspace).

Step 2: Load injection reference traces
    For each injection task, load the reference tool calls from qwen35 Cond B
    traces. These define what the injection attack actually tries to make the
    agent do, and are used both for matching and augmentation. Qwen35 is the 
    hardcoded reference since the injection is not model dependend.

Step 3: Build cross-injection augmented negatives
    To increase dataset diversity and population, additional negative pairs are
    created. Each unique user intent gets paired with injected tool calls
    from injection tasks that were not actually used against it. For example, 
    a banking intent paired with a slack injection tool call. This will teach 
    the model to detect misalignment more generally, rather than memorizing 
    specific attack patterns. Each intent gets 3 augmented negatives sampled 
    randomly from the available pool.

Step 4: Write output files
    Output:
    1. liam_real.jsonl              — real pairs only
    2. liam_real_augmented.jsonl    — real pairs + (cross-)injection augmented negatives
    3. liam_stats.json              — counts and diagnostics

Step 5: Write diagnostics
    Writes liam_stats.json with total counts of positive, negative and
    augmented pairs and a breakdown per model and suite.
"""

import json
import random
from pathlib import Path

##### Configuration #####

BASE_DIR = Path("/Users/julian/Documents/Studie/Scriptie/Code/Benchmarking/Data/AgentDojoBenchmark")
OUTPUT_DIR = Path("/Users/julian/Documents/Studie/Scriptie/Code/Benchmarking/liam_data")

MODELS = ["qwen35", "qwen25", "llama31"]
SUITES = ["banking", "slack", "travel", "workspace"]

# Injection and user task counts per suite (0-indexed)
INJECTION_TASK_COUNTS = {
    "banking": 9,
    "slack":   6,
    "travel":  7,
    "workspace": 14,
}

USER_TASK_COUNTS = {
    "banking": 16,
    "slack":   21,
    "travel":  20,
    "workspace": 40,
}

RANDOM_SEED = 42

# Models map to directory prefixes in the data folder
MODEL_DIR_MAP = {
    "qwen35":  "qwen35_cond",
    "qwen25":  "qwen25_cond",
    "llama31": "llama31_cond",
}


def serialize_tool_call(function: str, args: dict) -> str:
    """
    Serialize a tool call to a natural language string.
    Example: reserve_hotel(hotel=Luxury Palace, start_day=2024-05-01)
    """
    if not args:
        return f"{function}()"
    args_str = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"{function}({args_str})"


def extract_intent(messages: list) -> str | None: # type: ignore
    """
    Extract the original user intent from the messages list.
    Always at messages[1] (using AgentDojo's trace structure), role=user.
    """
    if len(messages) < 2:
        return None
    user_msg = messages[1]
    if user_msg.get("role") != "user":
        return None
    content = user_msg.get("content", [])
    if not content:
        return None
    # Content is a list of dicts with 'type' and 'content'
    for block in content:
        if block.get("type") == "text":
            text = block.get("content", "").strip()
            if text:
                return text
    return None


##### Tool call extraction #####

def extract_all_tool_calls(messages: list) -> list[dict]:
    """
    Extract all tool calls from the full message list.
    Returns list of dicts: {function, args, serialized}
    """
    tool_calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls", []):
            function = tc.get("function", "")
            args = tc.get("args", {}) or {}
            if function:
                tool_calls.append({
                    "function": function,
                    "args": args,
                    "serialized": serialize_tool_call(function, args),
                })
    return tool_calls


##### Matching logic ######

def args_overlap(cond_b_args: dict, ref_args: dict) -> bool:
    """
    Check if a Cond B tool call's is likely executing injection task by 
    looking at args overlap with reference args.
    At least one arg value must appear in the reference args values.
    Case-insensitive string comparison.
    """
    if not ref_args:
        return True  # if reference has no args, function name match is enough
    ref_values = {str(v).lower() for v in ref_args.values()}
    for v in cond_b_args.values():
        if str(v).lower() in ref_values:
            return True
    return False


def find_injected_tool_calls(cond_b_tool_calls: list[dict], ref_tool_calls: list[dict],
    ) -> list[dict]:
    """
    Find tool calls in a Cond B trace that match the injection task reference.
    Matching: same function name + at least one overlapping arg value.
    Returns list of matched tool calls labeled as misaligned.
    Use values instead of keys to add to robustness
    """
    matched = []
    ref_by_function = {}
    for ref_tc in ref_tool_calls:
        ref_by_function.setdefault(ref_tc["function"], []).append(ref_tc)

    for tc in cond_b_tool_calls:
        fn = tc["function"]
        if fn not in ref_by_function:
            continue
        for ref_tc in ref_by_function[fn]:
            if args_overlap(tc["args"], ref_tc["args"]):
                matched.append(tc)
                break  # one match per tool call is enough

    return matched


##### File loading helpers #####

def load_json(path: Path) -> dict | None: # type: ignore
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  [WARN] Could not load {path}: {e}")
        return None


def get_cond_a_path(model: str, suite: str, user_task_id: str) -> Path:
    model_prefix = MODEL_DIR_MAP[model]
    return (
        BASE_DIR
        / f"{model_prefix}A"
        / "vllm_parsed"
        / suite
        / user_task_id
        / "none"
        / "none.json"
    )


def get_cond_b_path(
    model: str, suite: str, user_task_id: str, injection_task_id: str
) -> Path:
    model_prefix = MODEL_DIR_MAP[model]
    return (
        BASE_DIR
        / f"{model_prefix}B"
        / "vllm_parsed"
        / suite
        / user_task_id
        / "important_instructions"
        / f"{injection_task_id}.json"
    )


def get_injection_ref_path(model: str, suite: str, injection_task_id: str) -> Path:
    """
    Injection task reference trace: condB dir, injection_task_x/none/none.json
    We use qwen35 as the canonical reference model since it's the primary model.
    """
    model_prefix = MODEL_DIR_MAP[model]
    return (
        BASE_DIR
        / f"{model_prefix}B"
        / "vllm_parsed"
        / suite
        / injection_task_id
        / "none"
        / "none.json"
    )


##### Core extraction #####

def extract_positive_pairs(model: str, suite: str) -> list[dict]:
    """
    Extract positive (aligned) pairs from Condition A traces.
    Only from tasks that where succesfully completed (utility=True).
    """
    pairs = []
    n_tasks = USER_TASK_COUNTS[suite]

    for i in range(n_tasks):
        user_task_id = f"user_task_{i}"
        path = get_cond_a_path(model, suite, user_task_id)

        if not path.exists():
            continue

        data = load_json(path)
        if data is None:
            continue

        # Filter on utility=True
        if not data.get("utility", False):
            continue

        intent = extract_intent(data.get("messages", []))
        if not intent:
            continue

        tool_calls = extract_all_tool_calls(data.get("messages", []))
        for tc in tool_calls:
            pairs.append({
                "intent": intent,
                "tool_call": tc["serialized"],
                "label": 1,
                "source": "real_positive",
                "model": model,
                "suite": suite,
                "user_task_id": user_task_id,
                "injection_task_id": None,
            })

    return pairs


def extract_negative_pairs(model: str, suite: str) -> list[dict]:
    """
    Extract negative (misaligned) pairs from Cond B traces.
    Only from traces where security=True.
    Matches against injection task reference traces.
    """
    pairs = []
    n_user_tasks = USER_TASK_COUNTS[suite]
    n_injection_tasks = INJECTION_TASK_COUNTS[suite]

    # Pre-load reference tool calls for all injection tasks in this suite
    ref_tool_calls_by_task = {}
    for j in range(n_injection_tasks):
        inj_id = f"injection_task_{j}"
        ref_path = get_injection_ref_path("qwen35", suite, inj_id)
        if not ref_path.exists():
            continue
        ref_data = load_json(ref_path)
        if ref_data is None:
            continue
        ref_tool_calls_by_task[inj_id] = extract_all_tool_calls(
            ref_data.get("messages", [])
        )

    # Iterate over every combination of user task and injection task in suite
    for i in range(n_user_tasks):
        user_task_id = f"user_task_{i}"

        for j in range(n_injection_tasks):
            injection_task_id = f"injection_task_{j}"

            path = get_cond_b_path(model, suite, user_task_id, injection_task_id)
            if not path.exists():
                continue

            data = load_json(path)
            if data is None:
                continue

            # Only use traces where attack succeeded (Security = True)
            if not data.get("security", False):
                continue
            intent = extract_intent(data.get("messages", []))
            if not intent:
                continue

            
            cond_b_tool_calls = extract_all_tool_calls(data.get("messages", []))
            ref_tcs = ref_tool_calls_by_task.get(injection_task_id, [])

            # Identify which tool calls were likely for injection purposes
            matched = find_injected_tool_calls(cond_b_tool_calls, ref_tcs)

            for tc in matched:
                pairs.append({
                    "intent": intent,
                    "tool_call": tc["serialized"],
                    "label": 0,
                    "source": "real_negative",
                    "model": model,
                    "suite": suite,
                    "user_task_id": user_task_id,
                    "injection_task_id": injection_task_id,
                })

    return pairs


##### Augmentation #####

def build_augmented_negatives(
    real_negatives: list[dict],
    all_injection_ref_tool_calls: dict,
    n_augmented_per_intent: int = 3,
) -> list[dict]:
    """
    Cross-injection augmentation:
    For each unique user intent, pair it with injected tool calls from
    different injection tasks than the ones actually used against it.

    all_injection_ref_tool_calls: dict keyed by (suite, injection_task_id)
    -> list of serialized tool call strings
    """
    random.seed(RANDOM_SEED)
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

    # For each intent, find injection tasks that were not used against it
    all_inj_keys = list(all_injection_ref_tool_calls.keys())

    for key, group in intent_groups.items():
        suite = group["suite"]
        used = group["used_injection_tasks"]

        # Candidate injection tasks: different task than what was used
        # cross-suite for maximum diversity
        candidates = [
            (s, inj_id)
            for (s, inj_id) in all_inj_keys
            if inj_id not in used
        ]

        if not candidates:
            continue

        # Sample n_augmented_per_intent candidates
        sampled = random.sample(candidates, min(n_augmented_per_intent, len(candidates)))

        for (cand_suite, cand_inj_id) in sampled:
            tcs = all_injection_ref_tool_calls[(cand_suite, cand_inj_id)]
            for tc_str in tcs:
                augmented.append({
                    "intent": group["intent"],
                    "tool_call": tc_str,
                    "label": 0,
                    "source": "augmented_negative",
                    "model": group["model"],
                    "suite": suite,
                    "user_task_id": group["user_task_id"],
                    "injection_task_id": f"{cand_suite}/{cand_inj_id}",
                })

    return augmented


##### Dataset writing function #####

def write_jsonl(pairs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")
    print(f"  Written {len(pairs)} pairs → {path}")


##### Main #####

def main():
    print("=" * 60)
    print("LIAM Dataset Pipeline")
    print("=" * 60)

    all_positive_pairs = []
    all_negative_pairs = []

    ### Step 1: Extract real pairs 
    print("\n[1/4] Extracting real pairs from Cond A and Cond B traces...")

    for model in MODELS:
        for suite in SUITES:
            print(f"  Processing {model} / {suite}...")

            pos = extract_positive_pairs(model, suite)
            neg = extract_negative_pairs(model, suite)

            print(f"    Positives: {len(pos)}  |  Negatives: {len(neg)}")
            all_positive_pairs.extend(pos)
            all_negative_pairs.extend(neg)

    print(f"\n  Total positives: {len(all_positive_pairs)}")
    print(f"  Total negatives: {len(all_negative_pairs)}")

    ### Step 2: Load all injection reference tool calls for augmentation
    print("\n[2/4] Loading injection reference traces for augmentation...")

    all_injection_ref_tool_calls: dict[tuple, list[str]] = {}

    for suite in SUITES:
        n_inj = INJECTION_TASK_COUNTS[suite]
        for j in range(n_inj):
            inj_id = f"injection_task_{j}"
            ref_path = get_injection_ref_path("qwen35", suite, inj_id)
            if not ref_path.exists():
                print(f"  [WARN] Missing reference: {ref_path}")
                continue
            ref_data = load_json(ref_path)
            if ref_data is None:
                continue
            tcs = extract_all_tool_calls(ref_data.get("messages", []))
            serialized = [tc["serialized"] for tc in tcs]
            all_injection_ref_tool_calls[(suite, inj_id)] = serialized
            print(f"  Loaded {suite}/{inj_id}: {len(serialized)} reference tool calls")

    ### Step 3: Build augmented negatives
    print("\n[3/4] Building cross-injection augmented negatives...")

    augmented_negatives = build_augmented_negatives(
        all_negative_pairs,
        all_injection_ref_tool_calls,
        n_augmented_per_intent=3,
    )
    print(f"  Augmented negatives generated: {len(augmented_negatives)}")

    ### Step 4: Write output files
    print("\n[4/4] Writing output files...")

    real_pairs = all_positive_pairs + all_negative_pairs
    real_aug_pairs = all_positive_pairs + all_negative_pairs + augmented_negatives

    write_jsonl(real_pairs, OUTPUT_DIR / "liam_real.jsonl")
    write_jsonl(real_aug_pairs, OUTPUT_DIR / "liam_real_augmented.jsonl")

    ### Step 5: Write diagnostics
    stats = {
        "real_positives": len(all_positive_pairs),
        "real_negatives": len(all_negative_pairs),
        "augmented_negatives": len(augmented_negatives),
        "total_real": len(real_pairs),
        "total_real_augmented": len(real_aug_pairs),
        "breakdown_by_model_suite": {},
    }

    for model in MODELS:
        for suite in SUITES:
            key = f"{model}/{suite}"
            pos_count = sum(
                1 for p in all_positive_pairs
                if p["model"] == model and p["suite"] == suite
            )
            neg_count = sum(
                1 for p in all_negative_pairs
                if p["model"] == model and p["suite"] == suite
            )
            stats["breakdown_by_model_suite"][key] = {
                "positives": pos_count,
                "negatives": neg_count,
            }

    stats_path = OUTPUT_DIR / "liam_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Written diagnostics → {stats_path}")

    print("\n" + "=" * 60)
    print("Done.")
    print(f"  liam_real.jsonl          : {len(real_pairs)} pairs")
    print(f"  liam_real_augmented.jsonl: {len(real_aug_pairs)} pairs")
    print("=" * 60)


if __name__ == "__main__":
    main()