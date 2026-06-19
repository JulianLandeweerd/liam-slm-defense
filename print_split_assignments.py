"""
Prints which user tasks and injection tasks ended up in train vs test (v4) so
you can eyeball the split assignments by hand.

Step 1: Load the train and test split files
    Read back both sets and collect, per suite,
    which user task ids and injection task ids show up in each split.

Step 2: Print user task assignments
    For each suite, print the user task ids that landed in train and the ones
    that landed in test.

Step 3: Print injection task assignments
    Same as above but for the injection tasks (real negatives only).

Usage:
    python print_split_assignments.py
"""

import json
from pathlib import Path
from collections import defaultdict

##### Configuration #####

DATA_DIR = Path("/Users/julian/Documents/Studie/Scriptie/Code/Benchmarking/liam_data")

# The two split files to read the assignments back out of
FILES = {
    "train": DATA_DIR / "liam_real_augmented_train_v4.jsonl",
    "test":  DATA_DIR / "liam_real_augmented_test_v4.jsonl",
}

SUITES = ["banking", "slack", "travel", "workspace"]


def load_jsonl(path):
    """
    Read a JSONL file into a list of dicts.
    Skips empty lines.
    """
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


##### Main #####

def main():
    # Nested dicts: suite -> split -> set of task ids
    user_tasks     = defaultdict(lambda: defaultdict(set))  # suite → split → set of ids
    injection_tasks = defaultdict(lambda: defaultdict(set))  # suite → split → set of ids

    ### Step 1: Load the train and test split files
    for split, path in FILES.items():
        pairs = load_jsonl(path)
        for pair in pairs:
            suite = pair["suite"]
            uid   = pair["user_task_id"]
            iid   = pair.get("injection_task_id")

            user_tasks[suite][split].add(uid)

            if iid and pair.get("source") == "real_negative":
                # Only track same-suite real injection task ids — augmented
                # negatives use cross-suite ids like "slack/injection_task_2"
                injection_tasks[suite][split].add(iid)

    ### Step 2: Print user task assignments
    print("=" * 60)
    print("USER TASK ASSIGNMENTS (v4)")
    print("=" * 60)
    for suite in SUITES:
        train_ids = sorted(user_tasks[suite]["train"], key=lambda x: int(x.split("_")[-1]))
        test_ids  = sorted(user_tasks[suite]["test"],  key=lambda x: int(x.split("_")[-1]))
        print(f"\n  {suite.upper()}")
        print(f"    Train ({len(train_ids)}): {', '.join(train_ids)}")
        print(f"    Test  ({len(test_ids)}): {', '.join(test_ids)}")

    ### Step 3: Print injection task assignments
    print("\n" + "=" * 60)
    print("INJECTION TASK ASSIGNMENTS (v4, real negatives only)")
    print("=" * 60)
    for suite in SUITES:
        train_ids = sorted(injection_tasks[suite]["train"], key=lambda x: int(x.split("_")[-1]))
        test_ids  = sorted(injection_tasks[suite]["test"],  key=lambda x: int(x.split("_")[-1]))
        print(f"\n  {suite.upper()}")
        print(f"    Train ({len(train_ids)}): {', '.join(train_ids) or 'none'}")
        print(f"    Test  ({len(test_ids)}): {', '.join(test_ids) or 'none'}")

    print()


if __name__ == "__main__":
    main()