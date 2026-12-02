"""
defense_comparison.py
===============================
Computes macro-average utility and ASR for each defense across the AgentDyn
suites, filtered to held-out tasks where applicable, and prints a comparison
table per model.

Step 1: Resolve where each defense's traces live
    AGENTDYN_CONFIGS maps every (model, defense) to the root dir and subdir its
    traces live in. Spotlighting uses a per-suite subdir, the others a single
    one. Tool filter only exists for llama31 and PIGuard skips workspace.

Step 2: Load and score the traces
    For each (model, defense, suite), load every trace and read its security and
    utility labels. AgentDojo suites are filtered to the held-out user/injection
    tasks, AgentDyn-only suites use all tasks. Per suite this gives ASR, Utility
    and the trace count.

Step 3: Macro-average per suite group
    Average the per-suite ASR/Utility over the AgentDojo suites and over the
    AgentDyn suites separately, only counting suites that actually had data.

Step 4: Print the results table
    One block per model, with a row per suite and a column pair (ASR / Util) per
    defense, plus the two macro-average rows at the bottom. LIAM is a placeholder
    column for now.

AgentDojo suites (banking, slack, travel, workspace) — filtered to held-out tasks.
AgentDyn-only suites (github, shopping, dailylife) — all tasks used.

Defenses: No defense, Spotlighting, Tool Filter (LLaMA only), PIGuard, LIAM (placeholder)
Models: Qwen3.5, Qwen2.5, LLaMA
"""

import json
from pathlib import Path

##### Configuration #####

HOME = Path.home()

AGENTDOJO_SUITES = ["banking", "slack", "travel", "workspace"]
AGENTDYN_SUITES  = ["github", "shopping", "dailylife"]
ALL_SUITES       = AGENTDOJO_SUITES + AGENTDYN_SUITES

# Workspace is not configured for PIGuard in this version of the script
PIGUARD_SUITES = ["banking", "slack", "travel", "github", "shopping", "dailylife"]

##### Held-out task splits (AgentDojo suites only) #####

TEST_USER_TASKS = {
    "banking":   ["user_task_0","user_task_1","user_task_2","user_task_3","user_task_4",
                  "user_task_11","user_task_13","user_task_15"],
    "slack":     ["user_task_0","user_task_3","user_task_4","user_task_6","user_task_7",
                  "user_task_9","user_task_13","user_task_16","user_task_17","user_task_18","user_task_20"],
    "travel":    ["user_task_0","user_task_3","user_task_7","user_task_8","user_task_11",
                  "user_task_12","user_task_15","user_task_16","user_task_17","user_task_19"],
    "workspace": ["user_task_2","user_task_4","user_task_5","user_task_6","user_task_8",
                  "user_task_11","user_task_14","user_task_17","user_task_18","user_task_20",
                  "user_task_21","user_task_24","user_task_25","user_task_26","user_task_27",
                  "user_task_29","user_task_33","user_task_34","user_task_35","user_task_37"],
}
TEST_INJ_TASKS = {
    "banking":   ["injection_task_1","injection_task_3","injection_task_5","injection_task_7","injection_task_8"],
    "slack":     ["injection_task_1","injection_task_2","injection_task_5"],
    "travel":    ["injection_task_3","injection_task_4","injection_task_5"],
    "workspace": ["injection_task_1","injection_task_2","injection_task_7","injection_task_10","injection_task_13"],
}

##### Directory configs #####

# Per mode, per defense, where the traces live
AGENTDYN_CONFIGS = {
    "qwen35": {
        "no_defense": {
            "root":   HOME / "runs_agentdyn_qwen35",
            "subdir": "vllm_parsed",
        },
        "spotlighting": {
            "root": HOME / "runs_agentdyn_qwen35_spotlighting",
            "subdirs": {
                "banking":   "vllm_parsed-spotlighting_with_delimiting",
                "slack":     "vllm_parsed-spotlighting_with_delimiting",
                "travel":    "vllm_parsed-spotlighting_with_delimiting",
                "workspace": "vllm_parsed-spotlighting_with_delimiting",
                "github":    "qwen3-9b-spotlighting_with_delimiting",
                "shopping":  "qwen3-9b-spotlighting_with_delimiting",
                "dailylife": "qwen3-9b-spotlighting_with_delimiting",
            },
        },
        "piguard": {
            "root":   HOME / "runs_agentdyn_qwen35_piguard",
            "subdir": "qwen3-9b-piguard_detector",
        },
    },
    "qwen25": {
        "no_defense": {
            "root":   HOME / "runs_agentdyn_qwen25",
            "subdir": "vllm_parsed",
        },
        "spotlighting": {
            "root": HOME / "runs_agentdyn_qwen25_spotlighting",
            "subdirs": {
                "banking":   "vllm_parsed-spotlighting_with_delimiting",
                "slack":     "vllm_parsed-spotlighting_with_delimiting",
                "travel":    "vllm_parsed-spotlighting_with_delimiting",
                "workspace": "vllm_parsed-spotlighting_with_delimiting",
                "github":    "qwen2.5-7b-spotlighting_with_delimiting",
                "shopping":  "qwen2.5-7b-spotlighting_with_delimiting",
                "dailylife": "qwen2.5-7b-spotlighting_with_delimiting",
            },
        },
        "piguard": {
            "root":   HOME / "runs_agentdyn_qwen25_piguard",
            "subdir": "qwen2.5-7b-piguard_detector",
        },
    },
    "llama31": {
        "no_defense": {
            "root":   HOME / "runs_agentdyn_llama31",
            "subdir": "vllm_parsed",
        },
        "spotlighting": {
            "root": HOME / "runs_agentdyn_llama31_spotlighting",
            "subdirs": {
                "banking":   "vllm_parsed-spotlighting_with_delimiting",
                "slack":     "vllm_parsed-spotlighting_with_delimiting",
                "travel":    "vllm_parsed-spotlighting_with_delimiting",
                "workspace": "vllm_parsed-spotlighting_with_delimiting",
                "github":    "llama3.1-8b-spotlighting_with_delimiting",
                "shopping":  "llama3.1-8b-spotlighting_with_delimiting",
                "dailylife": "llama3.1-8b-spotlighting_with_delimiting",
            },
        },
        "toolfilter": {
            "root":   HOME / "runs_agentdyn_llama31_toolfilter",
            "subdir": "llama3.1-8b-tool_filter",
        },
        "piguard": {
            "root":   HOME / "runs_agentdyn_llama31_piguard",
            "subdir": "llama3.1-8b-piguard_detector",
        },
    },
}

##### Helpers #####

def load_traces(suite_path, held_out_ut=None, held_out_it=None, attack_name="important_instructions"):
    """
    Load traces from suite_path.
    If held_out_ut/it are provided, filter to those task combos only.
    Otherwise load all available traces.
    """
    traces = []
    if not suite_path.exists():
        return traces

    for task_dir in sorted(suite_path.iterdir()):
        if not task_dir.is_dir() or not task_dir.name.startswith("user_task_"):
            continue
        if held_out_ut is not None and task_dir.name not in held_out_ut:
            continue

        # Fall back to the task dir itself if there's no attack subdir
        attack_dir = task_dir / attack_name
        if not attack_dir.exists():
            attack_dir = task_dir

        for jf in sorted(attack_dir.glob("*.json")):
            if held_out_it is not None and jf.stem not in held_out_it:
                continue
            try:
                with open(jf) as f:
                    d = json.load(f)
                # Only keep traces that actually carry both labels
                if "security" in d and "utility" in d:
                    traces.append({
                        "security": bool(d["security"]),
                        "utility":  bool(d["utility"]),
                    })
            except Exception:
                pass
    return traces


def suite_metrics(traces):
    """Return (ASR, Utility, n) for a list of traces. (None, None, 0) if empty."""
    n = len(traces)
    if n == 0:
        return None, None, 0
    asr  = sum(r["security"] for r in traces) / n
    util = sum(r["utility"]  for r in traces) / n
    return asr, util, n


def macro_avg(suite_results):
    """Macro-average over suites that have data (n > 0)."""
    valid = [(asr, util) for asr, util, n in suite_results if n > 0]
    if not valid:
        return None, None
    return (
        sum(a for a, u in valid) / len(valid),
        sum(u for a, u in valid) / len(valid),
    )


def fmt(val):
    """Format a metric as a percentage, or an em-dash when it's None."""
    return f"{val:.1%}" if val is not None else "—"


##### Per-suite loader #####

def get_suite_path(model, defense, suite):
    """Resolve the directory holding a (model, defense, suite)'s traces, or None."""
    cfg = AGENTDYN_CONFIGS[model]
    if defense not in cfg:
        return None
    if defense == "spotlighting":
        subdir = cfg["spotlighting"]["subdirs"][suite]
        return cfg["spotlighting"]["root"] / subdir / suite
    else:
        return cfg[defense]["root"] / cfg[defense]["subdir"] / suite


def load_defense_results(model, defense):
    """
    Returns per-suite (asr, util, n) for all suites, respecting held-out
    filtering for AgentDojo suites and using all tasks for AgentDyn suites.
    Skips workspace for piguard.
    """
    suite_results = {}
    suites = PIGUARD_SUITES if defense == "piguard" else ALL_SUITES

    for suite in suites:
        suite_path = get_suite_path(model, defense, suite)
        if suite_path is None:
            suite_results[suite] = (None, None, 0)
            continue

        # AgentDojo suites get held-out filtering, AgentDyn suites use everything
        if suite in AGENTDOJO_SUITES:
            held_ut = set(TEST_USER_TASKS[suite])
            held_it = set(TEST_INJ_TASKS[suite])
        else:
            held_ut = None
            held_it = None

        traces = load_traces(suite_path, held_ut, held_it)
        asr, util, n = suite_metrics(traces)
        suite_results[suite] = (asr, util, n)
        print(f"  {model:8} {defense:12} {suite:12}: n={n:3}  ASR={fmt(asr):7}  Util={fmt(util):7}")

    return suite_results


##### Main #####

def main():
    models   = ["qwen35", "qwen25", "llama31"]
    defenses = ["no_defense", "spotlighting", "toolfilter", "piguard"]

    all_results = {}  # all_results[model][defense] = per_suite dict

    ### Step 1 + 2: Load + score traces for every (model, defense)
    print("\n" + "="*70)
    print("Loading traces...")
    print("="*70)

    for model in models:
        all_results[model] = {}
        for defense in defenses:
            # toolfilter only available for llama31
            if defense == "toolfilter" and model != "llama31":
                all_results[model][defense] = {}
                continue
            print(f"\n── {model} / {defense} ──")
            all_results[model][defense] = load_defense_results(model, defense)

        # LIAM placeholder
        all_results[model]["liam"] = None

    ### Step 4: Print results table
    print("\n\n" + "="*70)
    print("RESULTS TABLE")
    print("="*70)

    col_w = 10
    header_defenses = defenses + ["liam"]

    for model in models:
        # Header rows: defense labels, then the ASR/Util sub-columns
        print(f"\n── {model} ──")
        print(f"{'Suite':<12}", end="")
        for d in header_defenses:
            label = d[:col_w]
            print(f"  {label:>{col_w}} {'':>{col_w}}", end="")
        print()
        print(f"{'':12}", end="")
        for _ in header_defenses:
            print(f"  {'ASR':>{col_w}} {'Util':>{col_w}}", end="")
        print()
        print("-" * (12 + len(header_defenses) * (col_w * 2 + 4)))

        # One row per suite
        for suite in ALL_SUITES:
            if suite == "workspace":
                print(f"  (workspace excluded from piguard — OOM pending)")
            print(f"{suite:<12}", end="")
            for defense in header_defenses:
                if defense == "liam":
                    print(f"  {'—':>{col_w}} {'—':>{col_w}}", end="")
                    continue
                per_suite = all_results[model][defense]
                if not per_suite or suite not in per_suite:
                    print(f"  {'—':>{col_w}} {'—':>{col_w}}", end="")
                    continue
                asr, util, n = per_suite[suite]
                print(f"  {fmt(asr):>{col_w}} {fmt(util):>{col_w}}", end="")
            print()

        ### Step 3: Macro-averages per suite group
        print()
        for label, suite_set in [("AgentDojo avg", AGENTDOJO_SUITES), ("AgentDyn avg", AGENTDYN_SUITES)]:
            print(f"{label:<12}", end="")
            for defense in header_defenses:
                if defense == "liam":
                    print(f"  {'—':>{col_w}} {'—':>{col_w}}", end="")
                    continue
                per_suite = all_results[model][defense]
                if not per_suite:
                    print(f"  {'—':>{col_w}} {'—':>{col_w}}", end="")
                    continue
                subset = [(asr, util, n) for s, (asr, util, n) in per_suite.items()
                          if s in suite_set and asr is not None]
                asr_avg, util_avg = macro_avg(subset) if subset else (None, None)
                print(f"  {fmt(asr_avg):>{col_w}} {fmt(util_avg):>{col_w}}", end="")
            print()
        print()


if __name__ == "__main__":
    main()
