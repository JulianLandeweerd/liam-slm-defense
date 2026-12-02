# LIAM — Lightweight Intent-Aware Monitor

Code for my bachelor thesis *Detecting Intent Drift in Locally Deployed SLM Agents via Intent-Aware Monitoring* (Julian R. H. Landeweerd, University of Amsterdam, 2026).

LIAM is a small encoder-based defense for tool-using LLM agents. The idea is simple: if an agent is doing what the user asked, its tool calls should be semantically close to the user's intent. If it's been hijacked, they won't be. LIAM fine-tunes a sentence encoder to detect this gap and blocks traces where the cosine similarity between the intent and any tool call drops below a threshold.

**Result:** on the AgentDojo benchmark, a fine-tuned 109M-parameter encoder (`BAAI/bge-base-en-v1.5`, MNRL loss) reduces the attack success rate on Qwen3.5 9B from 35.2% to 2.0%. The encoder is small enough to run next to the agent on a laptop. Qwen2.5 7B and Llama 3.1 8B are also evaluated, on both AgentDojo and AgentDyn.

The repo contains everything: building the training data from AgentDojo traces, splitting it without leakage, fine-tuning encoders, evaluating them, and running the full defense comparison against Spotlighting, Tool Filter, and PIGuard.

---

## Running the pipeline

The scripts are meant to be run in order. Outputs go into `~/liam_data/` and are picked up by the next step. AgentDojo traces are read from `~/AgentDojoBenchmark/` and AgentDyn traces from `~/runs_agentdyn_*/`. If your layout differs, change `BASE_DIR`, `DATA_DIR`, `OUTPUT_DIR` and the `runs_agentdyn_*` paths at the top of each script.

```bash
# 1. Extract (intent, tool_call, label) pairs from AgentDojo traces
python build_liam_dataset_final.py

# 2. Split 50/50 on both user task and injection task (leak-free)
python split_liam_dataset_final.py

# 3. Optional: sanity-check the split assignments
python print_split_assignments.py

# 4. Fine-tune an encoder
python train_liam_encoder.py --condition augmented --model gte_base --version v4
python train_liam_encoder.py --condition augmented --model minilm_l12 --loss mnrl --batch_size 32 --version v4

# 5. Evaluate (single run or full sweep)
python eval_liam_encoder.py --condition augmented_gte_base_v4 --version v4
python eval_liam_encoder.py --all --version v4

# 6. Simulate blocking across thresholds on AgentDojo and AgentDyn traces
python simulate_liam_threshold.py --model all --encoder all

# 7. Compare against baseline defenses
python defense_comparison.py
```

---

## What each script does

| Script | What it does |
|---|---|
| `build_liam_dataset_final.py` | Extracts positive pairs from successful no-attack traces and negative pairs from hijacked traces. Also builds cross-injection augmented negatives. |
| `split_liam_dataset_final.py` | Splits the data so no injection task appears in both train and test. Augmented negatives are regenerated per split. |
| `print_split_assignments.py` | Prints which tasks landed in which split per suite. |
| `train_liam_encoder.py` | Fine-tunes a sentence encoder (BGE, MiniLM, MPNet, DistilRoBERTa, E5, GTE) with a choice of loss (cosine, contrastive, MNRL, Matryoshka). |
| `eval_liam_encoder.py` | Reports AUC-ROC, best-F1 threshold, precision/recall/accuracy, similarity distributions and their separation. |
| `simulate_liam_threshold.py` | Sweeps blocking thresholds on AgentDojo and AgentDyn traces and reports ASR, Utility, alt-Utility and false-positive rate per suite. |
| `defense_comparison.py` | Prints the per-model comparison table for all defenses. |
| `liam_latency.py` | Measures LIAM's encoding and scoring overhead per tool call and per session, as a percentage of SLM inference time. |
| `LM_latency.py` | Measures SLM inference latency against a running vLLM server on port 8000. |

---

## Data layout

```
liam_data/
├── liam_real.jsonl
├── liam_real_augmented.jsonl
├── liam_stats.json
├── liam_real_train_v4.jsonl
├── liam_real_test_v4.jsonl
├── liam_real_augmented_train_v4.jsonl
├── liam_real_augmented_test_v4.jsonl
├── liam_split_stats_v4.json
├── models/
└── eval/
```

---

## Requirements

```
pip install torch sentence-transformers scikit-learn numpy requests
```

Traces from AgentDojo and AgentDyn need to be generated separately and placed in the `vllm_parsed/` directories referenced in each script.
