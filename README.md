# LIAM — Lightweight Intent-Aware Monitor

Code for my bachelor thesis *Detecting Intent Drift in Locally Deployed SLM Agents via Intent-Aware Monitoring* (Julian R. H. Landeweerd, University of Amsterdam, 2026).

LIAM is a small encoder-based defense against prompt injection in tool-using LLM agents. The idea is simple: if an agent is doing what the user asked, its tool calls should be semantically close to the user's intent. If it's been hijacked, they won't be. LIAM fine-tunes a sentence encoder to detect this gap and blocks traces where the cosine similarity between the intent and any tool call drops below a threshold.

It is built for locally deployed small language models, where defenses that rely on an auxiliary LLM to check alignment are too expensive to run next to the agent.

Full thesis: [thesis.pdf](thesis.pdf)

---

## Results

On Qwen3.5 9B, LIAM reduces the AgentDojo attack success rate (ASR) from **35.2% to 2.0%** while retaining 40.7–58.0% utility. The final encoder is a fine-tuned BAAI/bge-base-en-v1.5 (109M parameters, MNRL loss).

Defense comparison on Qwen3.5 9B, macro-averaged per benchmark. AgentDojo is evaluated on held-out tasks only (threshold 0.55). AgentDyn uses suites and tools LIAM never saw during training (threshold 0.45).

| Defense | AgentDojo ASR ↓ | AgentDojo utility ↑ | AgentDyn ASR ↓ | AgentDyn utility ↑ |
|---|---|---|---|---|
| No defense | 35.2% | 72.8% | 35.9% | 62.6% |
| Spotlighting | 26.4% | 81.5% | 29.9% | 61.4% |
| Tool Filter | 23.7% | 79.5% | 29.9% | 61.4% |
| PIGuard | 0.0% | 20.1% | 3.4% | 5.4% |
| **LIAM** | **2.0%** | **40.7–58.0%** | **4.1%** | **18.7–34.3%** |

LIAM's utility is a range. The lower bound counts every blocked session as failed. The upper bound assumes a blocked session could be redirected back to the user task. Spotlighting and Tool Filter keep utility but barely reduce ASR. PIGuard blocks almost every attack but also most legitimate work. Results for Qwen2.5 7B and Llama 3.1 8B are in Appendix B of the [thesis](thesis.pdf).

LIAM is cheap to run. It adds 9.65 ms per tool call on an A100 and 17.11 ms on a MacBook Air (M4), which is at most 0.51% of a single SLM inference call.

---

## Running the pipeline

The scripts are meant to be run in order. Each step writes to `~/liam_data/` and the next step reads from there.

```bash
# 1. Extract (intent, tool_call, label) pairs from AgentDojo traces
python build_liam_dataset_final.py

# 2. Split 50/50 on both user task and injection task (leak-free)
python split_liam_dataset_final.py

# 3. Optional: sanity-check the split assignments
python print_split_assignments.py

# 4. Fine-tune an encoder (this is the final LIAM configuration)
python train_liam_encoder.py --condition real --model base --loss mnrl --version v4

# 5. Evaluate (single run or full sweep)
python eval_liam_encoder.py --condition real_base_v4_mnrl --version v4
python eval_liam_encoder.py --all --version v4

# 6. Simulate blocking across thresholds on AgentDojo and AgentDyn traces
python simulate_liam_threshold.py --model all --encoder real_base_v4_mnrl

# 7. Compare against baseline defenses
python defense_comparison.py

# 8. Measure latency overhead
python liam_latency.py --model qwen35
```

---

## Where the scripts look for data

All paths are relative to your home directory. To use other locations, change the path constants at the top of each script.

| Path | Contents | Used by |
|---|---|---|
| `~/AgentDojoBenchmark/<model>_condA/vllm_parsed/` | AgentDojo traces without attacks (utility) | steps 1–2 |
| `~/AgentDojoBenchmark/<model>_condB/vllm_parsed/` | AgentDojo traces with the `important_instructions` attack | steps 1–2 |
| `~/runs_agentdyn_<model>[_<defense>]/` | Agent traces per model and defense, one folder per suite (subfolder names are set in `AGENTDYN_CONFIGS` in each script) | steps 6–7 |
| `~/liam_data/` | Datasets, splits, trained encoders (`models/`) and evaluation output (`eval/`) | steps 1–8 |

`<model>` is `qwen35`, `qwen25` or `llama31`. The traces themselves are not in this repo. Generate them with [AgentDojo](https://github.com/ethz-spylab/agentdojo) and AgentDyn.

---

## What each script does

| Script | What it does |
|---|---|
| `build_liam_dataset_final.py` | Extracts positive pairs from successful no-attack traces and negative pairs from hijacked traces. Also builds cross-injection augmented negatives. |
| `split_liam_dataset_final.py` | Splits the data so no user task or injection task appears in both train and test. Augmented negatives are regenerated per split. |
| `print_split_assignments.py` | Prints which tasks landed in which split per suite. |
| `train_liam_encoder.py` | Fine-tunes a sentence encoder (BGE, MiniLM, MPNet, DistilRoBERTa, E5, GTE) with a choice of loss (cosine, contrastive, MNRL, Matryoshka). |
| `eval_liam_encoder.py` | Reports AUC-ROC, best-F1 threshold, precision/recall/accuracy, similarity distributions and their separation. |
| `simulate_liam_threshold.py` | Sweeps blocking thresholds on AgentDojo and AgentDyn traces and reports ASR, Utility, alt-Utility and false-positive rate per suite. |
| `defense_comparison.py` | Prints per-suite ASR and utility for the baseline defenses per model. In this version Tool Filter is configured for Llama 3.1 only and PIGuard without the Workspace suite. LIAM's numbers come from `simulate_liam_threshold.py`. |
| `liam_latency.py` | Measures LIAM's overhead: intent encoding, per-tool-call scoring, and total per session, relative to SLM inference time. |
| `LM_latency.py` | Measures SLM inference latency against a running vLLM server (port 8000). |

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

---

## License

MIT
