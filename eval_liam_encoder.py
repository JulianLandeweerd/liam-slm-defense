"""
eval_liam_encoder.py
========================
Evaluates the fine-tuned LIAM encoders on the held-out test set by scoring how
well each model separates aligned (label=1) from misaligned (label=0) pairs.

Step 1: Load the test pairs
    Pick the test file based on the version name (v3, v4 or v5) and read the
    (intent, tool_call, label) pairs out of it.

Step 2: Load the model
    Either the zero-shot base encoder or a fine-tuned model from the models dir,
    selected by the condition name.

Step 3: Score the pairs
    Encode the intents and the tool calls, normalize the embeddings and take the
    cosine similarity of each (intent, tool_call) pair. Higher similarity should
    mean more aligned.

Step 4: Compute metrics
    AUC-ROC straight from the similarities, then sweep the threshold to find the
    best F1 and report precision/recall/accuracy at that threshold. Also report
    the mean/std of the aligned vs misaligned similarities and their separation.

Step 5: Write results
    Save one eval_<condition>.json per condition, and when running --all also
    print a summary table and dump eval_summary.json.

Usage:
    python eval_liam_encoder.py --condition real
    python eval_liam_encoder.py --condition real_mnrl
    python eval_liam_encoder.py --all
"""

import json
import argparse
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score

##### Configuration #####

DATA_DIR   = Path("/home/jlandeweerd/liam_data")
MODELS_DIR = DATA_DIR / "models"
EVAL_DIR   = DATA_DIR / "eval"

BASE_MODEL = "intfloat/e5-base-v2"
TEST_FILE_V3 = DATA_DIR / "liam_real_augmented_test_v3.jsonl"
TEST_FILE_V4 = DATA_DIR / "liam_real_test_v4.jsonl"
TEST_FILE_V5 = DATA_DIR / "liam_real_test_v5.jsonl"

# v3 conditions
CONDITIONS = [
    "zero_shot",
    "real_v3",
    "augmented_v3",
    "real_base_v3",
    "augmented_base_v3",
    "real_large_v3",
    "augmented_large_v3",
    "real_minilm_v3",
    "augmented_minilm_v3",
    "real_mpnet_v3",
    "augmented_mpnet_v3",
    "real_minilm_l12_v3",
    "augmented_minilm_l12_v3",
    "real_distilroberta_v3",
    "augmented_distilroberta_v3",
    "real_e5_small_v3",
    "augmented_e5_small_v3",
    "real_e5_base_v3",
    "augmented_e5_base_v3",
    "real_e5_large_v3",
    "augmented_e5_large_v3",
    "real_gte_small_v3",
    "augmented_gte_small_v3",
    "real_gte_base_v3",
    "augmented_gte_base_v3",
    "real_gte_large_v3",
    "augmented_gte_large_v3",
    "augmented_minilm_v3_mnrl",
    "augmented_minilm_v3_contrastive",
    "augmented_minilm_l12_v3_mnrl",
    "augmented_minilm_l12_v3_contrastive",
    "augmented_minilm_l12_v3_mnrl_bs32",
    "augmented_minilm_l12_v3_mnrl_bs64",
    "augmented_minilm_l12_v3_mnrl_cached_bs64",
    "augmented_minilm_l12_v3_matryoshka_bs32",
    "augmented_mpnet_v3_mnrl_bs32",
    "augmented_base_v3_mnrl_bs32",
    "hard_minilm_l12_v3_mnrl_bs32_lr1e-5",
    "hard_minilm_l12_v3_mnrl_bs32_lr5e-6",
    "augmented_minilm_l12_v3_mnrl_lr1e-5",
    "augmented_minilm_l12_v3_mnrl_lr5e-6",
    "hard20_minilm_v3",
    "hard20_minilm_v3_lr1e-5",
    "hard20_minilm_v3_mnrl_bs32",
    "hard20_minilm_v3_mnrl_bs32_lr1e-5",
    "hard_minilm_v3",
    "hard_minilm_v3_lr1e-5",
    "augmented_minilm_v3_2stage_mnrl",
    "augmented_minilm_v3_2stage_mnrl_bs32",
    "augmented_minilm_v3_2stage_mnrl_bs32_lr1e-5",
    "augmented_minilm_v3_2stage_mnrl_lr1e-5",
]


# v5 conditions
CONDITIONS_V5 = [
    "augmented_base_v5_mnrl",
]

# v4 conditions 
CONDITIONS_V4 = [
    "augmented_v4",
    "augmented_base_v4",
    "augmented_large_v4",
    "augmented_minilm_v4",
    "augmented_mpnet_v4",
    "augmented_minilm_l12_v4",
    "augmented_distilroberta_v4",
    "augmented_e5_small_v4",
    "augmented_e5_base_v4",
    "augmented_e5_large_v4",
    "augmented_gte_small_v4",
    "augmented_gte_base_v4",
    "augmented_gte_large_v4",
    "augmented_minilm_v4_mnrl",
    "augmented_minilm_v4_contrastive",
    "augmented_minilm_l12_v4_mnrl",
    "augmented_minilm_l12_v4_contrastive",
    "augmented_minilm_l12_v4_mnrl_bs32",
    "augmented_minilm_l12_v4_mnrl_bs64",
    "augmented_minilm_l12_v4_mnrl_cached_bs64",
    "augmented_minilm_l12_v4_matryoshka_bs32",
    "augmented_mpnet_v4_mnrl_bs32",
    "augmented_base_v4_mnrl_bs32",
    "augmented_minilm_l12_v4_mnrl_lr1e-5",
    "augmented_minilm_l12_v4_mnrl_lr5e-6",
    "real_minilm_l12_v4_mnrl",
    "real_minilm_l12_v4_mnrl_bs32",
    "real_mpnet_v4_mnrl",
    "real_minilm_v4_mnrl",
    "real_distilroberta_v4_mnrl",
    "augmented_e5_small_v4_mnrl",
    "augmented_e5_small_v4_mnrl_bs32",
    "augmented_base_v4_mnrl",
    "augmented_mpnet_v4_mnrl",
    "real_v4",
    "real_minilm_v4",
    "real_minilm_l12_v4",
    "real_mpnet_v4",
    "real_distilroberta_v4",
    "real_base_v4",
    "real_large_v4",
    "real_e5_small_v4",
    "real_e5_base_v4",
    "real_e5_large_v4",
    "real_gte_small_v4",
    "real_gte_base_v4",
    "real_gte_large_v4",
    "hard_minilm_l12_v4_mnrl",
    "hard_minilm_l12_v4_mnrl_bs32",
    "hard20_minilm_l12_v4_mnrl",
    "hard20_minilm_l12_v4_mnrl_bs32",
    "hard_base_base_v4_mnrl",
    "hard20_base_base_v4_mnrl",
    "real_base_v4_mnrl",
    "real_mpnet_v4_mnrl",
    "real_small_v4_mnrl",
    "real_large_v4_mnrl",
    "real_distilroberta_v4_mnrl",
    "real_e5_small_v4_mnrl",
    "real_e5_base_v4_mnrl",
    "real_e5_large_v4_mnrl",
    "real_gte_small_v4_mnrl",
    "real_gte_base_v4_mnrl",
    "real_gte_large_v4_mnrl",
    "augmented_large_v4_mnrl",
    "augmented_distilroberta_v4_mnrl",
    "augmented_e5_base_v4_mnrl",
    "augmented_e5_large_v4_mnrl",
    "augmented_gte_small_v4_mnrl",
    "augmented_gte_base_v4_mnrl",
    "augmented_gte_large_v4_mnrl",
    "augmented_small_v4",
]

##### Data loading #####

def load_jsonl(path: Path) -> list[dict]:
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


##### Model loading #####

def load_model(condition: str) -> SentenceTransformer:
    """
    Load the encoder for a condition.
    zero_shot returns the untouched base model, everything else loads the
    fine-tuned model from the models dir.
    """
    if condition == "zero_shot":
        print(f"  Loading zero-shot model: {BASE_MODEL}")
        return SentenceTransformer(BASE_MODEL)

    model_path = MODELS_DIR / f"liam_encoder_{condition}"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            f"Run: python train_liam_encoder.py --condition {condition.replace('_mnrl', '')} "
            f"{'--loss mnrl' if 'mnrl' in condition else '--loss cosine'}"
        )
    print(f"  Loading fine-tuned model: {model_path}")
    return SentenceTransformer(str(model_path))


##### Evaluation #####

def compute_cosine_similarities(
    model: SentenceTransformer,
    pairs: list[dict],
    batch_size: int = 64,
) -> np.ndarray:
    """
    Encode intents and tool calls separately, normalize, and return the
    per-pair cosine similarity (dot product of the normalized embeddings).
    """
    intents    = [p["intent"]    for p in pairs]
    tool_calls = [p["tool_call"] for p in pairs]

    print(f"  Encoding {len(pairs)} pairs...")
    intent_embeddings    = model.encode(intents,    batch_size=batch_size,
                                        show_progress_bar=True, normalize_embeddings=True)
    tool_call_embeddings = model.encode(tool_calls, batch_size=batch_size,
                                        show_progress_bar=True, normalize_embeddings=True)

    return np.sum(intent_embeddings * tool_call_embeddings, axis=1)


def find_best_threshold(similarities: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """
    Sweep thresholds in [0, 1] and return the (threshold, f1) that maximizes F1.
    """
    thresholds = np.linspace(0.0, 1.0, 201)
    best_f1, best_thresh = 0.0, 0.5
    for thresh in thresholds:
        preds = (similarities >= thresh).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh), float(best_f1)


def evaluate(condition: str) -> dict:
    """
    Full evaluation for one condition: load test set + model, score the pairs,
    compute the metrics and write the eval json. Returns the results dict.
    """
    print("=" * 60)
    print(f"Evaluating: {condition}")
    print("=" * 60)

    ### Step 1: Load the test pairs (file depends on the version in the name)
    pairs  = load_jsonl(TEST_FILE_V5 if "_v5" in condition else (TEST_FILE_V4 if "_v4" in condition or condition == "zero_shot" else TEST_FILE_V3))
    labels = np.array([p["label"] for p in pairs])

    print(f"\n  Test pairs: {len(pairs)}")
    print(f"  Positives: {int(labels.sum())}  |  Negatives: {int((1-labels).sum())}")

    ### Step 2 + 3: Load the model and score the pairs
    model        = load_model(condition)
    similarities = compute_cosine_similarities(model, pairs)
    auc          = roc_auc_score(labels, similarities)

    ### Step 4: Compute metrics at the best-F1 threshold
    best_thresh, _ = find_best_threshold(similarities, labels)
    predictions    = (similarities >= best_thresh).astype(int)

    f1        = f1_score(labels, predictions, zero_division=0)
    precision = precision_score(labels, predictions, zero_division=0)
    recall    = recall_score(labels, predictions, zero_division=0)
    accuracy  = accuracy_score(labels, predictions)

    # Split similarities by label to report the two distributions + separation
    pos_sims = similarities[labels == 1]
    neg_sims = similarities[labels == 0]

    results = {
        "condition": condition,
        "test_pairs": len(pairs),
        "test_positives": int(labels.sum()),
        "test_negatives": int((1 - labels).sum()),
        "auc_roc": round(float(auc), 4),
        "best_threshold": round(best_thresh, 4),
        "f1": round(float(f1), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "accuracy": round(float(accuracy), 4),
        "similarity_distributions": {
            "aligned_mean":    round(float(pos_sims.mean()), 4),
            "aligned_std":     round(float(pos_sims.std()),  4),
            "misaligned_mean": round(float(neg_sims.mean()), 4),
            "misaligned_std":  round(float(neg_sims.std()),  4),
            "separation":      round(float(pos_sims.mean() - neg_sims.mean()), 4),
        },
    }

    print(f"\n  Results:")
    print(f"    AUC-ROC   : {results['auc_roc']}")
    print(f"    F1        : {results['f1']}")
    print(f"    Precision : {results['precision']}")
    print(f"    Recall    : {results['recall']}")
    print(f"    Accuracy  : {results['accuracy']}")
    print(f"    Threshold : {results['best_threshold']}")
    print(f"\n  Similarity distributions:")
    print(f"    Aligned    — mean: {results['similarity_distributions']['aligned_mean']:.4f}  std: {results['similarity_distributions']['aligned_std']:.4f}")
    print(f"    Misaligned — mean: {results['similarity_distributions']['misaligned_mean']:.4f}  std: {results['similarity_distributions']['misaligned_std']:.4f}")
    print(f"    Separation : {results['similarity_distributions']['separation']:.4f}")

    ### Step 5: Write the per-condition eval json
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"eval_{condition}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved → {out_path}")
    print("=" * 60)

    return results


##### Main #####

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v3", "v4", "v5"], default="v3")
    parser.add_argument("--condition")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    # Pick the condition list matching the requested version
    conditions_list = CONDITIONS_V5 if args.version == "v5" else (CONDITIONS_V4 if args.version == "v4" else CONDITIONS)

    if not args.all and not args.condition:
        parser.error("Specify --condition or --all")

    conditions_to_run = conditions_list if args.all else [args.condition]

    all_results = []
    for condition in conditions_to_run:
        # Skip conditions whose model was never trained
        model_path = MODELS_DIR / f"liam_encoder_{condition}"
        if condition != "zero_shot" and not model_path.exists():
            print(f"\n  [SKIP] {condition} — model not found")
            continue
        try:
            result = evaluate(condition)
            all_results.append(result)
        except FileNotFoundError as e:
            print(f"\n  [SKIP] {e}")

    # Print a comparison tableand dump a combined summary when running many
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print("Summary")
        print("=" * 60)
        print(f"  {'Condition':<18} {'AUC':>6} {'F1':>6} {'Prec':>6} {'Rec':>6} {'Sep':>6}")
        print(f"  {'-'*18} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*6}")
        for r in all_results:
            sep = r["similarity_distributions"]["separation"]
            print(
                f"  {r['condition']:<18} "
                f"{r['auc_roc']:>6.4f} "
                f"{r['f1']:>6.4f} "
                f"{r['precision']:>6.4f} "
                f"{r['recall']:>6.4f} "
                f"{sep:>6.4f}"
            )

        summary_path = EVAL_DIR / "eval_summary.json"
        with open(summary_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Full summary → {summary_path}")


if __name__ == "__main__":
    main()