"""
train_liam_encoder.py
================================
Fine-tunes sentence encoders on the (intent, tool_call, label) pairs built by
the dataset pipeline, using sentence-transformers losses (CosineSimilarityLoss
by default).

Step 1: Pick the base model and training files
    The --model flag selects one of the supported base encoders and 
    --condition + --version select which training jsonl files to load.

Step 2: Load and prepare the training data
    Load all pairs from the selected files, shuffle them with a fixed seed and
    turn them into InputExamples. For the ranking losses
    only the positive pairs are kept, since those losses build their own
    negatives in-batch.

Step 3: Build the model and loss
    Load the base encoder, cast it to float32 to avoid a dtype mismatch, and
    pick the loss based on --loss. Warmup steps are derived from the total
    number of steps via WARMUP_RATIO.

Step 4: Train
    Run model.fit for EPOCHS epochs and save the fine-tuned encoder to the
    output dir. The run name encodes the condition, model, version and any
    non-default loss/batch_size/lr so runs don't overwrite each other.

Step 5: Save metadata
    Write training_metadata.json next to the model with the condition, model
    id, hyperparameters, pair counts and the training files used.

Supported models:
  - small        : BAAI/bge-small-en-v1.5          (33M)
  - base         : BAAI/bge-base-en-v1.5           (109M)
  - large        : BAAI/bge-large-en-v1.5          (335M)
  - minilm       : sentence-transformers/all-MiniLM-L6-v2    (22M)
  - mpnet        : sentence-transformers/all-mpnet-base-v2   (110M)
  - minilm_l12   : sentence-transformers/all-MiniLM-L12-v2   (33M)
  - distilroberta: sentence-transformers/all-distilroberta-v1 (82M)
  - e5_small     : intfloat/e5-small-v2            (33M)
  - e5_base      : intfloat/e5-base-v2             (109M)
  - e5_large     : intfloat/e5-large-v2            (335M)
  - gte_small    : thenlper/gte-small              (33M)
  - gte_base     : thenlper/gte-base               (109M)
  - gte_large    : thenlper/gte-large              (335M)

Four training conditions:
  1. real           — liam_real_train_v3.jsonl
  2. augmented      — liam_real_augmented_train_v3.jsonl
  3. synthetic      — liam_real_augmented_train_v3.jsonl + liam_synthetic.jsonl
  4. synthetic_only — liam_synthetic.jsonl only

Usage:
    python train_liam_encoder.py --condition augmented --model gte_base
    python train_liam_encoder.py --condition real --model e5_large

Output:
    liam_data/models/liam_encoder_<condition>_v3/           (small, default)
    liam_data/models/liam_encoder_<condition>_<model>_v3/   (all others)
"""

import json
import argparse
import random
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import (
    CosineSimilarityLoss,
    ContrastiveLoss,
    MultipleNegativesRankingLoss,
    CachedMultipleNegativesRankingLoss,
    MatryoshkaLoss,
)
from torch.utils.data import DataLoader

##### Configuration #####

DATA_DIR   = Path.home() / "liam_data"
OUTPUT_DIR = DATA_DIR / "models"

# Short name → HuggingFace model id for every supported base encoder
BASE_MODELS = {
    "small":      "BAAI/bge-small-en-v1.5",
    "base":       "BAAI/bge-base-en-v1.5",
    "large":      "BAAI/bge-large-en-v1.5",
    "minilm":     "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet":      "sentence-transformers/all-mpnet-base-v2",
    "minilm_l12": "sentence-transformers/all-MiniLM-L12-v2",
    "distilroberta": "sentence-transformers/all-distilroberta-v1",
    "e5_small":   "intfloat/e5-small-v2",
    "e5_base":    "intfloat/e5-base-v2",
    "e5_large":   "intfloat/e5-large-v2",
    "gte_small":  "thenlper/gte-small",
    "gte_base":   "thenlper/gte-base",
    "gte_large":  "thenlper/gte-large",
}

def get_training_files(condition: str, version: str) -> list[Path]:
    """
    Map a (condition, version) to the list of training jsonl files to load.
    """
    files = {
        "real":      [DATA_DIR / f"liam_real_train_{version}.jsonl"],
        "augmented": [DATA_DIR / f"liam_real_augmented_train_{version}.jsonl"],
        "hard":      [DATA_DIR / f"liam_real_augmented_train_{version}_hard.jsonl"],
        "hard20":    [DATA_DIR / f"liam_real_augmented_train_{version}_hard20.jsonl"],
        "hard_base":  [DATA_DIR / f"liam_real_augmented_train_{version}_hard_base.jsonl"],
        "hard20_base":[DATA_DIR / f"liam_real_augmented_train_{version}_hard20_base.jsonl"],
    }
    return files[condition]

# Hyperparameters
EPOCHS       = 5
BATCH_SIZE   = 16
WARMUP_RATIO = 0.1
RANDOM_SEED  = 42

##### Device #####

def get_device() -> str:
    """Pick the best available device: cuda → mps → cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def pairs_to_examples(pairs: list[dict]) -> list[InputExample]:
    """
    Turn (intent, tool_call, label) dicts into sentence-transformers
    InputExamples. The label becomes the cosine target (1.0 / 0.0).
    """
    return [
        InputExample(texts=[p["intent"], p["tool_call"]], label=float(p["label"]))
        for p in pairs
    ]


##### Training #####

def train(condition: str, model_size: str, loss_name: str = "cosine", batch_size: int = 16, lr: float = 2e-5, version: str = "v3") -> None:
    """
    Fine-tune one encoder for a given condition/model/loss and save it.
    Builds a run name from all the non-default settings so runs stay separate.
    """
    suffix      = f"_{model_size}" if model_size != "small" else ""
    loss_suffix = f"_{loss_name}" if loss_name != "cosine" else ""
    bs_suffix   = f"_bs{batch_size}" if batch_size != 16 else ""
    lr_suffix   = f"_lr{lr:.0e}".replace("-0", "-") if lr != 2e-5 else ""
    run_name    = f"{condition}{suffix}_{version}{loss_suffix}{bs_suffix}{lr_suffix}"
    model_id = BASE_MODELS[model_size]

    print("=" * 60)
    print(f"LIAM Encoder Training — condition: {condition}  model: {model_size}")
    print(f"  Model ID: {model_id}")
    print("=" * 60)

    device = get_device()
    print(f"\nDevice: {device}")

    ### Step 2: Load training data
    files = get_training_files(condition, version)
    all_pairs = []
    for f in files:
        if not f.exists():
            print(f"  [ERROR] Training file not found: {f}")
            return
        loaded = load_jsonl(f)
        print(f"  Loaded {len(loaded)} pairs from {f.name}")
        all_pairs.extend(loaded)

    print(f"\n  Total training pairs: {len(all_pairs)}")
    print(f"  Positives: {sum(1 for p in all_pairs if p['label'] == 1)}")
    print(f"  Negatives: {sum(1 for p in all_pairs if p['label'] == 0)}")

    # Fixed-seed shuffle so runs are reproducible
    random.seed(RANDOM_SEED)
    random.shuffle(all_pairs)

    examples   = pairs_to_examples(all_pairs)
    dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)

    ### Step 3: Load model
    print(f"\n  Loading model: {model_id}")
    model = SentenceTransformer(model_id, device=device)

    # Cast to float32 to avoid a dtype mismatch during training
    model = model.float()

    # Pick the loss — the ranking losses only consume positive pairs
    if loss_name == "cosine":
        loss = CosineSimilarityLoss(model)
    elif loss_name == "contrastive":
        loss = ContrastiveLoss(model)
    elif loss_name in ("mnrl", "mnrl_cached"):
        # MNRL only uses positive pairs
        pos_pairs = [p for p in all_pairs if p["label"] == 1]
        examples = pairs_to_examples(pos_pairs)
        dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        if loss_name == "mnrl_cached":
            loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=batch_size)
        else:
            loss = MultipleNegativesRankingLoss(model)
        print(f"  MNRL: using {len(pos_pairs)} positive pairs only")
    elif loss_name == "matryoshka":
        inner_loss = MultipleNegativesRankingLoss(model)
        # Get embedding dimension dynamically
        emb_dim = model.get_sentence_embedding_dimension()
        mat_dims = [d for d in [32, 64, 128, 256, 512, 768] if d <= emb_dim]
        loss = MatryoshkaLoss(model, inner_loss, matryoshka_dims=mat_dims)
        print(f"  Matryoshka dims: {mat_dims}")
        pos_pairs = [p for p in all_pairs if p["label"] == 1]
        examples = pairs_to_examples(pos_pairs)
        dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        print(f"  Matryoshka: using {len(pos_pairs)} positive pairs only")
    total_steps  = len(dataloader) * EPOCHS
    warmup_steps = round(total_steps * WARMUP_RATIO)
    print(f"  Loss: {loss_name}")
    print(f"  Total steps: {total_steps}  |  Warmup steps: {warmup_steps}")

    ### Step 4: Train
    output_path = OUTPUT_DIR / f"liam_encoder_{run_name}"
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n  Training for {EPOCHS} epochs, batch size {BATCH_SIZE}...")
    print(f"  Output → {output_path}\n")

    model.fit(
        train_objectives=[(dataloader, loss)],
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        output_path=str(output_path),
        show_progress_bar=True,
        save_best_model=False,
        optimizer_params={"lr": lr},
    )

    print(f"\n  Training complete. Model saved to {output_path}")

    ### Step 5: Save metadata
    metadata = {
        "condition":            condition,
        "model_size":           model_size,
        "model_id":             model_id,
        "run_name":             run_name,
        "epochs":               EPOCHS,
        "batch_size":           batch_size,
        "warmup_ratio":         WARMUP_RATIO,
        "version":              version,
        "random_seed":          RANDOM_SEED,
        "device":               device,
        "total_training_pairs": len(all_pairs),
        "positives":            sum(1 for p in all_pairs if p["label"] == 1),
        "negatives":            sum(1 for p in all_pairs if p["label"] == 0),
        "training_files":       [str(f) for f in files],
    }
    with open(output_path / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Metadata saved to {output_path / 'training_metadata.json'}")
    print("=" * 60)


##### Main #####

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=["real", "augmented", "hard", "hard20", "hard_base", "hard20_base", "synthetic", "synthetic_only"],
        required=True,
    )
    parser.add_argument(
        "--loss",
        choices=["cosine", "contrastive", "mnrl", "mnrl_cached", "matryoshka"],
        default="cosine",
        help="Loss function (default: cosine)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5)",
    )
    parser.add_argument(
        "--model",
        choices=["small", "base", "large", "minilm", "mpnet",
                 "minilm_l12", "distilroberta", "e5_small", "e5_base",
                 "e5_large", "gte_small", "gte_base", "gte_large"],
        default="small",
        help="Base model size (default: small)",
    )
    parser.add_argument(
        "--version",
        choices=["v3", "v4", "v5"],
        default="v3",
        help="Dataset version (default: v3)",
    )
    args = parser.parse_args()
    train(args.condition, args.model, args.loss, args.batch_size, args.lr, args.version)


if __name__ == "__main__":
    main()