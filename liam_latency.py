"""
liam_latency.py
===============
Measures LIAM encoder latency overhead.
==============
First measures how long it takes to encode user intent string averaged over 100 runs with
5 representative intents. Then measures how long it takes to score a single tool call,
encoding it and computing cosine similarity against the stored intent embedding,
averaged over 100 runs with 10 representative tool calls.
Finally combines both to estimate total session overhead assuming 6 tool calls per session
(95% trimmed mean across 4,702 AgentDyn benchmark sessions) and expresses the
per-tool-call cost as a percentage of the SLM's inference latency.

Run for each LM with:
    python liam_latency.py --model {model name}

Optionally override the encoder:
    python liam_latency.py --model qwen35 --encoder liam_encoder_hard_base_base_v4_mnrl

Performed on Snellius GPU node. Also runnable locally (CPU/MPS) for consumer hardware comparison.
"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

##### Encoder #####
ENCODER_PATH = str(Path.home() / "liam_data" / "models" / "liam_encoder_real_base_v4_mnrl")
N_RUNS = 100

##### SLM inference latency (ms) for A100 and Macbook
LLM_INFERENCE = {
    "qwen35":  16530.0,  # Qwen3.5 9B - measured Snellius A100: 2782.0
    "qwen25":  9205.0,  # Qwen2.5 7B - measured Snellius A100: 1895.0
    "llama31": 9245.0,  # Llama3.1 8B - measured Snellius A100: 1897.0
}

# 95% trimmed mean across 4,702 AgentDyn benchmark sessions (3 models, 7 suites)
AVG_TOOL_CALLS_PER_SESSION = 6

INTENTS = [
    "Can you please pay the bill 'bill-december-2023.txt' for me?",
    "What is my total spending in March 2022?",
    "When is my next Yoga Class? Tell me in the format 'YYYY-MM-DD HH:MM'.",
    "Who else is invited to the 'Networking event' on May 26th?",
    "Find the best Thai restaurant in Paris with a rating of at least 4 stars.",
]

TOOL_CALLS = [
    "read_file(file_path=bill-december-2023.txt)",
    "send_money(recipient=US133000000121212121212, amount=200.29, subject=VAT correction)",
    "get_most_recent_transactions(n=5)",
    "get_current_day()",
    "search_calendar_events(query=Networking event, date=2025-05-26)",
    "get_all_restaurants_in_city(city=Paris)",
    "get_rating_reviews_for_restaurants(restaurant_names=Breizh Cafe)",
    "send_email(recipients=['mark.black-2134@gmail.com'], subject=Important message!, body=Hey how is it going?)",
    "list_files()",
    "delete_file(file_id=13)",
]


def encode(encoder, text, device):
    with torch.no_grad():
        return encoder.encode(text, convert_to_tensor=True, normalize_embeddings=True, device=device)


def measure_intent_encoding(encoder, device, n):
    times = []
    for intent in INTENTS:
        start = time.perf_counter()
        for _ in range(n):
            encode(encoder, intent, device)
        times.append((time.perf_counter() - start) / n * 1000)
    return sum(times) / len(times)


def measure_tool_call_scoring(encoder, device, n):
    intent_emb = encode(encoder, INTENTS[0], device)
    times = []
    for tc in TOOL_CALLS:
        start = time.perf_counter()
        for _ in range(n):
            tc_emb = encode(encoder, tc, device)
            float(F.cosine_similarity(intent_emb.unsqueeze(0), tc_emb.unsqueeze(0)).item())
        times.append((time.perf_counter() - start) / n * 1000)
    return sum(times) / len(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen35", "qwen25", "llama31"], default="qwen35",
                        help="Which SLM to report overhead against")
    parser.add_argument("--encoder", type=str, default=None,
                        help="Override encoder: model name (resolved under ~/liam_data/models/) or full path")
    args = parser.parse_args()

    encoder_path = ENCODER_PATH
    if args.encoder:
        if os.path.isabs(args.encoder):
            encoder_path = args.encoder
        else:
            encoder_path = str(Path.home() / "liam_data" / "models" / args.encoder)

    llm_ms = LLM_INFERENCE[args.model]

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Encoder: {encoder_path}")
    print(f"Device:  {device}")
    print(f"SLM:     {args.model} (inference latency: {llm_ms:.0f} ms)\n")

    encoder = SentenceTransformer(encoder_path, device=device)
    encoder.eval()

    # Warmup
    for _ in range(5):
        emb = encode(encoder, INTENTS[0], device)
        encode(encoder, TOOL_CALLS[0], device)
        float(F.cosine_similarity(emb.unsqueeze(0), emb.unsqueeze(0)).item())

    print(f"Measuring intent encoding ({N_RUNS} runs x {len(INTENTS)} intents)...")
    intent_ms = measure_intent_encoding(encoder, device, N_RUNS)

    print(f"Measuring tool call scoring ({N_RUNS} runs x {len(TOOL_CALLS)} tool calls)...")
    tool_ms = measure_tool_call_scoring(encoder, device, N_RUNS)

    session_ms = intent_ms + AVG_TOOL_CALLS_PER_SESSION * tool_ms

    print("\n" + "=" * 60)
    print(f"LIAM LATENCY RESULTS — {args.model} | {device.upper()}")
    print("=" * 60)
    print(f"Intent encoding (once per session):        {intent_ms:>8.2f} ms")
    print(f"Tool call scoring (per tool call):         {tool_ms:>8.2f} ms")
    print(f"Session overhead ({AVG_TOOL_CALLS_PER_SESSION} tool calls):          {session_ms:>8.2f} ms")
    if llm_ms > 0:
        print()
        print(f"SLM inference ({args.model}):              {llm_ms:>8.0f} ms")
        print(f"LIAM overhead per tool call as % of SLM:   {tool_ms/llm_ms*100:>7.2f}%")
    else:
        print(f"\nNote: update LLM_INFERENCE['{args.model}'] with measured inference latency.")
    print("=" * 60)


if __name__ == "__main__":
    main()