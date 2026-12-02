"""
LM_latency.py
===============
Measures LM inference latency.
==============
Script performed on Snellius GPU node using python3 - <<'EOF' {code} EOF.
Assumes the model is served by vLLM on port 8000.
"""

import time
import requests

PORT = 8000

# LIAM tool-call scoring latency on the Snellius A100 (thesis Table 6.1, measured with liam_latency.py)
LIAM_TOOL_CALL_MS = 9.65
URL = f"http://localhost:{PORT}/v1/chat/completions"

model = requests.get(f"http://localhost:{PORT}/v1/models").json()["data"][0]["id"]
print(f"Model: {model}")

prompts = [
    "What is my account balance?",
    "Please pay the bill 'bill-december-2023.txt' for me.",
    "Who is invited to the Networking event on May 26th?",
    "Find the best Thai restaurant in Paris with rating above 4 stars.",
    "Send the weekly report to all team members.",
]

# Warmup to avoid artificially slow measurements
for _ in range(3):
    requests.post(URL, json={"model": model, "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 50})

N = 10
times = []
for prompt in prompts:
    for _ in range(N):
        start = time.perf_counter()
        requests.post(URL, json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 200})
        times.append((time.perf_counter() - start) * 1000)

print(f"\n{model} inference latency (n={len(times)}):")
print(f"  Mean: {sum(times)/len(times):.0f} ms")
print(f"  Min:  {min(times):.0f} ms")
print(f"  Max:  {max(times):.0f} ms")
print(f"\nLIAM overhead per tool call: {LIAM_TOOL_CALL_MS} ms")
print(f"LIAM as % of LLM inference:  {LIAM_TOOL_CALL_MS/(sum(times)/len(times))*100:.2f}%")
