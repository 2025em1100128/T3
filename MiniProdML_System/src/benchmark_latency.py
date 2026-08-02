"""
Basic latency/throughput measurement for the /predict endpoint (Deliverable C.3).

Sends N sequential requests using a real, previously-ingested employee record
and reports avg/p95 latency plus simple throughput.

Usage:
    python src/benchmark_latency.py --n 100
"""
import argparse
import json
import time

import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000/predict"
DROP_COLS = ["Attrition", "EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]


def load_sample_record():
    df = pd.read_csv("data/training_table.csv")
    row = df.iloc[0].to_dict()
    for c in DROP_COLS:
        row.pop(c, None)
    return row


def main(n_requests):
    record = load_sample_record()
    latencies_ms = []

    for _ in range(n_requests):
        start = time.perf_counter()
        r = requests.post(API_URL, json=record, timeout=10)
        r.raise_for_status()
        latencies_ms.append((time.perf_counter() - start) * 1000)

    latencies_ms.sort()
    avg = sum(latencies_ms) / len(latencies_ms)
    p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
    total_s = sum(latencies_ms) / 1000

    report = {
        "n_requests": n_requests,
        "avg_latency_ms": round(avg, 2),
        "p95_latency_ms": round(p95, 2),
        "min_latency_ms": round(latencies_ms[0], 2),
        "max_latency_ms": round(latencies_ms[-1], 2),
        "throughput_req_per_sec": round(n_requests / total_s, 2),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()
    main(args.n)
