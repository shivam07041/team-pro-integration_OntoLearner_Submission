"""
LLMs4OL 2026 - Dev Evaluation using OFFICIAL metrics
======================================================
Runs inference on a held-out slice of TRAINING data (which has labels)
so we can measure actual competition scores.

Scores reported (matching the leaderboard):
  exact_match  → edge_f1, neighborhood_similarity, taxonomy_similarity, graph_similarity
  fuzzy_match  → same 4 scores (rapidfuzz string alignment)

  Final ranking score = graph_similarity = mean(edge_f1 + NS + TS)

Usage:
  python evaluate_dev.py                  # Task A, 50 samples
  python evaluate_dev.py --task a --n 50  # Task A, 50 samples
  python evaluate_dev.py --task b --n 50  # Task B, 50 samples
  python evaluate_dev.py --n 100          # both tasks, 100 samples each
"""

import sys
import json
import random
import argparse
import time
from pathlib import Path
from collections import defaultdict

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent
TRAIN_A = ROOT / "LLMs4OL-Challenge/2026/TaskA-Flagship/train_task_a.json"
TRAIN_B = ROOT / "LLMs4OL-Challenge/2026/TaskB-Reuse/train_task_b.json"
METRICS = ROOT / "LLMs4OL-Challenge/2026/metrics"

sys.path.insert(0, str(METRICS))
sys.path.insert(0, str(Path(__file__).parent))

# graph_similarity now uses local all-MiniLM model (no internet needed)
from graph_similarity import exact_match, fuzzy_match, normalize_triples
from START_HERE import (
    LLMEngine, SemanticRetriever,
    build_messages_a, build_messages_b,
    parse_triples, constrain_b, pattern_extract,
)


# ── helpers ───────────────────────────────────────────────────────────────────
def avg(values):
    return sum(values) / len(values) if values else 0.0


def print_scores(label, n, exact, fuzzy):
    print(f"\n{'─'*60}")
    print(f"  {label}  (dev={n})  ({n} samples, {n} missing predictions)")
    print(f"{'─'*60}")
    for name, m in [("exact", exact), ("fuzzy ", fuzzy)]:
        gs = m["graph_similarity"]
        ef = m["edge_f1"]
        ns = m["neighborhood_similarity"]
        ts = m["taxonomy_similarity"]
        print(f"  [{name}]  GraphSim={gs:.4f}  EdgeF1={ef:.4f}  NS={ns:.4f}  TS={ts:.4f}")
    print(f"{'─'*60}")
    print(f"\n  ★ RANKING SCORE (exact  graph_similarity) = {exact['graph_similarity']:.4f}")
    print(f"  ★ RANKING SCORE (fuzzy  graph_similarity) = {fuzzy['graph_similarity']:.4f}")
    print(f"  (competition uses max of these)\n")


def compute_scores(gold_list, pred_list, triple_key):
    exact_acc = defaultdict(list)
    fuzzy_acc = defaultdict(list)

    for gold, pred in zip(gold_list, pred_list):
        g = [list(t) for t in normalize_triples(gold.get(triple_key, []))]
        p = [list(t) for t in normalize_triples(pred)]
        e = exact_match(g, p)
        f = fuzzy_match(g, p)
        for k in ("edge_f1", "neighborhood_similarity", "taxonomy_similarity", "graph_similarity"):
            exact_acc[k].append(e[k])
            fuzzy_acc[k].append(f[k])

    return (
        {k: avg(v) for k, v in exact_acc.items()},
        {k: avg(v) for k, v in fuzzy_acc.items()},
    )


# ── Task A dev eval ───────────────────────────────────────────────────────────
def evaluate_task_a_dev(llm, retriever, dev_size=50):
    print(f"\n[Dev Eval] Task A — loading {dev_size} held-out training samples …")

    with open(TRAIN_A) as f:
        train_data = json.load(f)

    random.seed(42)
    random.shuffle(train_data)
    dev_data  = train_data[:dev_size]
    pool_data = train_data[dev_size:]   # retrieval pool — no label leakage
    print(f"  Dev: {len(dev_data)} | Retrieval pool: {len(pool_data)}")

    retriever.fit(pool_data)

    contexts     = [s["context"] for s in dev_data]
    all_examples = retriever.retrieve_batch(contexts, top_k=3)
    msgs_list    = [build_messages_a(ctx, exs) for ctx, exs in zip(contexts, all_examples)]

    print(f"  Generating {dev_size} predictions …")
    t0         = time.time()
    raw_outputs = llm.generate_batch(msgs_list, max_new_tokens=512)
    print(f"  Done in {(time.time()-t0)/60:.1f} min")

    def _dedupe(triples):
        seen, out = set(), []
        for t in triples:
            tt = tuple(t)
            if tt not in seen:
                seen.add(tt)
                out.append(list(t))
        return out

    # Show first 3 predictions for sanity check
    print("\n  [Sanity] First 3 predictions:")
    for i, (sample, raw) in enumerate(zip(dev_data[:3], raw_outputs[:3])):
        pred = _dedupe(parse_triples(raw))
        gold = sample.get("primitive-ontology-triples", [])
        print(f"  Sample {i+1}:")
        print(f"    Gold  ({len(gold)} triples): {gold[:3]} …")
        print(f"    Pred  ({len(pred)} triples): {pred[:3]} …")

    predictions = [_dedupe(parse_triples(raw)) for raw in raw_outputs]

    exact, fuzzy = compute_scores(dev_data, predictions, "primitive-ontology-triples")
    print_scores("TASK A — Flagship", dev_size, exact, fuzzy)
    return {"exact": exact, "fuzzy": fuzzy}


# ── Task B dev eval ───────────────────────────────────────────────────────────
def evaluate_task_b_dev(llm, retriever, dev_size=50):
    print(f"\n[Dev Eval] Task B — loading {dev_size} held-out training samples …")

    with open(TRAIN_B) as f:
        train_data = json.load(f)

    random.seed(42)
    random.shuffle(train_data)
    dev_data  = train_data[:dev_size]
    pool_data = train_data[dev_size:]
    print(f"  Dev: {len(dev_data)} | Retrieval pool: {len(pool_data)}")

    retriever.fit(pool_data)

    contexts     = [s["context"] for s in dev_data]
    all_examples = retriever.retrieve_batch(contexts, top_k=3)
    msgs_list    = [build_messages_b(s, exs) for s, exs in zip(dev_data, all_examples)]

    print(f"  Generating {dev_size} predictions …")
    t0          = time.time()
    raw_outputs = llm.generate_batch(msgs_list, max_new_tokens=256)
    print(f"  Done in {(time.time()-t0)/60:.1f} min")

    predictions = []
    for sample, raw in zip(dev_data, raw_outputs):
        llm_triples = parse_triples(raw)
        pred        = constrain_b(llm_triples, sample)
        predictions.append(pred)

    exact, fuzzy = compute_scores(dev_data, predictions, "extended-primitive-ontology-triples")
    print_scores("TASK B — Reuse", dev_size, exact, fuzzy)
    return {"exact": exact, "fuzzy": fuzzy}


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["a", "b"], default="a",
                        help="Which task to evaluate (default: a)")
    parser.add_argument("--n", type=int, default=50,
                        help="Dev split size (default: 50)")
    args = parser.parse_args()

    print("[Eval] Loading model and retriever …")
    llm       = LLMEngine(batch_size=8)  # fp16; batch 8 keeps logits spike safe
    retriever = SemanticRetriever()      # local all-MiniLM-L6-v2

    if args.task in (None, "a"):
        evaluate_task_a_dev(llm, retriever, args.n)

    if args.task in (None, "b"):
        evaluate_task_b_dev(llm, retriever, args.n)
