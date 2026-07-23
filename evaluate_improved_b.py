"""
LLMs4OL 2026 - Task B IMPROVED evaluation (A/B comparison)
==========================================================
Runs BOTH the baseline config and the improved config on the SAME
held-out training split (seed=42) so the score delta is honest.

Baseline (current submission config):
  - top_k = 3 few-shot examples
  - SYS_B prompt from START_HERE
  - max_new_tokens = 256
  - constrain_b only

Improved:
  - top_k = 5 few-shot examples
  - sharpened system prompt (direct-parent + hierarchy guidance)
  - max_new_tokens = 320
  - constrain_b + pattern-based typing merge

Runs entirely on whatever GPU is exposed via CUDA_VISIBLE_DEVICES.
Use GPU 2 so Task A on GPU 3 is untouched:

  CUDA_VISIBLE_DEVICES=2 python3 evaluate_improved_b.py --n 100 > eval_b_improved.log 2>&1 &
"""
import sys
import json
import re
import random
import argparse
import time
from pathlib import Path
from collections import defaultdict

ROOT    = Path(__file__).parent.parent
TRAIN_B = ROOT / "LLMs4OL-Challenge/2026/TaskB-Reuse/train_task_b.json"
METRICS = ROOT / "LLMs4OL-Challenge/2026/metrics"
sys.path.insert(0, str(METRICS))
sys.path.insert(0, str(Path(__file__).parent))

from graph_similarity import exact_match, fuzzy_match, normalize_triples
from START_HERE import (
    LLMEngine, SemanticRetriever,
    build_messages_b, parse_triples, constrain_b,
)

# ─────────────────────────────────────────────────────────────────────────────
# IMPROVED system prompt — targets Taxonomy Similarity (weakest metric)
# ─────────────────────────────────────────────────────────────────────────────
SYS_B_IMPROVED = """You are an expert ontology engineer performing ONTOLOGY EXTENSION.

You will receive:
1. A text passage (context)
2. An existing ontology (initial triples)
3. New terms to type (terms) — SHORT noun phrases
4. Available types (types) — SHORT noun phrases

Your task: Generate EXTENDED triples using the given terms and types.

CRITICAL RULES:
1. Subject and object MUST be SHORT noun phrases taken from the provided terms/types lists.
2. Use "is-a" for subclass relationships (this is the MOST COMMON relation).
3. Predict only DIRECT parent relationships — connect a term to its MOST SPECIFIC
   correct type, never to a grandparent or distant ancestor when a closer type exists.
4. Every new term should normally receive at least one type — do not leave terms untyped
   if a plausible type exists in the list.
5. Do NOT invent new terms — only use terms from the provided lists.
6. Do NOT repeat triples already present in the initial ontology.
7. Output ONLY a JSON array. No explanation, no markdown.

Valid relations: "is-a", "instance-of", "disjoint with", "equivalent class", "has part", "part_of"

Format: [["term", "is-a", "type"], ...]"""


MAX_EX_TRIPLES = 12


def _format_user_b(sample: dict) -> str:
    initial = json.dumps(sample.get("initial-primitive-ontology-triples", []))
    terms   = sample.get("terms", [])
    types   = sample.get("types", [])
    return (
        f"CONTEXT:\n{sample['context']}\n\n"
        f"EXISTING ONTOLOGY TRIPLES:\n{initial}\n\n"
        f"NEW TERMS TO TYPE: {json.dumps(terms)}\n"
        f"AVAILABLE TYPES: {json.dumps(types)}"
    )


def build_messages_b_improved(sample: dict, examples: list) -> list:
    messages = [{"role": "system", "content": SYS_B_IMPROVED}]
    for ex in examples:
        ex_triples = ex.get("extended-primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": _format_user_b(ex)})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
    messages.append({"role": "user", "content": _format_user_b(sample)})
    return messages


def pattern_type_terms(sample: dict) -> list:
    """Proximity-based term typing from context (high-precision recall booster)."""
    triples = []
    ctx   = sample.get("context", "").lower()
    terms = [t.lower() for t in sample.get("terms", [])]
    types = [t.lower() for t in sample.get("types", [])]
    for term in terms:
        best_type, best_score = None, 0
        for typ in types:
            for sent in re.split(r'[.;]\s*', ctx):
                if term in sent and typ in sent:
                    dist  = abs(sent.find(term) - sent.find(typ))
                    score = 1 + max(0, 50 - dist) / 50
                    if score > best_score:
                        best_score, best_type = score, typ
        if best_type:
            triples.append([term, "instance-of", best_type])
    return triples


def avg(v):
    return sum(v) / len(v) if v else 0.0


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
    return ({k: avg(v) for k, v in exact_acc.items()},
            {k: avg(v) for k, v in fuzzy_acc.items()})


def show(label, exact, fuzzy):
    print(f"\n{'─'*64}")
    print(f"  {label}")
    print(f"{'─'*64}")
    for name, m in [("exact", exact), ("fuzzy", fuzzy)]:
        print(f"  [{name}]  GraphSim={m['graph_similarity']:.4f}  "
              f"EdgeF1={m['edge_f1']:.4f}  NS={m['neighborhood_similarity']:.4f}  "
              f"TS={m['taxonomy_similarity']:.4f}")


def run(n):
    with open(TRAIN_B) as f:
        train_data = json.load(f)
    random.seed(42)
    random.shuffle(train_data)
    dev_data  = train_data[:n]
    pool_data = train_data[n:]
    print(f"  Dev: {len(dev_data)} | Retrieval pool: {len(pool_data)}")

    llm       = LLMEngine(batch_size=8)
    retriever = SemanticRetriever()
    retriever.fit(pool_data)

    contexts = [s["context"] for s in dev_data]

    # ── BASELINE : top_k=3, SYS_B, 256 tokens, constrain_b only ──────────────
    print("\n[Baseline] generating …")
    ex3       = retriever.retrieve_batch(contexts, top_k=3)
    msgs_base = [build_messages_b(s, e) for s, e in zip(dev_data, ex3)]
    t0        = time.time()
    raw_base  = llm.generate_batch(msgs_base, max_new_tokens=256)
    print(f"[Baseline] done in {(time.time()-t0)/60:.1f} min")
    preds_base = [constrain_b(parse_triples(r), s) for s, r in zip(dev_data, raw_base)]
    e_base, f_base = compute_scores(dev_data, preds_base, "extended-primitive-ontology-triples")

    # ── IMPROVED : top_k=5, sharpened prompt, 320 tokens, +pattern merge ─────
    print("\n[Improved] generating …")
    ex5       = retriever.retrieve_batch(contexts, top_k=5)
    msgs_imp  = [build_messages_b_improved(s, e) for s, e in zip(dev_data, ex5)]
    t0        = time.time()
    raw_imp   = llm.generate_batch(msgs_imp, max_new_tokens=320)
    print(f"[Improved] done in {(time.time()-t0)/60:.1f} min")
    preds_imp = []
    for s, r in zip(dev_data, raw_imp):
        llm_t = parse_triples(r)
        pat_t = pattern_type_terms(s)
        merged = {tuple(t) for t in llm_t} | {tuple(t) for t in pat_t}
        preds_imp.append(constrain_b([list(t) for t in merged], s))
    e_imp, f_imp = compute_scores(dev_data, preds_imp, "extended-primitive-ontology-triples")

    show("BASELINE  (top_k=3, orig prompt, 256 tok)", e_base, f_base)
    show("IMPROVED  (top_k=5, sharp prompt, 320 tok, +pattern)", e_imp, f_imp)

    d_ex = e_imp['graph_similarity'] - e_base['graph_similarity']
    d_fz = f_imp['graph_similarity'] - f_base['graph_similarity']
    print(f"\n{'='*64}")
    print(f"  DELTA  exact GraphSim: {d_ex:+.4f}   fuzzy GraphSim: {d_fz:+.4f}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    run(args.n)
