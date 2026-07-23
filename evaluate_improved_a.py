"""
LLMs4OL 2026 - Task A IMPROVED evaluation (A/B comparison)
==========================================================
Runs BOTH baseline and improved config on the SAME held-out split
(seed=42) so the score delta is honest.

Baseline (current submission config):
  - build_messages_a (SYS_A prompt), top_k=3, max_new_tokens=512

Improved:
  - sharpened prompt: copy terms EXACTLY as in text, explicit
    signal-phrase -> relation mapping, extract only stated relations
  - top_k=5, max_new_tokens=900 (fixes 9.8% truncation on long samples)

Run on GPU 3 (Task A finished, GPU 3 free):

  CUDA_VISIBLE_DEVICES=3 python3 evaluate_improved_a.py --n 100 > eval_a_improved.log 2>&1 &
"""
import sys
import json
import random
import argparse
import time
from pathlib import Path
from collections import defaultdict

ROOT    = Path(__file__).parent.parent
TRAIN_A = ROOT / "LLMs4OL-Challenge/2026/TaskA-Flagship/train_task_a.json"
METRICS = ROOT / "LLMs4OL-Challenge/2026/metrics"
sys.path.insert(0, str(METRICS))
sys.path.insert(0, str(Path(__file__).parent))

from graph_similarity import exact_match, fuzzy_match, normalize_triples
from START_HERE import LLMEngine, SemanticRetriever, build_messages_a, parse_triples

# ─────────────────────────────────────────────────────────────────────────────
# IMPROVED prompt — matches how the data is actually constructed:
#   the context is a narrative that states each relation explicitly and
#   contains the terms verbatim (79% verbatim rate measured).
# ─────────────────────────────────────────────────────────────────────────────
SYS_A_IMPROVED = """You are an expert ontology engineer. Extract ALL ontology triples from the passage.

A triple is [subject, relation, object].

HOW TO EXTRACT:
1. Read the passage. It explicitly states relationships between concepts.
2. Extract EVERY relationship the text states — do not skip any, do not invent any
   that the text does not state.
3. Copy each subject and object EXACTLY as it appears in the text: preserve spelling,
   spacing, hyphens, parentheses, numbers, and codes. Do NOT merge words, do NOT
   drop spaces, do NOT paraphrase. If the text says "provolone cheese", output
   "provolone cheese" — never "provolonecheese".

RELATION MAPPING (map the text's wording to these exact relation strings):
  "subclass of" / "type of" / "kind of" / "category of"  -> "is-a"
  "instance of" / "example of" / "is a valid instance"    -> "instance-of"
  "disjoint" / "mutually exclusive"                        -> "disjoint with"
  "equivalent" / "same as" / "equal to"                    -> "equivalent class"
  "part of" / "component of"                               -> "part_of"
  "has part" / "contains"                                  -> "has part"
Use "is-a" as the default for hierarchy/subtype relations (it is by far the most common).

OUTPUT:
  Output ONLY a JSON array of [subject, relation, object]. No explanation, no markdown.
  Format: [["exact term", "is-a", "exact parent term"], ...]"""

MAX_EX_CONTEXT_CHARS = 900
MAX_EX_TRIPLES       = 16   # was 12 — show more of each example's structure


def build_messages_a_improved(context: str, examples: list) -> list:
    messages = [{"role": "system", "content": SYS_A_IMPROVED}]
    for ex in examples:
        ex_ctx     = ex["context"][:MAX_EX_CONTEXT_CHARS]
        ex_triples = ex.get("primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": f"TEXT:\n{ex_ctx}"})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
    messages.append({"role": "user", "content": f"TEXT:\n{context}"})
    return messages


def _dedupe(triples):
    seen, out = set(), []
    for t in triples:
        tt = tuple(t)
        if tt not in seen:
            seen.add(tt)
            out.append(list(t))
    return out


def avg(v):
    return sum(v) / len(v) if v else 0.0


def compute_scores(gold_list, pred_list, triple_key):
    ex_acc = defaultdict(list)
    fz_acc = defaultdict(list)
    for gold, pred in zip(gold_list, pred_list):
        g = [list(t) for t in normalize_triples(gold.get(triple_key, []))]
        p = [list(t) for t in normalize_triples(pred)]
        e = exact_match(g, p)
        f = fuzzy_match(g, p)
        for k in ("edge_f1", "neighborhood_similarity", "taxonomy_similarity", "graph_similarity"):
            ex_acc[k].append(e[k])
            fz_acc[k].append(f[k])
    return ({k: avg(v) for k, v in ex_acc.items()},
            {k: avg(v) for k, v in fz_acc.items()})


def show(label, exact, fuzzy):
    print(f"\n{'─'*64}")
    print(f"  {label}")
    print(f"{'─'*64}")
    for name, m in [("exact", exact), ("fuzzy", fuzzy)]:
        print(f"  [{name}]  GraphSim={m['graph_similarity']:.4f}  "
              f"EdgeF1={m['edge_f1']:.4f}  NS={m['neighborhood_similarity']:.4f}  "
              f"TS={m['taxonomy_similarity']:.4f}")


def run(n):
    with open(TRAIN_A) as f:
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

    # ── BASELINE : build_messages_a, top_k=3, 512 tok ───────────────────────
    print("\n[Baseline] generating …")
    ex3       = retriever.retrieve_batch(contexts, top_k=3)
    msgs_base = [build_messages_a(c, e) for c, e in zip(contexts, ex3)]
    t0        = time.time()
    raw_base  = llm.generate_batch(msgs_base, max_new_tokens=512)
    print(f"[Baseline] done in {(time.time()-t0)/60:.1f} min")
    preds_base = [_dedupe(parse_triples(r)) for r in raw_base]
    e_base, f_base = compute_scores(dev_data, preds_base, "primitive-ontology-triples")

    # ── IMPROVED : sharp prompt, top_k=5, 900 tok ───────────────────────────
    print("\n[Improved] generating …")
    ex5       = retriever.retrieve_batch(contexts, top_k=5)
    msgs_imp  = [build_messages_a_improved(c, e) for c, e in zip(contexts, ex5)]
    t0        = time.time()
    raw_imp   = llm.generate_batch(msgs_imp, max_new_tokens=900)
    print(f"[Improved] done in {(time.time()-t0)/60:.1f} min")
    preds_imp = [_dedupe(parse_triples(r)) for r in raw_imp]
    e_imp, f_imp = compute_scores(dev_data, preds_imp, "primitive-ontology-triples")

    show("BASELINE  (SYS_A, top_k=3, 512 tok)", e_base, f_base)
    show("IMPROVED  (sharp prompt, top_k=5, 900 tok)", e_imp, f_imp)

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
