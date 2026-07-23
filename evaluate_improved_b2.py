"""
LLMs4OL 2026 - Task B IMPROVED v2 evaluation (vocab-snapping exploit)
=====================================================================
KEY DATA INSIGHT (measured on 2774 train samples, 17537 gold triples):
  - OBJECT (parent) is in the `types` list ............... 100.0%
  - SUBJECT is in `types` (91.8%) or `terms` (8.2%) ...... 100.0%
  - both endpoints inside (terms + types) vocabulary ..... 100.0%
So Task B is taxonomy construction over a CLOSED vocabulary.

This script generates raw LLM outputs ONCE (baseline config) and then
compares post-processors on the SAME raw outputs (fair, fast):
  A) constrain_b        — current baseline filter
  B) vocab-snap @ 85/90/95 — snap each endpoint to the exact canonical
     vocab string (fixes term mangling), enforce object in types and
     subject in types+terms, drop anything unsnappable.

Run on GPU 2:
  CUDA_VISIBLE_DEVICES=2 python3 evaluate_improved_b2.py --n 100 > eval_b2.log 2>&1 &
"""
import sys, json, random, argparse, time
from pathlib import Path
from collections import defaultdict
from rapidfuzz import fuzz, process

ROOT    = Path(__file__).parent.parent
TRAIN_B = ROOT / "LLMs4OL-Challenge/2026/TaskB-Reuse/train_task_b.json"
METRICS = ROOT / "LLMs4OL-Challenge/2026/metrics"
sys.path.insert(0, str(METRICS))
sys.path.insert(0, str(Path(__file__).parent))

from graph_similarity import exact_match, fuzzy_match, normalize_triples
from START_HERE import LLMEngine, SemanticRetriever, build_messages_b, parse_triples, constrain_b

VALID_RELS = {"is-a", "instance-of", "disjoint with", "equivalent class", "has part", "part_of"}


def _canon_maps(sample):
    """Return (types_canon, subjvocab_canon) mapping lower->original canonical string."""
    types = {}
    for t in sample.get("types", []):
        types[str(t).lower().strip()] = str(t)
    subj = dict(types)  # subject may be a type ...
    for t in sample.get("terms", []):        # ... or a term
        subj[str(t).lower().strip()] = str(t)
    return types, subj


def _snap(value, canon_map, keys_lower, threshold):
    """Snap a value to a canonical vocab string. Exact first, then fuzzy>=threshold."""
    v = str(value).lower().strip()
    if v in canon_map:
        return canon_map[v]
    if not keys_lower:
        return None
    best = process.extractOne(v, keys_lower, scorer=fuzz.ratio)
    if best and best[1] >= threshold:
        return canon_map[best[0]]
    return None


def vocab_snap(triples, sample, threshold):
    """Snap endpoints to closed vocab; enforce object in types, subject in types+terms."""
    types_map, subj_map = _canon_maps(sample)
    types_keys = list(types_map.keys())
    subj_keys  = list(subj_map.keys())

    initial_set = {
        tuple(str(x).lower().strip() for x in t)
        for t in sample.get("initial-primitive-ontology-triples", []) if len(t) == 3
    }
    out, seen = [], set()
    for t in triples:
        if len(t) != 3:
            continue
        s_raw, r_raw, o_raw = t
        rel = str(r_raw).lower().strip()
        if rel not in VALID_RELS:
            rel = "is-a"
        o_can = _snap(o_raw, types_map, types_keys, threshold)   # object MUST be a type
        s_can = _snap(s_raw, subj_map, subj_keys, threshold)     # subject: type or term
        if o_can is None or s_can is None:
            continue
        if s_can.lower().strip() == o_can.lower().strip():
            continue
        key = (s_can.lower().strip(), rel, o_can.lower().strip())
        if key in initial_set or key in seen:
            continue
        seen.add(key)
        out.append([s_can, rel, o_can])
    return out


def avg(v): return sum(v)/len(v) if v else 0.0

def compute(gold_list, pred_list):
    ex, fz = defaultdict(list), defaultdict(list)
    for g, p in zip(gold_list, pred_list):
        gg = [list(t) for t in normalize_triples(g.get("extended-primitive-ontology-triples", []))]
        pp = [list(t) for t in normalize_triples(p)]
        e, f = exact_match(gg, pp), fuzzy_match(gg, pp)
        for k in ("edge_f1","neighborhood_similarity","taxonomy_similarity","graph_similarity"):
            ex[k].append(e[k]); fz[k].append(f[k])
    return {k:avg(v) for k,v in ex.items()}, {k:avg(v) for k,v in fz.items()}

def show(label, e, f):
    print(f"\n{'-'*64}\n  {label}\n{'-'*64}")
    for n,m in [("exact",e),("fuzzy",f)]:
        print(f"  [{n}]  GraphSim={m['graph_similarity']:.4f}  EdgeF1={m['edge_f1']:.4f}  "
              f"NS={m['neighborhood_similarity']:.4f}  TS={m['taxonomy_similarity']:.4f}")


def run(n):
    data = json.load(open(TRAIN_B))
    random.seed(42); random.shuffle(data)
    dev, pool = data[:n], data[n:]
    print(f"  Dev: {len(dev)} | pool: {len(pool)}")

    llm = LLMEngine(batch_size=8)
    retr = SemanticRetriever(); retr.fit(pool)

    ctx = [s["context"] for s in dev]
    ex3 = retr.retrieve_batch(ctx, top_k=3)
    msgs = [build_messages_b(s, e) for s, e in zip(dev, ex3)]
    print("\n[Gen] generating raw outputs once …")
    t0 = time.time()
    raw = llm.generate_batch(msgs, max_new_tokens=256)
    print(f"[Gen] done in {(time.time()-t0)/60:.1f} min")

    raw_triples = [parse_triples(r) for r in raw]

    # A) baseline post-processor
    preds_base = [constrain_b(list(rt), s) for rt, s in zip(raw_triples, dev)]
    eb, fb = compute(dev, preds_base)
    show("BASELINE  (constrain_b)", eb, fb)

    # B) vocab-snap at several thresholds
    best = (None, -1)
    for th in (85, 90, 95):
        preds = [vocab_snap(rt, s, th) for rt, s in zip(raw_triples, dev)]
        e, f = compute(dev, preds)
        show(f"VOCAB-SNAP @ {th}", e, f)
        score = max(e['graph_similarity'], f['graph_similarity'])
        if score > best[1]:
            best = (th, score)

    base_best = max(eb['graph_similarity'], fb['graph_similarity'])
    print(f"\n{'='*64}")
    print(f"  baseline max(exact,fuzzy)   = {base_best:.4f}")
    print(f"  best snap @ {best[0]}          = {best[1]:.4f}   DELTA = {best[1]-base_best:+.4f}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    run(ap.parse_args().n)
