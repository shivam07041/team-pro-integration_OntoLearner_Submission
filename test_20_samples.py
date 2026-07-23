"""
Quick 5-sample test for Task A, B, and Task C sanity check.
Confirm fix is working before launching the full run.
"""

import sys, json, time, os
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

ROOT      = Path(__file__).parent.parent
DATA_ROOT = ROOT / "LLMs4OL-Challenge/2026"
OUT_DIR   = Path(__file__).parent / "outputs_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "task_c").mkdir(parents=True, exist_ok=True)

TRAIN_A    = DATA_ROOT / "TaskA-Flagship/train_task_a.json"
TEST_A     = DATA_ROOT / "TaskA-Flagship/test_task_a_input.json"
TRAIN_B    = DATA_ROOT / "TaskB-Reuse/train_task_b.json"
TEST_B     = DATA_ROOT / "TaskB-Reuse/test_task_b_input.json"
TASK_C_DIR = DATA_ROOT / "TaskC-Taxonomy"

sys.path.insert(0, str(Path(__file__).parent))
from START_HERE import (LLMEngine, SemanticRetriever, build_messages_a,
                         build_messages_b, parse_triples, constrain_b,
                         pattern_extract, pattern_taxonomy, filter_taxonomy,
                         SYS_C)

N = 5   # samples to test for A and B

def test_task_a(llm, retriever):
    print(f"\n=== TASK A — {N} samples ===")
    with open(TRAIN_A) as f: train_a = json.load(f)
    with open(TEST_A)  as f: test_a  = json.load(f)[:N]
    retriever.fit(train_a)
    queries      = [s["context"] for s in test_a]
    all_examples = retriever.retrieve_batch(queries, top_k=3)
    msgs_list    = [build_messages_a(q, ex) for q, ex in zip(queries, all_examples)]
    t0 = time.time()
    raw_outputs = llm.generate_batch(msgs_list, max_new_tokens=256)
    for i, (sample, raw) in enumerate(zip(test_a, raw_outputs)):
        triples = parse_triples(raw)
        print(f"  Sample {i+1}: {len(triples)} triples | raw preview: {raw[:80]!r}")
    print(f"✅ Task A done in {time.time()-t0:.1f}s")

def test_task_b(llm, retriever):
    print(f"\n=== TASK B — {N} samples ===")
    with open(TRAIN_B) as f: train_b = json.load(f)
    with open(TEST_B)  as f: test_b  = json.load(f)[:N]
    retriever.fit(train_b)
    queries      = [s["context"] for s in test_b]
    all_examples = retriever.retrieve_batch(queries, top_k=2)
    msgs_list    = [build_messages_b(s, ex) for s, ex in zip(test_b, all_examples)]
    t0 = time.time()
    raw_outputs = llm.generate_batch(msgs_list, max_new_tokens=512)
    for i, (sample, raw) in enumerate(zip(test_b, raw_outputs)):
        triples = constrain_b(parse_triples(raw), sample)
        print(f"  Sample {i+1}: {len(triples)} triples | raw preview: {raw[:80]!r}")
    print(f"✅ Task B done in {time.time()-t0:.1f}s")

def test_task_c(llm):
    print(f"\n=== TASK C — 1 ontology (30 types) ===")
    test_files = sorted(TASK_C_DIR.glob("*_test_input.txt"))
    if not test_files:
        print("  No Task C files found!")
        return
    onto_file = test_files[0]
    types = [l.strip() for l in onto_file.read_text().strip().split('\n') if l.strip()]
    print(f"  Ontology: {onto_file.stem} | Total types: {len(types)}")
    # Test on just first 30 types
    chunk = types[:30]
    pattern_trips = pattern_taxonomy(chunk)
    print(f"  Pattern triples: {len(pattern_trips)}")
    msgs = [[
        {"role": "system", "content": SYS_C},
        {"role": "user", "content": (
            f"ALL TYPES (context):\n{json.dumps(types[:80])}\n\n"
            f"FOCUS:\n{json.dumps(chunk)}\n\nFind is-a relationships:"
        )}
    ]]
    t0 = time.time()
    raw_outputs = llm.generate_batch(msgs, max_new_tokens=512)
    llm_trips = parse_triples(raw_outputs[0])
    all_trips  = filter_taxonomy(pattern_trips + llm_trips, set(types))
    print(f"  LLM triples: {len(llm_trips)} | After filter: {len(all_trips)}")
    print(f"  Preview: {all_trips[:3]}")
    print(f"✅ Task C done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {round(torch.cuda.get_device_properties(0).total_memory/1e9,1)} GB")
    llm       = LLMEngine()
    retriever = SemanticRetriever()
    test_task_a(llm, retriever)
    test_task_b(llm, retriever)
    test_task_c(llm)
    print("\n✅ ALL TASKS CONFIRMED WORKING!")
