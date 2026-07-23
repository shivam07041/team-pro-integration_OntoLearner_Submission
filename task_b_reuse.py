"""
LLMs4OL 2026 - Task B (Reuse): Ontology Extension from Text
=======================================================================
Strategy: Graph-aware few-shot prompting (batched, A100-optimised).
  Given: context text + existing ontology triples + new terms + new types
  Goal: Predict extended-primitive-ontology-triples

Optimisations vs baseline:
  - Own fp16 + Flash-Attention2 engine (was offloading to CPU → 145s/sample!)
    On a FULLY FREE GPU the whole model fits → ~3-5s/sample.
  - batch_size=20   — uses ~72-75GB of an 80GB A100
  - max_new_tokens=200 — Task B can output several triples
  - TOP_K=2         — a little more context than 1, still fast
  - Run on its own GPU (CUDA_VISIBLE_DEVICES=2) — no conflict with Task A on GPU 3
"""

import json
import re
import os
import time
import argparse
from pathlib import Path
import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

TRAIN_PATH = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskB-Reuse/train_task_b.json"
TEST_PATH  = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskB-Reuse/test_task_b_input.json"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID       = "/data1/Kuldeep/models/Qwen2.5-14B-Instruct"
RETRIEVER_ID   = "/data1/Kuldeep/models/all-MiniLM-L6-v2"

TOP_K_EXAMPLES = 2    # 2 few-shot examples — more context than 1, still fast
MAX_NEW_TOKENS = 200  # Task B output can hold several triples
BATCH_SIZE     = 10   # 152k-vocab logits spike scales w/ batch×seqlen; 10 is safe
MAX_INPUT_LEN  = 3072

from START_HERE import SemanticRetriever, parse_triples, constrain_b


SYSTEM_PROMPT_B = """You are an expert ontology engineer performing ONTOLOGY EXTENSION.

You will receive:
1. A text passage (context)
2. An existing ontology (initial triples)
3. New terms that need to be typed (terms) — SHORT noun phrases
4. Available types for typing (types) — SHORT noun phrases

Your task: Generate the EXTENDED triples that ADD new knowledge.

CRITICAL RULES:
1. Only use terms/types from the provided lists — do NOT invent new ones.
2. Use "is-a" for subclass relationships (most common).
3. Do NOT repeat triples already in the initial ontology.
4. Output ONLY a JSON array of [subject, relation, object]. No explanation.

Valid relations: "is-a", "instance-of", "disjoint with", "equivalent class", "has part", "part_of"

Format: [["subj", "rel", "obj"], ...]"""


def build_prompt_b(sample: dict, examples: list) -> list:
    messages = [{"role": "system", "content": SYSTEM_PROMPT_B}]
    for ex in examples:
        messages.append({"role": "user",      "content": _format_user_b(ex)})
        messages.append({"role": "assistant", "content": json.dumps(ex.get("extended-primitive-ontology-triples", []))})
    messages.append({"role": "user", "content": _format_user_b(sample)})
    return messages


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


# ─────────────────────────────────────────────────────────────────────────────
# Pattern-based term typing (high precision baseline)
# ─────────────────────────────────────────────────────────────────────────────
def pattern_type_terms(sample: dict) -> list:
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


# ─────────────────────────────────────────────────────────────────────────────
# fp16 + Flash-Attention2 engine (fits fully on a free 80GB A100)
# ─────────────────────────────────────────────────────────────────────────────
class OptimisedLLMEngine:
    def __init__(self, model_id: str = MODEL_ID, batch_size: int = BATCH_SIZE):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.batch_size = batch_size
        self.device = "cuda"
        print(f"[LLMEngine] Loading '{model_id}' (fp16) …")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, padding_side="left"
        )
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = None
        for attn in ("flash_attention_2", "sdpa", "eager"):
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=torch.float16, device_map="auto",
                    trust_remote_code=True, attn_implementation=attn,
                )
                print(f"[LLMEngine] Attention backend: {attn} ✓")
                break
            except Exception as e:
                print(f"[LLMEngine] '{attn}' unavailable ({type(e).__name__}), trying next …")
        if self.model is None:
            raise RuntimeError("Could not load model with any attention backend")
        self.model.eval()
        print("[LLMEngine] Ready.")

    def generate_batch(self, messages_list: list, max_new_tokens: int = MAX_NEW_TOKENS) -> list:
        import torch
        results = []
        for batch_start in range(0, len(messages_list), self.batch_size):
            batch = messages_list[batch_start: batch_start + self.batch_size]
            texts = [
                self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in batch
            ]
            inputs = self.tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=True, max_length=MAX_INPUT_LEN,
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            prompt_len = inputs["input_ids"].shape[1]
            for out in outputs:
                results.append(self.tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip())
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline — batched
# ─────────────────────────────────────────────────────────────────────────────
def run(args):
    print("[Data] Loading …")
    with open(TRAIN_PATH) as f:
        train_data = json.load(f)
    with open(TEST_PATH) as f:
        test_data = json.load(f)
    print(f"  Train: {len(train_data)} | Test: {len(test_data)}")

    retriever = SemanticRetriever(model_name=RETRIEVER_ID)
    retriever.fit(train_data)

    print("[Retrieval] Building prompts for all test samples …")
    contexts     = [s["context"] for s in test_data]
    all_examples = retriever.retrieve_batch(contexts, top_k=TOP_K_EXAMPLES)
    msgs_list    = [build_prompt_b(s, ex) for s, ex in zip(test_data, all_examples)]
    print(f"[Retrieval] Done. {len(msgs_list)} prompts ready.")

    batch_size = getattr(args, 'batch_size', BATCH_SIZE)
    llm = OptimisedLLMEngine(model_id=args.model, batch_size=batch_size)

    print(f"\n[LLM] Generating — batch_size={llm.batch_size}, max_new_tokens={MAX_NEW_TOKENS}")
    print(f"[LLM] Total samples: {len(test_data)} | "
          f"Total batches: {(len(test_data) + llm.batch_size - 1) // llm.batch_size}\n")

    t_start  = time.time()
    results  = []
    done     = 0

    for batch_start in range(0, len(msgs_list), llm.batch_size):
        batch_msgs  = msgs_list[batch_start: batch_start + llm.batch_size]
        batch_items = test_data[batch_start: batch_start + llm.batch_size]

        raw_batch = llm.generate_batch(batch_msgs, max_new_tokens=MAX_NEW_TOKENS)

        for sample, raw in zip(batch_items, raw_batch):
            llm_triples     = parse_triples(raw)
            pattern_triples = pattern_type_terms(sample)
            merged  = {tuple(t) for t in llm_triples} | {tuple(t) for t in pattern_triples}
            final   = constrain_b([list(t) for t in merged], sample)
            results.append({
                "id": sample["id"],
                "extended-primitive-ontology-triples": final
            })

        done     += len(batch_msgs)
        elapsed   = time.time() - t_start
        rate      = elapsed / done
        remaining = rate * (len(test_data) - done)
        pct       = done / len(test_data) * 100
        print(f"  [B] {done:>4}/{len(test_data)}  ({pct:5.1f}%)  "
              f"elapsed={elapsed/60:5.1f}m  ETA={remaining/60:5.1f}m  "
              f"speed={rate:.2f}s/sample", flush=True)

    elapsed = time.time() - t_start
    print(f"\n[LLM] Done in {elapsed/60:.1f} min  avg {elapsed/len(test_data):.2f}s/sample")

    out_path = OUTPUT_DIR / "task_b_submission.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Output] Saved {len(results)} predictions → {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       default=MODEL_ID)
    parser.add_argument("--no-quant",    action="store_true", default=True)
    parser.add_argument("--batch-size",  type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    run(args)
