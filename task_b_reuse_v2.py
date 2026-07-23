"""
LLMs4OL 2026 - Task B (Reuse) IMPROVED — full test-set runner
=============================================================
Produces an IMPROVED submission WITHOUT touching the baseline.

  Baseline output : outputs/task_b_submission.json          (unchanged)
  Improved output : outputs/task_b_improved_submission.json  (new)

Improvements vs baseline (all target Taxonomy Similarity, the weakest metric):
  - top_k few-shot examples: 3 -> 5
  - sharpened system prompt (direct-parent + "type every term" guidance)
  - max_new_tokens: 256 -> 320
  - merge LLM triples with proximity-based pattern typing (recall booster)

Run on GPU 2 so Task A on GPU 3 is untouched:

  CUDA_VISIBLE_DEVICES=2 python3 task_b_reuse_v2.py > run_b_v2.log 2>&1 &
"""
import json
import re
import os
import time
import argparse
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

TRAIN_PATH = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskB-Reuse/train_task_b.json"
TEST_PATH  = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskB-Reuse/test_task_b_input.json"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID     = "/data1/Kuldeep/models/Qwen2.5-14B-Instruct"
RETRIEVER_ID = "/data1/Kuldeep/models/all-MiniLM-L6-v2"

TOP_K_EXAMPLES = 5     # improved: was 2-3
MAX_NEW_TOKENS = 320   # improved: was 256
BATCH_SIZE     = 10
MAX_EX_TRIPLES = 12

from START_HERE import SemanticRetriever, parse_triples, constrain_b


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


def build_prompt_b_improved(sample: dict, examples: list) -> list:
    messages = [{"role": "system", "content": SYS_B_IMPROVED}]
    for ex in examples:
        ex_triples = ex.get("extended-primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": _format_user_b(ex)})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
    messages.append({"role": "user", "content": _format_user_b(sample)})
    return messages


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


class OptimisedLLMEngine:
    def __init__(self, model_id=MODEL_ID, batch_size=BATCH_SIZE):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.batch_size = batch_size
        self.device = "cuda"
        print(f"[LLMEngine] Loading '{model_id}' (fp16) …")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, padding_side="left")
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = None
        for attn in ("flash_attention_2", "sdpa", "eager"):
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=torch.float16, device_map="auto",
                    trust_remote_code=True, attn_implementation=attn)
                print(f"[LLMEngine] Attention backend: {attn}")
                break
            except Exception as e:
                print(f"[LLMEngine] '{attn}' unavailable ({type(e).__name__}), next …")
        if self.model is None:
            raise RuntimeError("Could not load model")
        self.model.eval()
        print("[LLMEngine] Ready.")

    def generate_batch(self, messages_list, max_new_tokens=MAX_NEW_TOKENS):
        import torch
        results = []
        for bs in range(0, len(messages_list), self.batch_size):
            batch = messages_list[bs: bs + self.batch_size]
            texts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                     for m in batch]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                    truncation=True, max_length=3072).to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None,
                    pad_token_id=self.tokenizer.eos_token_id)
            prompt_len = inputs["input_ids"].shape[1]
            for out in outputs:
                results.append(self.tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip())
        return results


def run(args):
    print("[Data] Loading …")
    with open(TRAIN_PATH) as f:
        train_data = json.load(f)
    with open(TEST_PATH) as f:
        test_data = json.load(f)
    print(f"  Train: {len(train_data)} | Test: {len(test_data)}")

    retriever = SemanticRetriever(model_name=RETRIEVER_ID)
    retriever.fit(train_data)

    print("[Retrieval] Building prompts …")
    contexts     = [s["context"] for s in test_data]
    all_examples = retriever.retrieve_batch(contexts, top_k=TOP_K_EXAMPLES)
    msgs_list    = [build_prompt_b_improved(s, ex) for s, ex in zip(test_data, all_examples)]
    print(f"[Retrieval] Done. {len(msgs_list)} prompts.")

    llm = OptimisedLLMEngine(model_id=args.model, batch_size=args.batch_size)
    print(f"\n[LLM] Generating — batch={llm.batch_size}, max_new_tokens={MAX_NEW_TOKENS}, top_k={TOP_K_EXAMPLES}\n")

    t0, results, done = time.time(), [], 0
    for bs in range(0, len(msgs_list), llm.batch_size):
        batch_msgs  = msgs_list[bs: bs + llm.batch_size]
        batch_items = test_data[bs: bs + llm.batch_size]
        raw_batch   = llm.generate_batch(batch_msgs, max_new_tokens=MAX_NEW_TOKENS)
        for sample, raw in zip(batch_items, raw_batch):
            llm_triples = parse_triples(raw)
            pat_triples = pattern_type_terms(sample)
            merged = {tuple(t) for t in llm_triples} | {tuple(t) for t in pat_triples}
            final  = constrain_b([list(t) for t in merged], sample)
            results.append({"id": sample["id"],
                            "extended-primitive-ontology-triples": final})
        done   += len(batch_msgs)
        el      = time.time() - t0
        rate    = el / done
        print(f"  [B-v2] {done:>4}/{len(test_data)}  ({done/len(test_data)*100:5.1f}%)  "
              f"elapsed={el/60:5.1f}m  ETA={rate*(len(test_data)-done)/60:5.1f}m  "
              f"speed={rate:.2f}s/sample", flush=True)

    print(f"\n[LLM] Done in {(time.time()-t0)/60:.1f} min")
    out_path = OUTPUT_DIR / "task_b_improved_submission.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Output] Saved {len(results)} predictions → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()
    run(args)
