"""
LLMs4OL 2026 - Task A (Flagship) IMPROVED — full test-set runner
================================================================
Produces an IMPROVED submission WITHOUT touching the baseline.

  Baseline output : outputs/task_a_submission.json          (unchanged)
  Improved output : outputs/task_a_improved_submission.json  (new)

Improvements (validated on 100-sample dev split, seed=42):
    GraphSim  0.4892 -> 0.5374 exact   |   0.6178 -> 0.6659 fuzzy   (+0.048)
  driven by:
  - sharpened prompt: copy terms EXACTLY as they appear in the text,
    explicit signal-phrase -> relation mapping, extract only stated relations
  - top_k few-shot examples: 3 -> 5
  - max_new_tokens: 512 -> 900  (fixes truncation on the ~10% long samples)

Run on GPU 3:

  CUDA_VISIBLE_DEVICES=3 python3 task_a_flagship_v2.py > run_a_v2.log 2>&1 &
"""
import json
import re
import os
import time
import argparse
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

TRAIN_PATH = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskA-Flagship/train_task_a.json"
TEST_PATH  = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskA-Flagship/test_task_a_input.json"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID     = "/data1/Kuldeep/models/Qwen2.5-14B-Instruct"
RETRIEVER_ID = "/data1/Kuldeep/models/all-MiniLM-L6-v2"

TOP_K_EXAMPLES = 5     # improved: was 3
MAX_NEW_TOKENS = 900   # improved: was 512 (fixes long-sample truncation)
BATCH_SIZE     = 10
MAX_INPUT_LEN  = 3072
MAX_EX_CONTEXT_CHARS = 900
MAX_EX_TRIPLES       = 16

from START_HERE import SemanticRetriever, parse_triples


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


def build_prompt_improved(context: str, examples: list) -> list:
    messages = [{"role": "system", "content": SYS_A_IMPROVED}]
    for ex in examples:
        ex_ctx     = ex["context"][:MAX_EX_CONTEXT_CHARS]
        ex_triples = ex.get("primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": f"TEXT:\n{ex_ctx}"})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
    messages.append({"role": "user", "content": f"TEXT:\n{context}"})
    return messages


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
                                    truncation=True, max_length=MAX_INPUT_LEN).to(self.device)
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
    msgs_list    = [build_prompt_improved(c, ex) for c, ex in zip(contexts, all_examples)]
    print(f"[Retrieval] Done. {len(msgs_list)} prompts.")

    llm = OptimisedLLMEngine(model_id=args.model, batch_size=args.batch_size)
    print(f"\n[LLM] Generating — batch={llm.batch_size}, max_new_tokens={MAX_NEW_TOKENS}, top_k={TOP_K_EXAMPLES}\n")

    t0, results, done = time.time(), [], 0
    for bs in range(0, len(msgs_list), llm.batch_size):
        batch_msgs  = msgs_list[bs: bs + llm.batch_size]
        batch_items = test_data[bs: bs + llm.batch_size]
        raw_batch   = llm.generate_batch(batch_msgs, max_new_tokens=MAX_NEW_TOKENS)
        for sample, raw in zip(batch_items, raw_batch):
            triples = parse_triples(raw)
            seen, deduped = set(), []
            for t in triples:
                tt = tuple(t)
                if tt not in seen:
                    seen.add(tt)
                    deduped.append(list(t))
            results.append({"id": sample["id"],
                            "primitive-ontology-triples": deduped})
        done += len(batch_msgs)
        el    = time.time() - t0
        rate  = el / done
        print(f"  [A-v2] {done:>4}/{len(test_data)}  ({done/len(test_data)*100:5.1f}%)  "
              f"elapsed={el/60:5.1f}m  ETA={rate*(len(test_data)-done)/60:5.1f}m  "
              f"speed={rate:.2f}s/sample", flush=True)

    print(f"\n[LLM] Done in {(time.time()-t0)/60:.1f} min")
    out_path = OUTPUT_DIR / "task_a_improved_submission.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Output] Saved {len(results)} predictions → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()
    run(args)
