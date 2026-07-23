"""
LLMs4OL 2026 - Task A (Flagship): Text → Primitive Ontology Triples
=======================================================================
Strategy: Few-shot prompting with Qwen2.5-14B-Instruct (fp16, A100 optimised)
          backed by semantic retrieval (RAG) for relevant training examples.

Optimisations vs baseline:
  - batch_size=20  (was 12) — uses ~72-75GB of A100 80GB, ~40% faster
  - max_new_tokens=256      — gold triples are always short, 512 wastes time
  - TOP_K=5 few-shot        — more context = better extraction quality
  - max_length=3072         — was 2048, lets longer contexts fit
  - Flash-Attention2        — halves attention memory, enables bigger batches
  - Retriever on GPU        — fast batched encoding before LLM loads
  - Pattern augment         — regex fallback fills gaps from LLM misses
"""

import json
import re
import os
import time
import argparse
from pathlib import Path
import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ─────────────────────────────────────────────────────────────────────────────
# Config  — tune these for quality vs speed
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_PATH = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskA-Flagship/train_task_a.json"
TEST_PATH  = Path(__file__).parent.parent / "LLMs4OL-Challenge/2026/TaskA-Flagship/test_task_a_input.json"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID       = "/data1/Kuldeep/models/Qwen2.5-14B-Instruct"
RETRIEVER_ID   = "/data1/Kuldeep/models/all-MiniLM-L6-v2"

TOP_K_EXAMPLES = 3    # 3 bounded few-shot examples — keeps query inside window
MAX_NEW_TOKENS = 512  # some ontologies have 30+ triples — need room to emit them
BATCH_SIZE     = 10   # 152k-vocab logits.float() spike scales w/ batch×seqlen;
                      # batch=10 @ 3072 tok → ~28GB spike + 28GB model ≈ 60GB (safe)
MAX_INPUT_LEN  = 3072 # left-truncation keeps the query at the end

# Bound each few-shot example so the QUERY never gets truncated away
MAX_EX_CONTEXT_CHARS = 900
MAX_EX_TRIPLES       = 12


# ─────────────────────────────────────────────────────────────────────────────
# System prompt (matches START_HERE.SYS_A — keep in sync)
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert ontology engineer. Extract primitive ontology triples from a text passage.

A triple is [subject, relation, object].

CRITICAL RULES:
1. Subject and object MUST be SHORT noun phrases (2-8 words). NEVER use full sentences.
2. Use "is-a" for subclass/subtype relationships (use this 90%+ of the time).
3. Use "instance-of" only when a specific individual belongs to a class.
4. Extract the ONTOLOGY STRUCTURE — concept hierarchies, not document summaries.
5. Terms must be minimal: "electric vehicle" not "an electric vehicle is a type of car that..."
6. Output ONLY a JSON array. No explanation, no markdown.

Valid relations (prefer "is-a"):
  "is-a"             — subclass/subtype (MOST COMMON)
  "instance-of"      — individual belongs to a class
  "equivalent class" — two classes are the same
  "disjoint with"    — two classes are mutually exclusive
  "has part"         — whole-part relationship
  "part_of"          — inverse part-whole

Output format (strict JSON, short terms only):
[["short term", "is-a", "short parent term"], ...]"""


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────
def build_prompt(context: str, examples: list) -> list:
    """Build few-shot chat messages for Task A (length-bounded examples)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        ex_ctx     = ex["context"][:MAX_EX_CONTEXT_CHARS]
        ex_triples = ex.get("primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": f"TEXT:\n{ex_ctx}"})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
    messages.append({"role": "user", "content": f"TEXT:\n{context}"})
    return messages


# ─────────────────────────────────────────────────────────────────────────────
# Triple parser & validator
# ─────────────────────────────────────────────────────────────────────────────
def parse_triples(raw: str) -> list:
    """Extract JSON triple array from raw LLM output (robust)."""
    raw = raw.strip()
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return validate_triples(result)
    except Exception:
        pass
    match = re.search(r'\[[\s\S]*\]', raw)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return validate_triples(result)
        except Exception:
            pass
    triples = []
    for pat in [r'"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"',
                r"'([^']+)'\s*,\s*'([^']+)'\s*,\s*'([^']+)'"]:
        for line in raw.split('\n'):
            for s, r, o in re.findall(pat, line):
                triples.append([s.strip(), r.strip(), o.strip()])
    return validate_triples(triples)


def validate_triples(triples: list) -> list:
    cleaned = []
    for t in triples:
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            continue
        s, r, o = [str(x).strip().lower() for x in t]
        if not s or not r or not o:
            continue
        if s == o and r in {"is-a", "instance-of"}:
            continue
        # drop overly long terms (likely sentence fragments, not concepts)
        if len(s.split()) > 10 or len(o.split()) > 10:
            continue
        cleaned.append([s, r, o])
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Pattern-based extraction (regex augmentation — fills LLM gaps)
# ─────────────────────────────────────────────────────────────────────────────
def pattern_extract(context: str) -> list:
    triples = []
    text = context.lower()

    # "X is a type/subtype/subclass/kind/category of Y"
    for m in re.finditer(
        r'(?:^|[.;])([^.;]{5,80}) is (?:a )?(?:type|subtype|subclass|kind|category) of ([^.;]{3,60})[.;,]',
        text
    ):
        triples.append([m.group(1).strip(), "is-a", m.group(2).strip()])

    # "X is classified/categorized/defined as Y"
    for m in re.finditer(
        r'([^.;]{5,80}) is (?:classified|categorized|defined) as (?:a |an )?([^.;]{3,60})[.;,]',
        text
    ):
        triples.append([m.group(1).strip(), "instance-of", m.group(2).strip()])

    # "X is a Y" (tight word-count guard)
    for m in re.finditer(
        r'(?:^|[.;,])\s*(?:the |a |an )?([a-z][\w\s()-]{3,50}) is (?:a |an )([a-z][\w\s()-]{3,50})[.;,]',
        text
    ):
        s, o = m.group(1).strip(), m.group(2).strip()
        if len(s.split()) <= 8 and len(o.split()) <= 8:
            triples.append([s, "instance-of", o])

    # "X falls under / belongs to / is part of Y"
    for m in re.finditer(
        r'([^.;]{5,60}) (?:falls under|belongs to|is part of) (?:the )?([^.;]{3,60})[.;,]',
        text
    ):
        triples.append([m.group(1).strip(), "part_of", m.group(2).strip()])

    return validate_triples(triples)


# ─────────────────────────────────────────────────────────────────────────────
# LLM Engine — loaded here directly for Flash-Attention2 support
# ─────────────────────────────────────────────────────────────────────────────
class OptimisedLLMEngine:
    """
    Qwen2.5-14B-Instruct in fp16 with Flash-Attention 2.
    Flash-Attention halves the attention memory → allows batch_size=20 on 80GB.
    Falls back gracefully if flash-attn is not installed.
    """

    def __init__(self, model_id: str = MODEL_ID, batch_size: int = BATCH_SIZE):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.batch_size = batch_size
        self.device = "cuda"

        print(f"[LLMEngine] Loading '{model_id}' (fp16) …")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, padding_side="left"
        )
        # Left-truncate so the query + generation prompt at the end survive.
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Attention backend: flash_attention_2 (if installed) → sdpa (built-in,
        # memory-efficient, no install) → eager (last resort).
        self.model = None
        for attn in ("flash_attention_2", "sdpa", "eager"):
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                    attn_implementation=attn,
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
        total = len(messages_list)

        for batch_start in range(0, total, self.batch_size):
            batch = messages_list[batch_start: batch_start + self.batch_size]
            texts = [
                self.tokenizer.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True
                )
                for m in batch
            ]

            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_LEN,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            prompt_len = inputs["input_ids"].shape[1]
            for out in outputs:
                decoded = self.tokenizer.decode(out[prompt_len:], skip_special_tokens=True)
                results.append(decoded.strip())

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run(args):
    from START_HERE import SemanticRetriever

    # Load data
    print("[Data] Loading training data …")
    with open(TRAIN_PATH) as f:
        train_data = json.load(f)
    print("[Data] Loading test data …")
    with open(TEST_PATH) as f:
        test_data = json.load(f)
    print(f"  Train: {len(train_data)} | Test: {len(test_data)}")

    # Build retriever FIRST (uses GPU but releases before LLM loads)
    retriever = SemanticRetriever(model_name=RETRIEVER_ID)
    retriever.fit(train_data)

    # Pre-build ALL prompts — batched retrieval is fast (single GPU forward pass)
    print("[Retrieval] Building prompts for all test samples …")
    contexts     = [s["context"] for s in test_data]
    all_examples = retriever.retrieve_batch(contexts, top_k=TOP_K_EXAMPLES)
    msgs_list    = [build_prompt(ctx, exs) for ctx, exs in zip(contexts, all_examples)]
    print(f"[Retrieval] Done. {len(msgs_list)} prompts ready.")

    # Load LLM (fp16 + flash-attn2, batch_size=20)
    batch_size = getattr(args, 'batch_size', BATCH_SIZE)
    llm = OptimisedLLMEngine(model_id=args.model, batch_size=batch_size)

    # Batch generate with live ETA
    print(f"\n[LLM] Generating — batch_size={llm.batch_size}, max_new_tokens={MAX_NEW_TOKENS}")
    print(f"[LLM] Total samples: {len(test_data)} | "
          f"Total batches: {(len(test_data) + llm.batch_size - 1) // llm.batch_size}\n")

    t_start = time.time()
    results = []
    done    = 0

    for batch_start in range(0, len(msgs_list), llm.batch_size):
        batch_msgs  = msgs_list[batch_start: batch_start + llm.batch_size]
        batch_items = test_data[batch_start: batch_start + llm.batch_size]

        raw_batch = llm.generate_batch(batch_msgs, max_new_tokens=MAX_NEW_TOKENS)

        for sample, raw in zip(batch_items, raw_batch):
            # LLM output only — clean JSON now that truncation is fixed.
            # (Regex pattern_extract produced sentence-fragment junk that hurt
            #  precision, so it is intentionally not merged here.)
            llm_triples = parse_triples(raw)
            # dedupe while preserving order
            seen, triples = set(), []
            for t in llm_triples:
                tt = tuple(t)
                if tt not in seen:
                    seen.add(tt)
                    triples.append(list(t))
            results.append({
                "id": sample["id"],
                "primitive-ontology-triples": triples,
            })

        done    += len(batch_msgs)
        elapsed  = time.time() - t_start
        rate     = elapsed / done
        eta      = rate * (len(test_data) - done)
        pct      = done / len(test_data) * 100
        print(
            f"  [A] {done:>4}/{len(test_data)}  ({pct:5.1f}%)  "
            f"elapsed={elapsed/60:5.1f}m  ETA={eta/60:5.1f}m  "
            f"speed={rate:.2f}s/sample",
            flush=True,
        )

    elapsed = time.time() - t_start
    print(f"\n[LLM] Done in {elapsed/60:.1f} min  avg {elapsed/len(test_data):.2f}s/sample")

    out_path = OUTPUT_DIR / "task_a_submission.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Output] Saved {len(results)} predictions → {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLMs4OL Task A - Flagship")
    parser.add_argument("--model",       default=MODEL_ID)
    parser.add_argument("--no-quant",    action="store_true", default=True)
    parser.add_argument("--batch-size",  type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    run(args)
