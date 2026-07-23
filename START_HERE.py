"""
START_HERE.py — LLMs4OL 2026
=============================================================
Central module used by:
  - test_20_samples.py       (5-sample sanity test)
  - eval_20_train_samples.py (3-sample dev eval)
  - run_all.py               (full pipeline via task_a/b/c files)

Exports:
  LLMEngine            — loads Qwen2.5-14B-Instruct from local disk
  SemanticRetriever    — sentence-transformer retriever with batch support
  build_messages_a     — few-shot prompt builder for Task A
  build_messages_b     — few-shot prompt builder for Task B
  parse_triples        — robust JSON triple parser
  constrain_b          — Task B constraint filter (terms/types vocab)
  pattern_extract      — regex-based triple extraction (Task A augmentation)
  pattern_taxonomy     — pattern-based is-a discovery (Task C)
  filter_taxonomy      — filter triples to valid type set (Task C)
  SYS_C                — system prompt string for Task C

Models are loaded from LOCAL disk (no internet needed):
  LLM      : /data1/Kuldeep/models/Qwen2.5-14B-Instruct
  Retriever: /data1/Kuldeep/models/all-MiniLM-L6-v2

GPU targeting: set CUDA_VISIBLE_DEVICES=3 to use GPU 3 exclusively.
  CUDA_VISIBLE_DEVICES=3 python run_all.py --tasks a b
"""

import json
import re
import os
# Use expandable memory segments — avoids fragmentation on large batches
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
from typing import Optional
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Local model paths — on the A100 machine at /data1/Kuldeep/models/
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL_ID    = "/data1/Kuldeep/models/Qwen2.5-14B-Instruct"
RETRIEVER_MODEL_ID  = "/data1/Kuldeep/models/all-MiniLM-L6-v2"


# ─────────────────────────────────────────────────────────────────────────────
# System prompts
# ─────────────────────────────────────────────────────────────────────────────
SYS_A = """You are an expert ontology engineer. Extract primitive ontology triples from a text passage.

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
  "has part"         — whole-part
  "part_of"          — inverse part-whole

Output format (strict JSON, short terms only):
[["short term", "is-a", "short parent term"], ...]"""


SYS_B = """You are an expert ontology engineer performing ONTOLOGY EXTENSION.

You will receive:
1. A text passage (context)
2. An existing ontology (initial triples)
3. New terms to type (terms) — SHORT noun phrases
4. Available types (types) — SHORT noun phrases

Your task: Generate EXTENDED triples using the given terms and types.

CRITICAL RULES:
1. Subject and object MUST be SHORT noun phrases from the provided terms/types lists.
2. Use "is-a" for subclass relationships (most common).
3. Do NOT invent new terms — only use terms from the provided lists.
4. Do NOT repeat triples already in the initial ontology.
5. Output ONLY a JSON array. No explanation.

Valid relations: "is-a", "instance-of", "disjoint with", "equivalent class", "has part", "part_of"

Format: [["term", "is-a", "type"], ...]"""


SYS_C = """You are an ontology expert specializing in taxonomy construction.

Given a list of concept types from a domain ontology, identify ALL valid is-a (subclass) relationships.

Rules:
- A is-a B means "A is a subtype/subclass of B" (A is more specific, B is more general)
- Only output relationships clearly supported by the concept names
- Do NOT invent relationships not supported by the names
- Output ONLY a JSON array of [child, "is-a", parent] triples
- Use EXACT names from the provided list

Format: [["child1", "is-a", "parent1"], ["child2", "is-a", "parent2"], ...]"""


# ─────────────────────────────────────────────────────────────────────────────
# LLM Engine — Qwen2.5-14B-Instruct (4-bit NF4, A100 optimised)
# ─────────────────────────────────────────────────────────────────────────────
class LLMEngine:
    """
    Loads a causal LM from local disk with optional 4-bit quantization.

    Local model path: /data1/Kuldeep/models/Qwen2.5-14B-Instruct
    (28 GB weights on disk, ~8 GB in 4-bit NF4 on GPU)

    On A100 80 GB (GPU 3):
      - 4-bit Qwen2.5-14B uses ~10 GB VRAM → fits easily
      - --no-quant (fp16) uses ~28 GB model + ~35GB KV cache at batch=12 → ~65-70GB
      - Input truncated to 2048 tokens to keep KV cache bounded
      - set CUDA_VISIBLE_DEVICES=3 to use GPU 3 exclusively

    Args:
        model_id     : local path or HF model id
                       (default: /data1/Kuldeep/models/Qwen2.5-14B-Instruct)
        quantize_4bit: Enable NF4 4-bit quantization (default: True)
        batch_size   : Max samples per forward pass (default: 8)
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        quantize_4bit: bool = False,   # fp16 default — A100 80GB has plenty of VRAM
        batch_size: int = 12,          # fp16 14B + 2048 token inputs → ~65-70GB used
    ):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        self.batch_size = batch_size
        self.device = "cuda"

        print(f"[LLMEngine] Loading '{model_id}' ...")
        print(f"[LLMEngine] Local path exists: {Path(model_id).exists() if model_id.startswith('/') else 'N/A (HF Hub)'}")

        bnb_config = None
        if quantize_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            print("[LLMEngine] 4-bit NF4 quantization enabled")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, padding_side="left"
        )
        # CRITICAL: truncate from the LEFT so the actual query + generation
        # prompt at the END is always preserved. Right-truncation was cutting
        # off the question, making the model continue few-shot text as prose.
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # With 4-bit quantization, device_map must be "auto" but we cannot
        # call .to() afterwards — accelerate handles placement internally.
        # Without quantization, load in fp16 directly onto the GPU.
        if quantize_4bit:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            _model = None
            for attn in ("flash_attention_2", "sdpa", "eager"):
                try:
                    _model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        trust_remote_code=True,
                        attn_implementation=attn,
                    )
                    print(f"[LLMEngine] Attention backend: {attn}")
                    break
                except Exception as e:
                    print(f"[LLMEngine] '{attn}' unavailable ({type(e).__name__}), trying next …")
            if _model is None:
                raise RuntimeError("Could not load model with any attention backend")
            self.model = _model
        self.model.eval()
        print("[LLMEngine] Ready.")

    def _render(self, messages: list) -> str:
        """Apply chat template to a single message list."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate_batch(
        self,
        messages_list: list,
        max_new_tokens: int = 256,
    ) -> list[str]:
        """
        Generate responses for a list of message lists.
        Automatically batches into self.batch_size chunks.

        Returns list of decoded strings (one per input).
        """
        import torch

        results = []
        total = len(messages_list)

        for batch_start in range(0, total, self.batch_size):
            batch = messages_list[batch_start : batch_start + self.batch_size]
            texts = [self._render(m) for m in batch]

            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3072,   # left-truncation keeps the query; caps logits spike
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
                decoded = self.tokenizer.decode(
                    out[prompt_len:], skip_special_tokens=True
                )
                results.append(decoded.strip())

        return results

    def generate(self, messages: list, max_new_tokens: int = 512) -> str:
        """Single-sample convenience wrapper."""
        return self.generate_batch([messages], max_new_tokens=max_new_tokens)[0]


# ─────────────────────────────────────────────────────────────────────────────
# Semantic Retriever — all-MiniLM-L6-v2
# ─────────────────────────────────────────────────────────────────────────────
class SemanticRetriever:
    """
    Dense retriever using sentence-transformers.

    Model cache: ~/.cache/huggingface/hub/  (same as LLMEngine)
    Default model: /data1/Kuldeep/models/all-MiniLM-L6-v2

    fit(train_data)              — encode all training samples
    retrieve(query, top_k)       — top-k for a single query
    retrieve_batch(queries, top_k) — top-k for a list of queries (returns list of lists)
    """

    def __init__(self, model_name: str = RETRIEVER_MODEL_ID):
        from sentence_transformers import SentenceTransformer
        print(f"[Retriever] Loading '{model_name}' ...")
        self.model = SentenceTransformer(model_name, device="cuda")
        self.train_embeddings: Optional[np.ndarray] = None
        self.train_data: list = []
        print("[Retriever] Ready.")

    def fit(self, train_data: list):
        """Encode all training contexts into dense vectors."""
        self.train_data = train_data
        contexts = [item["context"] for item in train_data]
        print(f"[Retriever] Encoding {len(train_data)} examples ...")
        self.train_embeddings = self.model.encode(
            contexts,
            batch_size=512,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        print("[Retriever] Done.")

    def retrieve(self, query: str, top_k: int = 5) -> list:
        """Return top-k training examples most similar to query."""
        q_emb = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )
        scores = (self.train_embeddings @ q_emb.T).squeeze()
        indices = np.argpartition(scores, -top_k)[-top_k:]
        indices = indices[np.argsort(scores[indices])[::-1]]
        return [self.train_data[i] for i in indices]

    def retrieve_batch(self, queries: list, top_k: int = 5) -> list[list]:
        """
        Retrieve top-k examples for each query in a batch.
        Returns list of lists (one list per query).
        """
        q_embs = self.model.encode(
            queries,
            batch_size=256,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        # scores: [n_queries, n_train]
        scores = q_embs @ self.train_embeddings.T

        results = []
        for row in scores:
            indices = np.argpartition(row, -top_k)[-top_k:]
            indices = indices[np.argsort(row[indices])[::-1]]
            results.append([self.train_data[i] for i in indices])
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Builders
# ─────────────────────────────────────────────────────────────────────────────
# Bounds to keep few-shot prompts small so the QUERY always fits in the window.
MAX_EX_CONTEXT_CHARS = 900   # cap each example's context text
MAX_EX_TRIPLES       = 12    # cap each example's answer to N triples


def build_messages_a(context: str, examples: list) -> list:
    """
    Build few-shot chat messages for Task A.
    context  : raw text for the test sample
    examples : list of training dicts with 'context' and 'primitive-ontology-triples'

    Each example is length-bounded so the real query + generation prompt never
    get truncated away (that was causing prose/copy outputs).
    """
    messages = [{"role": "system", "content": SYS_A}]
    for ex in examples:
        ex_ctx     = ex["context"][:MAX_EX_CONTEXT_CHARS]
        ex_triples = ex.get("primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": f"TEXT:\n{ex_ctx}"})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
    messages.append({"role": "user", "content": f"TEXT:\n{context}"})
    return messages


def build_messages_b(sample: dict, examples: list) -> list:
    """
    Build few-shot chat messages for Task B.
    sample   : test dict with context, terms, types, initial-primitive-ontology-triples
    examples : training dicts with same keys + extended-primitive-ontology-triples
    """
    messages = [{"role": "system", "content": SYS_B}]
    for ex in examples:
        ex_triples = ex.get("extended-primitive-ontology-triples", [])[:MAX_EX_TRIPLES]
        messages.append({"role": "user",      "content": _format_user_b(ex)})
        messages.append({"role": "assistant", "content": json.dumps(ex_triples)})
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
# Triple Parser — robust JSON extraction from raw LLM output
# ─────────────────────────────────────────────────────────────────────────────
def parse_triples(raw: str) -> list:
    """
    Extract a list of [subject, relation, object] triples from raw LLM output.
    Tries direct JSON parse → regex JSON block → line-by-line fallback.
    """
    raw = raw.strip()

    # 1. Direct parse
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return _clean_triples(result)
    except Exception:
        pass

    # 2. Extract first [...] block
    match = re.search(r'\[[\s\S]*\]', raw)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return _clean_triples(result)
        except Exception:
            pass

    # 3. Line-by-line pattern fallback
    triples = []
    for pat in [
        r'"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"',
        r"'([^']+)'\s*,\s*'([^']+)'\s*,\s*'([^']+)'"
    ]:
        for line in raw.split('\n'):
            for s, r, o in re.findall(pat, line):
                triples.append([s.strip(), r.strip(), o.strip()])

    return _clean_triples(triples)


def _clean_triples(triples: list) -> list:
    """Validate and normalise triples to lowercase strings."""
    cleaned = []
    for t in triples:
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            continue
        s, r, o = [str(x).strip().lower() for x in t]
        if not s or not r or not o:
            continue
        if s == o and r in {"is-a", "instance-of"}:
            continue  # drop self-loops
        cleaned.append([s, r, o])
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Task B — Constraint Filter
# ─────────────────────────────────────────────────────────────────────────────
def constrain_b(triples: list, sample: dict) -> list:
    """
    Keep only triples where at least one endpoint (subject or object)
    is in the known vocabulary: sample terms + types + nodes from initial triples.
    Removes duplicates of initial triples.
    """
    terms = {t.lower().strip() for t in sample.get("terms", [])}
    types = {t.lower().strip() for t in sample.get("types", [])}

    # Include nodes already in initial ontology
    for t in sample.get("initial-primitive-ontology-triples", []):
        if len(t) == 3:
            terms.add(str(t[0]).lower().strip())
            types.add(str(t[2]).lower().strip())

    known = terms | types

    # Build set of initial triples to avoid duplicates
    initial_set = {
        tuple(str(x).lower().strip() for x in t)
        for t in sample.get("initial-primitive-ontology-triples", [])
        if len(t) == 3
    }
    seen = set(initial_set)

    filtered = []
    for triple in triples:
        tt = tuple(triple)
        if tt in seen:
            continue
        subj, rel, obj = triple
        if not known or subj in known or obj in known:
            filtered.append(triple)
            seen.add(tt)

    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# Task A — Pattern-based triple extraction (regex augmentation)
# ─────────────────────────────────────────────────────────────────────────────
def pattern_extract(context: str) -> list:
    """
    High-precision rule-based triple extraction.
    Used to supplement / back-fill LLM output for Task A.
    """
    triples = []
    text = context.lower()

    # "X is a type/subtype/kind of Y"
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

    # "X is a Y" (narrow window to avoid noise)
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

    return _clean_triples(triples)


# ─────────────────────────────────────────────────────────────────────────────
# Task C — Pattern-based taxonomy (substring/suffix heuristics)
# ─────────────────────────────────────────────────────────────────────────────
def pattern_taxonomy(types: list) -> list:
    """
    Generate high-precision is-a triples from type names alone.
    Rules:
      - "consolidation model" is-a "consolidation"  (suffix rule)
      - "ceramic beam"        is-a "beam"            (prefix rule)
    """
    triples = []
    types_lower = [t.lower() for t in types]
    seen: set = set()

    _child_suffixes = [
        " characteristic", " model", " property", " type", " state",
        " parameter", " condition", " constraint", " category", " class",
        " value", " method", " process", " mechanism", " variable",
        " system", " structure", " component", " element", " unit",
        " function", " operation", " result", " output", " input",
    ]

    for i, (t, tl) in enumerate(zip(types, types_lower)):
        for j, (p, pl) in enumerate(zip(types, types_lower)):
            if i == j:
                continue
            key = (tl, pl)
            if key in seen:
                continue
            # Suffix rule: tl ends with pl + known_suffix
            for suffix in _child_suffixes:
                if tl == pl + suffix or tl.endswith(" " + pl + suffix):
                    seen.add(key)
                    triples.append([t, "is-a", p])
                    break
            # Prefix rule: tl starts with pl + space → t is more specific
            if tl.startswith(pl + " ") and key not in seen:
                seen.add(key)
                triples.append([t, "is-a", p])

    return triples


# ─────────────────────────────────────────────────────────────────────────────
# Task C — Filter taxonomy triples to valid type set
# ─────────────────────────────────────────────────────────────────────────────
def filter_taxonomy(triples: list, types_set: set) -> list:
    """
    Keep only triples where BOTH child and parent are in types_set.
    Deduplicates and removes self-loops.
    """
    types_lower = {t.lower().strip() for t in types_set}
    seen: set = set()
    result = []

    for t in triples:
        if len(t) != 3:
            continue
        child, rel, parent = t
        cl = child.lower().strip()
        pl = parent.lower().strip()
        if cl == pl:
            continue  # no self-loops
        if cl in types_lower and pl in types_lower:
            key = (cl, rel.lower().strip(), pl)
            if key not in seen:
                seen.add(key)
                result.append([child, rel, parent])

    return result
