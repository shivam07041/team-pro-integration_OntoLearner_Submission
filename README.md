# LLMs4OL 2026 Challenge – pro-team Submission

## Overview

This repository contains our script-based submission for the **LLMs4OL 2026 Challenge**. The system performs ontology learning using a Large Language Model (LLM) together with semantic retrieval. The implementation is fully offline and uses locally hosted models to reproduce the submitted results.

---

# Project Structure

| File | Description |
|------|-------------|
| **main.py** | Primary entry point of the submission. Executes Task A, Task B, development evaluation, and packages the generated prediction files into a submission ZIP archive. |
| **START_HERE.py** | Core utility module containing model loading, retrieval utilities, prompt construction, JSON parsing, constraint handling, and common helper functions shared across tasks. |
| **task_a_flagship_v2.py** | Implementation of **Task A (Text → Primitive Ontology)** using retrieval-augmented prompting and batched LLM inference. This version was used to generate the submitted Task A predictions. |
| **task_b_reuse.py** | Implementation of **Task B (Ontology Extension Reuse)**. Generates ontology extensions while restricting predictions to the provided ontology vocabulary. |
| **evaluate_dev.py** | Local evaluation script for measuring performance on the development dataset. |
| **unittest.py** | Unit tests for validating critical parsing, generation, and utility components. |
| **requirements.txt** | Python dependencies required to execute the complete system. |

---

# Requirements

- Python 3.10 or later
- CUDA-enabled GPU (recommended for inference)
- Required Python packages listed in `requirements.txt`
- Local copies of the language model and sentence embedding model

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the System

## Run both Task A and Task B

```bash
CUDA_VISIBLE_DEVICES=3 python main.py --tasks a b
```

## Run only Task A

```bash
CUDA_VISIBLE_DEVICES=3 python main.py --tasks a
```

## Run only Task B

```bash
CUDA_VISIBLE_DEVICES=3 python main.py --tasks b
```

## Run Development Evaluation

```bash
CUDA_VISIBLE_DEVICES=3 python main.py --dev-eval
```

## Package Existing Predictions

```bash
python main.py --package
```

---

# Output

The generated prediction files are written to the `outputs/` directory.

When both tasks are executed, `main.py` automatically creates a ZIP archive containing the generated prediction files for submission.

---

# Model Configuration

This implementation reproduces the submitted results using locally hosted models.

If running the system on another machine, update the local model paths in the configuration (e.g., `START_HERE.py` or the command-line arguments passed to `main.py`) so they point to the correct local model locations.

---

# Entry Point

The official entry point of this submission is:

```text
main.py
```

---

# Reproducibility

This repository contains the implementation used to generate our submitted predictions for the LLMs4OL 2026 Challenge. To reproduce the reported results, use the same model checkpoints, datasets, inference settings, and generation parameters used during our experiments.
