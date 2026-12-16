import datetime
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download


def size_category(n: int) -> str:
    if n < 1_000:
        return "n<1K"
    if n < 10_000:
        return "1K<n<10K"
    if n < 100_000:
        return "10K<n<100K"
    return "100K<n<1M"


def build_readme(repo_id: str, total_rows: int, domains: list[str], models: list[str]) -> str:
    updated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    domain_bullets = "\n".join(f"- {d}" for d in sorted(domains)[:20])
    model_list = ", ".join(f"`{m}`" for m in sorted(models))

    return f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - code
  - python
  - debugging
  - bug-fixing
  - synthetic
  - rlvr
  - pytest-verified
pretty_name: Python BugFix RLVR (Pytest-Verified)
size_categories:
  - {size_category(total_rows)}
---

# Python BugFix RLVR (Pytest-Verified)

A synthetic, **execution-verified** Python 3.11 debugging and program-repair dataset designed for Reinforcement Learning with Verifiable Rewards (RLVR), coding evaluation, and bug-localization fine-tuning.

* **Verified samples:** `{total_rows:,}` (last compacted: `{updated}`)
* **Runtime requirement:** Python 3.11 standard library only (zero external packages, zero network or shell dependencies)
* **Verification standard:** Every row passes an automated static AST safety check, a **double-gate `pytest` execution check**, and an independent LLM quality audit (score >= 4/5).

## Verification Pipeline

1. **Task Partitioning:** Independent problem specifications are generated across diverse backend, systems, and data-processing domains.
2. **AST Safety Gate:** Submissions are parsed statically to block unsafe imports (`subprocess`, `socket`, `os.environ`, `eval`, etc.).
3. **Double-Gate `pytest` Execution:**
   * **Gate 1 (Reproducible Bug):** Running `pytest` against `buggy_code` must execute cleanly and fail assertions (`exit code == 1`).
   * **Gate 2 (Verified Fix):** Running the exact same `pytest` suite against `fixed_code` must pass 100% (`exit code == 0`).
4. **Quality & Reasoning Audit:** Passing tasks are scored (1–5) for defect realism and test rigor, producing step-by-step `root_cause_reasoning`. Only rows scoring 4 or 5 are kept.

## Schema

| Column | Description |
| :--- | :--- |
| `id` | Deterministic SHA-256 prefix for deduplication |
| `domain` | Problem domain |
| `bug_class` | Category of production defect |
| `problem_spec` | Specification of expected module behavior |
| `buggy_code` | Self-contained Python 3.11 module containing one subtle defect |
| `test_code` | `pytest` unit test suite exposing the defect |
| `failure_traceback` | Real captured `pytest` failure output on `buggy_code` |
| `fixed_code` | Minimal corrected module passing 100% of `test_code` |
| `bug_summary` | Concise 1-sentence defect summary |
| `root_cause_reasoning` | Step-by-step explanation of why `buggy_code` fails and how `fixed_code` resolves it |
| `quality_score` | Automated audit score (`4` or `5`) |
| `generator_model` | Model that drafted the verified candidate |
| `judge_model` | Model that audited the verified row |
| `created_at` | UTC ISO-8601 timestamp |

## Quick Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}", split="train")
print(ds[0]["bug_summary"])
print(ds[0]["failure_traceback"])
