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
    fence = "`" * 3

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

{fence}python
from datasets import load_dataset

ds = load_dataset("{repo_id}", split="train")
print(ds[0]["bug_summary"])
print(ds[0]["failure_traceback"])
{fence}

## Generation & Audit Models

Synthetic candidates and reasoning audits were produced using: {model_list}.

## Sample Domains Covered

{domain_bullets}
"""


def main():
    repo_id = os.environ["HF_DATASET_REPO"].strip()
    hf_token = os.environ["HF_TOKEN"].strip()
    squash = os.environ.get("SQUASH_HISTORY", "true").lower() == "true"

    api = HfApi(token=hf_token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    parquet_files = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))
    if not parquet_files:
        print("No parquet shards found to compact.")
        return

    deduped = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for rf in parquet_files:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=rf,
                repo_type="dataset",
                token=hf_token,
                local_dir=tmp / "dl",
            )
            local = hf_hub_download(
                repo_id=repo_id,
                filename=rf,
                repo_type="dataset",
                token=hf_token,
                local_dir=tmp / "dl",
            )
            MODEL_RENAMES = {
                "gemini-4-neon-thinking": "gemini-4-neon-high",
                "gemini-4-neon-thinking-medium": "gemini-4-neon-medium",
                "gemini-4-neon": "gemini-4-neon-medium",
            }
            for r in pq.read_table(local).to_pylist():
                for col in ("judge_model", "generator_model"):
                    val = r.get(col) or ""
                    if val:
                        r[col] = "+".join(MODEL_RENAMES.get(p.strip(), p.strip()) for p in val.split("+"))
                        
            for r in pq.read_table(local).to_pylist():
                if not (r.get("bug_summary") or "").strip():
                    text = (r.get("root_cause_reasoning") or "").strip()
                    if text.startswith("1. "):
                        text = text[3:].strip()
                    first = text.split(". ", 1)[0].strip()
                    r["bug_summary"] = (
                        first if first.endswith(".") else (first + "." if first else "")
                    ) or r.get("bug_class", "")
                rid = r.get("id")
                if rid and rid not in deduped:
                    deduped[rid] = r

        clean_rows = sorted(deduped.values(), key=lambda x: x.get("created_at", ""))

        clean_rows = sorted(deduped.values(), key=lambda x: x.get("created_at", ""))
        if not clean_rows:
            return

        out_repo_path = "data/train-00000-of-00001.parquet"
        local_merged = tmp / "train-00000-of-00001.parquet"
        pq.write_table(
            pa.Table.from_pylist(clean_rows),
            local_merged,
            compression="snappy",
            write_page_index=True,
        )

        domains = list({r.get("domain", "general") for r in clean_rows if r.get("domain")})
        models = list(
            {r["generator_model"] for r in clean_rows if r.get("generator_model")}
            | {r["judge_model"] for r in clean_rows if r.get("judge_model")}
        )
        readme_path = tmp / "README.md"
        readme_path.write_text(build_readme(repo_id, len(clean_rows), domains, models), encoding="utf-8")

        operations = [
            CommitOperationAdd(path_in_repo=out_repo_path, path_or_fileobj=str(local_merged)),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)),
        ]
        for old_file in parquet_files:
            if old_file != out_repo_path:
                operations.append(CommitOperationDelete(path_in_repo=old_file))

        api.create_commit(
            repo_id=repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Compact {len(clean_rows)} verified rows and update README",
        )
        print(f"Committed {out_repo_path} and README.md ({len(clean_rows)} rows).")

    if squash:
        api.super_squash_history(
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Squash history ({len(clean_rows)} rows)",
        )
        print("Squashed Hugging Face repository history.")


if __name__ == "__main__":
    main()
