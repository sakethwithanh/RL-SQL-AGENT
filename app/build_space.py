"""Assemble the Hugging Face Space folder (and optionally upload it).

    uv run python app/build_space.py            # build into app/dist/ only
    uv run python app/build_space.py --push     # build + upload to the Space (PUBLIC)

The demo databases are copied from the local Spider download into the Space only;
they are never committed to GitHub (raw data stays out of the repo).
Spider is CC BY-SA 4.0: the Space README credits the authors.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from sqlagent.data_prep import read_jsonl

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "app" / "dist"
SPIDER_DB = ROOT / "data" / "raw" / "spider_data" / "database"
DEMO_DBS = ["concert_singer", "pets_1", "car_1", "world_1", "employee_hire_evaluation", "orchestra"]
N_EXAMPLES = 6
SPACE_ID = "sakethwithanH/rl-sql-agent"
GRADIO_VERSION = "6.33.0"
LLAMA_CPP_VERSION = "0.3.38"
LANGGRAPH_VERSION = "1.3.3"

README = """---
title: RL-SQL Agent
emoji: 🗄️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: {gradio}
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
---

# RL-SQL · text-to-SQL agent trained with execution rewards

Ask a question about one of the demo databases. A Qwen3-1.7B model, fine-tuned with SFT (Supervised
Fine-Tuning) and GRPO (Group Relative Policy Optimization) on Spider, writes one SQLite query; the app
runs it read-only and, on an error, shows the model the message so it can retry.

- Code, training recipe and results: https://github.com/sakethwithanh/RL-SQL-AGENT
- Model (GGUF): https://huggingface.co/{gguf_repo}
- Code commit: `{commit}`

**Data credit:** the demo databases and example questions come from the Spider dataset
(Yu et al., 2018, "Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic
Parsing and Text-to-SQL Task"), licensed CC BY-SA 4.0. The databases here are unmodified copies.
"""


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()


def build(commit: str, gguf_repo: str) -> Path:
    if DIST.exists():
        shutil.rmtree(DIST)
    (DIST / "databases").mkdir(parents=True)
    shutil.copy(ROOT / "app" / "app.py", DIST / "app.py")
    for db_id in DEMO_DBS:
        shutil.copy(SPIDER_DB / db_id / f"{db_id}.sqlite", DIST / "databases" / f"{db_id}.sqlite")

    dev = read_jsonl(ROOT / "data" / "dev.jsonl")
    examples = {}
    for db_id in DEMO_DBS:
        seen, qs = set(), []
        for r in dev:
            q = r["question"].strip()
            if r["db_id"] == db_id and q.lower() not in seen:
                seen.add(q.lower()); qs.append(q)
        examples[db_id] = qs[::max(1, len(qs) // N_EXAMPLES)][:N_EXAMPLES]     # spread across the list
    (DIST / "examples.json").write_text(json.dumps(examples, indent=1))

    (DIST / "requirements.txt").write_text(
        "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu\n"
        f"llama-cpp-python=={LLAMA_CPP_VERSION}\n"
        f"langgraph=={LANGGRAPH_VERSION}\n"
        "transformers\n"
        "huggingface_hub\n"
        f"sqlagent @ git+https://github.com/sakethwithanh/RL-SQL-AGENT.git@{commit}\n"
    )
    (DIST / "README.md").write_text(README.format(gradio=GRADIO_VERSION, gguf_repo=gguf_repo, commit=commit[:7]))
    return DIST


def push(dist: Path) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(SPACE_ID, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=str(dist), repo_id=SPACE_ID, repo_type="space", commit_message="deploy demo")
    return f"https://huggingface.co/spaces/{SPACE_ID}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true", help="upload to the (public) Space")
    ap.add_argument("--gguf-repo", default="sakethwithanH/rl-sql-qwen3-1.7b-GGUF")
    a = ap.parse_args()
    dist = build(git_commit(), a.gguf_repo)
    print("built", dist, "|", sorted(p.name for p in dist.iterdir()))
    if a.push:
        print("pushed →", push(dist))


if __name__ == "__main__":
    main()
