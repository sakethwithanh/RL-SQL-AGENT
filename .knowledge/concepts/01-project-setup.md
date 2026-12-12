# 01 · Project Setup: git, uv, src layout, pytest

Learned in Stage 0 (Tasks 0.1–0.4).

## git + `.gitignore`
- **git** records every version of your files, so you can always go back.
- **`.gitignore`** is a bouncer: files on its list never enter git history.
  - We block: `.env` (secrets), `data/raw/` (big downloads), `*.gguf` / `*.safetensors` / `checkpoints/` (model files), `.venv/`.
- ⚠️ Anything committed stays in history *forever* (even if deleted later). A leaked token must be **revoked**, not just deleted. So the bouncer goes in **before** secrets exist.
- Check what's ignored: `git status --ignored` (ignored files show as `!!`).

## `pyproject.toml` + `uv`
- **`pyproject.toml`** is the project's ID card: name, Python version, dependencies, tool settings.
- **`uv`** reads it and builds a private environment in `.venv/` with the right Python (3.11) and libraries. System Python is untouched.
- **`uv.lock`** records exact versions of everything, so it installs identically anywhere. Commit it.
- **`.python-version`** tells uv which Python to use.

| Command | What it does |
|---|---|
| `uv sync` | install / refresh the environment |
| `uv run <cmd>` | run a command inside the environment |
| `uv add <pkg>` | add a dependency |
| `uv add --dev <pkg>` | add a dev-only tool (e.g. pytest) |

**Why Python 3.13?** It matches Kaggle (Kaggle moved from 3.11 to 3.13 by Dec 2026; we found out when the first Kaggle install failed). Code that works locally then works there. Lesson: environments drift, so re-check them.

**Flags can hide detail:** on the T4, `torch.cuda.is_bf16_supported()` says True because bf16 can be *emulated* in software (slow). The hardware has no bf16 support: `is_bf16_supported(including_emulation=False)` is False. So we train in **fp16**.

## `src/` layout
```
src/sqlagent/__init__.py   ← the package
tests/                     ← tests import the *installed* package
```
Code lives in `src/` so tests can't accidentally import loose files from the project root. This catches packaging bugs on your laptop instead of on Kaggle.

## pytest
- Finds `tests/test_*.py`, runs every `test_*` function, reports pass/fail.
- `assert x == y` is the core: if false, the test fails and shows both values.
- **A test you've never seen fail can't be trusted.** We broke the smoke test on purpose (expected `9.9.9`), saw it fail, then fixed it.
- **Test-driven development (TDD):** write the test first → watch it fail → write code until it passes. We use it for `db.py`, `parsing.py`, `rewards.py`, because a reward bug silently trains the model on wrong scores.

| Command | What it does |
|---|---|
| `uv run pytest` | run all tests |
| `uv run pytest -v` | list each test by name |
| `uv run pytest tests/test_x.py::test_name` | run one test |

## Secrets: `.env` vs `.env.example`
- `.env` holds real secrets (`HF_TOKEN=hf_...`). **Git-ignored.**
- `.env.example` shows *which* variables are needed, with fake values. **Committed.**
- On Kaggle, the token comes from **Kaggle Secrets**, never from code.

## Self-test
1. You accidentally committed `.env` and pushed. Is deleting the file enough?
2. Why commit `uv.lock` but not `.venv/`?
3. Why write a reward test *before* the reward function?

<details><summary>Answers</summary>

1. No. It's in history and on GitHub. **Revoke the token** on Hugging Face immediately and make a new one.
2. `uv.lock` is a small recipe to rebuild the environment exactly; `.venv/` is the big built result, and it's machine-specific.
3. Seeing it fail proves the test actually checks something; and it forces you to define "correct" before writing code.
</details>
