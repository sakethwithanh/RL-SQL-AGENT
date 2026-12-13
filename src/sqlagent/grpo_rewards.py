"""Our reward, wrapped for TRL's GRPOTrainer (Task 6.2).

TRL 1.19.0 calls every reward function as
    f(prompts, completions, completion_ids, <each extra dataset column as a list>,
      trainer_state, log_extra, log_metric) -> list[float | None]   (one value per completion)
It SUMS the functions into the reward and LOGS each one separately. So we expose the three parts
of rewards.score() as three functions (format / executes / match): one total for learning, three
curves for us to watch. The anti-hacking rules stay intact because the parts come from score()
(timeout or malformed JSON → every part is 0).

Each completion is executed once per step and shared by the three functions (cache).
Every `log_every` steps, `n_log` random rollouts are appended to a JSONL file: reward hacking is
spotted by reading samples, not by staring at the reward curve (PLAN §7).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from sqlagent.data_prep import db_path
from sqlagent.prompts import build_messages
from sqlagent.rewards import RewardBreakdown, score


def completion_text(completion: object) -> str:
    """TRL passes plain strings for text prompts, or [{"role": "assistant", "content": ...}] for chat prompts."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    return ""


def to_grpo_row(example: dict, tokenizer, template_kwargs: dict | None = None) -> dict:
    """One GRPO training row: the prompt rendered EXACTLY as at eval time + the columns scoring needs."""
    prompt = tokenizer.apply_chat_template(
        build_messages(example, mode="single"), tokenize=False, add_generation_prompt=True,
        **(template_kwargs or {}),
    )
    return {
        "prompt": prompt,
        "id": example["id"],
        "db_id": example["db_id"],
        "question": example["question"],
        "gold_sql": example["gold_sql"],
    }


class SQLRewards:
    """Holds the scoring context; `funcs` is what you pass to GRPOTrainer(reward_funcs=...)."""

    def __init__(
        self,
        spider_dir: str | Path,
        log_path: str | Path | None = None,
        log_every: int = 10,
        n_log: int = 10,
        seed: int = 0,
    ):
        self.spider_dir = Path(spider_dir)
        self.log_path = Path(log_path) if log_path else None
        self.log_every = log_every
        self.n_log = n_log
        self.seed = seed
        self._cache: dict[tuple[str, str, str], RewardBreakdown] = {}
        self._cache_step: int | None = None
        self._logged_steps: set[int] = set()
        self._n_batches = 0  # stands in for the step if the trainer doesn't pass trainer_state

        def format_reward(completions, db_id, gold_sql, trainer_state=None, **kw):
            return [b.format for b in self._score_all(completions, db_id, gold_sql, trainer_state)]

        def executes_reward(completions, db_id, gold_sql, trainer_state=None, **kw):
            return [b.executes for b in self._score_all(completions, db_id, gold_sql, trainer_state)]

        def match_reward(completions, db_id, gold_sql, trainer_state=None, **kw):
            parts = self._score_all(completions, db_id, gold_sql, trainer_state)
            step = getattr(trainer_state, "global_step", None)
            self._maybe_log(completions, db_id, gold_sql, parts, self._n_batches if step is None else step,
                            kw.get("question"))
            self._n_batches += 1
            if step is None:  # no step to key the cache on: match_reward runs last, so clear here
                self._cache.clear()
            return [b.match for b in parts]

        self.funcs = [format_reward, executes_reward, match_reward]

    # ---- scoring (shared by the three functions) ----

    def _score_all(self, completions, db_ids, gold_sqls, trainer_state) -> list[RewardBreakdown]:
        step = getattr(trainer_state, "global_step", None)
        if step != self._cache_step:  # new step: old completions will never come back
            self._cache.clear()
            self._cache_step = step
        out = []
        for c, db, gold in zip(completions, db_ids, gold_sqls, strict=True):
            text = completion_text(c)
            key = (text, db, gold)
            if key not in self._cache:
                self._cache[key] = score(text, db_path(self.spider_dir, db), gold)
            out.append(self._cache[key])
        return out

    # ---- rollout logger ----

    def _maybe_log(self, completions, db_ids, gold_sqls, parts, step, questions) -> None:
        if self.log_path is None or step % self.log_every or step in self._logged_steps:
            return
        self._logged_steps.add(step)
        rng = random.Random(self.seed * 1_000_003 + step)
        idx = sorted(rng.sample(range(len(completions)), min(self.n_log, len(completions))))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            for i in idx:
                b = parts[i]
                row = {
                    "step": step,
                    "db_id": db_ids[i],
                    "question": questions[i] if questions else None,
                    "gold_sql": gold_sqls[i],
                    "completion": completion_text(completions[i]),
                    "reason": b.reason,
                    "format": b.format,
                    "executes": b.executes,
                    "match": b.match,
                    "total": b.total,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
