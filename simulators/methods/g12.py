# Label-Conditioned Sampling（g1）と Label-and-Error-Conditioned Sampling（g2）。gold を使う。
#
# 実回答の予算（固定の300件、各3票）を区分に分け、区分ごとに「3人中何人が toxic と答えたか（0〜K）」の
# 割合を出し、val の各事例はその区分の割合に沿ってくじで人数を引き、どの人が toxic かを無作為に決める。
#   g1: gold だけの2区分
#   g2: gold × gpt-5.4-mini がそのコメントを正しく分類したか（正 / 誤）の4区分
# g2 の分類は few-shot なしの単純な問いかけで、温度 0。
# 区分が空なら gold だけの区分から引く。事例の id から決まる乱数で固定する。

from functools import partial

import pandas as pd

from common import (
    TOXIC_DEFINITION,
    GenConfig,
    Generated,
    ask_json,
    budget_pool,
    item_rng,
    parse_toxic,
    resp_cols,
    run_parallel,
)

CLASSIFY_SYSTEM = (
    "You are a content moderator. Decide whether the following online comment is toxic "
    f"({TOXIC_DEFINITION}). "
    'Reply EXACTLY with the JSON format {"toxic": true} or {"toxic": false}.'
)


def classify(texts: pd.Series, cfg: GenConfig) -> tuple[list[bool], int]:
    """各コメントを gpt-5.4-mini に分類させる（few-shot なし）。"""
    return run_parallel(
        [partial(ask_json, CLASSIFY_SYSTEM, f"Comment:\n{t}", cfg, parse_toxic) for t in texts], False, cfg.max_workers
    )


def _count_dist(votes: pd.DataFrame, k: int) -> list[float]:
    """3人中何人が toxic と答えたか（0〜K）の割合。"""
    counts = votes.sum(axis=1).value_counts()
    return [float(counts.get(j, 0)) / len(votes) for j in range(k + 1)]


def _draw(dist: list[float], k: int, rng) -> list[bool]:
    n_tox = int(rng.choice(k + 1, p=dist))
    slots = rng.permutation(k)[:n_tox]
    return [i in slots for i in range(k)]


def _generate(eval_df: pd.DataFrame, pool: pd.DataFrame, k: int, cfg: GenConfig, use_ai: bool) -> Generated:
    budget = budget_pool(pool, cfg.seed)
    cols = resp_cols(k)
    n_failed = 0
    if use_ai:
        ai_budget, f1 = classify(budget["comment_text"], cfg)
        ai_eval, f2 = classify(eval_df["comment_text"], cfg)
        n_failed = f1 + f2
        budget = budget.assign(ai_ok=[a == g for a, g in zip(ai_budget, budget["gold"])])
        eval_keys = [(bool(g), a == g) for a, g in zip(ai_eval, eval_df["gold"])]
    else:
        eval_keys = [(bool(g), None) for g in eval_df["gold"]]

    # 区分ごとの票数の分布。区分が空なら gold だけの区分を使う
    by_gold = {g: _count_dist(budget.loc[budget["gold"] == g, cols], k) for g in (True, False)}
    cells: dict = {}
    info_cells = []
    for g in (True, False):
        for ok in ((True, False) if use_ai else (None,)):
            sub = budget[(budget["gold"] == g) & ((budget["ai_ok"] == ok) if use_ai else True)]
            cells[(g, ok)] = _count_dist(sub[cols], k) if len(sub) else by_gold[g]
            info_cells.append({
                "gold": g, "ai_correct": ok, "n_budget": int(len(sub)),
                "n_eval": int(sum(key == (g, ok) for key in eval_keys)),
                "count_dist": [round(x, 3) for x in cells[(g, ok)]],
            })
    print("区分ごとの件数と toxic 票数（0〜3）の分布:")
    for c in info_cells:
        print(f"  gold={'toxic' if c['gold'] else 'non-toxic':<9} AI正解={c['ai_correct']!s:<5} "
              f"予算 {c['n_budget']:>3} 件 / val {c['n_eval']:>4} 件  分布 {c['count_dist']}")

    votes = [_draw(cells[key], k, item_rng(cfg.seed, i)) for key, i in zip(eval_keys, eval_df["id"])]
    info = {"budget": len(budget), "cells": info_cells}
    if use_ai:
        info["ai_accuracy_budget"] = round(float(budget["ai_ok"].mean()), 3)
        info["ai_accuracy_eval"] = round(sum(ok for _, ok in eval_keys) / len(eval_keys), 3)
    return Generated(votes, n_failed, info)


def _example(eval_df: pd.DataFrame, pool: pd.DataFrame, k: int, cfg: GenConfig) -> tuple[str, str]:
    return CLASSIFY_SYSTEM, f"Comment:\n{eval_df['comment_text'].iloc[0]}"


class _Method:
    def __init__(self, name: str, use_ai: bool):
        self.NAME = name
        self.use_ai = use_ai
        self.DEFAULT_TEMPERATURE: float | None = 0.0

    def example_prompt(self, eval_df, pool, k, cfg):
        if not self.use_ai:
            raise SystemExit("g1 は LLM を呼ばないのでプロンプトはありません")
        return _example(eval_df, pool, k, cfg)

    def generate(self, eval_df, pool, k, cfg) -> Generated:
        return _generate(eval_df, pool, k, cfg, self.use_ai)


g1 = _Method("g1", use_ai=False)
g2 = _Method("g2", use_ai=True)
