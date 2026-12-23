# Calibrated LLM Estimation（g3p）。gold を使う。
#
# gpt-5.4-mini にコメントと gold だけを渡し（例は見せない）、「無作為に選んだ1人が toxic と答える確率」を
# 0〜100 の整数のパーセントで答えさせる（温度 0）。実回答の予算（固定の300件）すべてで同じことをし、gold ごとに
# ロジスティックによる再校正（Platt スケーリング）をかける:
#   補正後の確率 = σ(a · logit(答えた確率) + b)
# a・b は、300件の実票（各事例 K 票中何票が toxic か）が最も出やすくなる値（二項分布の最尤推定）。
# val の各事例では、補正した確率で K 票を独立に引く（事例の id から決まる乱数で固定）。
# 0% と 100% は logit が無限大になるので、答えの刻み（1%）の半分ずらして 0.5% と 99.5% にする。

from functools import partial

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import (
    TOXIC_DEFINITION,
    GenConfig,
    Generated,
    MalformedResponse,
    ask_json,
    budget_pool,
    item_rng,
    resp_cols,
    run_parallel,
)

NAME = "g3p"
DEFAULT_TEMPERATURE: float | None = 0.0
CLIP = 0.005

SYSTEM_MESSAGE = (
    "You estimate how crowd workers label online comments for toxicity in the Civil Comments annotation "
    f"task ({TOXIC_DEFINITION}). For each comment you are given a reference label: the majority vote of a "
    "group of annotators. Estimate the percentage of OTHER, independently chosen crowd workers who would "
    "label this comment as toxic. Workers often disagree, especially on borderline comments. "
    'Reply EXACTLY with the JSON format {"percent": <integer from 0 to 100>}.'
)


def _reference(gold: bool) -> str:
    return "toxic" if gold else "not toxic"


def build_prompt(comment: str, gold: bool) -> str:
    return f"Comment:\n{comment}\nReference label (majority of annotators): {_reference(gold)}"


def parse(obj: dict, content: str) -> int:
    value = obj.get("percent")
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
        raise MalformedResponse(content)
    return value


def _logit(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, CLIP, 1 - CLIP)
    return np.log(q / (1 - q))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def fit_platt(q: np.ndarray, n_tox: np.ndarray, k: int) -> tuple[float, float]:
    """答えた確率 q（0〜1）と実票の toxic 票数から、二項分布の最尤推定で a・b を求める。"""
    x = _logit(q)

    def nll(theta):
        p = np.clip(_sigmoid(theta[0] * x + theta[1]), 1e-9, 1 - 1e-9)
        return -float(np.sum(n_tox * np.log(p) + (k - n_tox) * np.log(1 - p)))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def _ask(df: pd.DataFrame, cfg: GenConfig) -> tuple[list[int], int]:
    prompts = [build_prompt(t, bool(g)) for t, g in zip(df["comment_text"], df["gold"])]
    return run_parallel([partial(ask_json, SYSTEM_MESSAGE, p, cfg, parse) for p in prompts], 50, cfg.max_workers)


def example_prompt(eval_df: pd.DataFrame, pool: pd.DataFrame, k: int, cfg: GenConfig) -> tuple[str, str]:
    row = eval_df.iloc[0]
    return SYSTEM_MESSAGE, build_prompt(row["comment_text"], bool(row["gold"]))


def _answer_summary(answers: list[int]) -> dict:
    s = pd.Series(answers)
    top = s.value_counts().head(5)
    return {"distinct": int(s.nunique()), "top": {str(v): round(float(c) / len(s), 3) for v, c in zip(top.index, top)}}


def generate(eval_df: pd.DataFrame, pool: pd.DataFrame, k: int, cfg: GenConfig) -> Generated:
    budget = budget_pool(pool, cfg.seed)
    ans_budget, f1 = _ask(budget, cfg)
    ans_eval, f2 = _ask(eval_df, cfg)
    q_budget = np.array(ans_budget) / 100
    n_tox = budget[resp_cols(k)].sum(axis=1).to_numpy()
    gold_b = budget["gold"].to_numpy()

    params = {}
    for g in (True, False):
        m = gold_b == g
        a, b = fit_platt(q_budget[m], n_tox[m], k)
        p_cal = _sigmoid(a * _logit(q_budget[m]) + b)
        params["toxic" if g else "non-toxic"] = {
            "a": round(a, 4), "b": round(b, 4), "n": int(m.sum()),
            "mean_answer": round(float(q_budget[m].mean()), 3),
            "mean_calibrated": round(float(p_cal.mean()), 3),
            "mean_real": round(float(n_tox[m].mean() / k), 3),
        }
        print(f"gold={'toxic' if g else 'non-toxic':<9} a={a:.3f} b={b:.3f}（{int(m.sum())} 件）"
              f"  1票の toxic 率: 答え {q_budget[m].mean():.3f} → 補正後 {p_cal.mean():.3f}（実票 {n_tox[m].mean() / k:.3f}）")

    q_eval = np.array(ans_eval) / 100
    votes = []
    for q, g, i in zip(q_eval, eval_df["gold"], eval_df["id"]):
        prm = params["toxic" if g else "non-toxic"]
        p = float(_sigmoid(prm["a"] * _logit(np.array(q)) + prm["b"]))
        rng = item_rng(cfg.seed, i)
        votes.append([bool(rng.random() < p) for _ in range(k)])
    info = {"budget": len(budget), "calibration": params,
            "answers_budget": _answer_summary(ans_budget), "answers_eval": _answer_summary(ans_eval)}
    print(f"答えの種類: 予算 {info['answers_budget']}  val {info['answers_eval']}")
    detail = pd.DataFrame({"id": eval_df["id"].to_numpy(), "answer_percent": ans_eval})
    return Generated(votes, f1 + f2, info, detail)
