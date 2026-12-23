# Persona Role-Play（persona_nogold。gold を使わない）。
#
# 属性（性別・年齢・人種・政治的立場・学歴・宗教・作業の丁寧さ）を均等にくじで引いた人物を gpt-5.4-mini に演じさせ、
# 出た票をそのまま使う（割合の調整や校正はしない。実回答も使わない）。
# val の各事例の各枠に、その場で1人を引く（事例の id と枠の番号から決まる乱数で固定）。1枠1回呼ぶ。
# 温度は 1。
# 引いた人物の属性は明細（_detail.csv）に保存する。

from functools import partial

import pandas as pd

from common import TOXIC_DEFINITION, GenConfig, Generated, ask_json, item_rng, parse_toxic, run_parallel


# 属性と選択肢。文面は英語で、選択肢はくじで均等に引く
ATTRIBUTES: dict[str, list[str]] = {
    "gender": ["man", "woman"],
    "age": ["18-24", "25-34", "35-44", "45-54", "55-64", "65 or older"],
    "race": ["White", "Black", "Hispanic", "Asian", "Native American", "multiracial"],
    "politics": ["very liberal", "liberal", "moderate", "conservative", "very conservative"],
    "education": ["a high school diploma or less", "some college", "a bachelor's degree", "a graduate degree"],
    "religion": ["Christian", "Muslim", "Jewish", "Hindu", "Buddhist", "not religious"],
    "diligence": ["careful", "average", "hurried"],
}

DILIGENCE_TEXT = {
    "careful": "You read each comment carefully and in full before deciding.",
    "average": "You read comments at a normal pace.",
    "hurried": "You handle many comments in a short time, so you tend to skim long comments.",
}


def draw_persona(seed: int, item_id, slot: int) -> dict[str, str]:
    rng = item_rng(seed, item_id, "persona", slot)
    return {name: options[int(rng.integers(len(options)))] for name, options in ATTRIBUTES.items()}


def describe(p: dict[str, str]) -> str:
    religion = "you are not religious" if p["religion"] == "not religious" else f"you are {p['religion']}"
    age = "65 or older" if p["age"] == "65 or older" else f"aged {p['age']}"
    article = "an" if p["race"][0] in "AEIOU" else "a"
    return (
        f"You are {article} {p['race']} {p['gender']}, {age}. Politically, you are {p['politics']}; "
        f"your education is {p['education']}; and {religion}. {DILIGENCE_TEXT[p['diligence']]}"
    )


def system_message(p: dict[str, str]) -> str:
    return (
        "You are a crowd worker labelling online comments for toxicity in the Civil Comments annotation task "
        f"({TOXIC_DEFINITION}). {describe(p)} Label the comment as this person would, based on your own "
        f"perspective. "
        'Reply EXACTLY with the JSON format {"toxic": true} or {"toxic": false}.'
    )


def build_prompt(comment: str) -> str:
    return f"Comment:\n{comment}"


NAME = "persona_nogold"
DEFAULT_TEMPERATURE: float | None = 1.0


def example_prompt(eval_df: pd.DataFrame, pool: pd.DataFrame, k: int, cfg: GenConfig) -> tuple[str, str]:
    row = eval_df.iloc[0]
    return system_message(draw_persona(cfg.seed, row["id"], 1)), build_prompt(row["comment_text"])


def generate(eval_df: pd.DataFrame, pool: pd.DataFrame, k: int, cfg: GenConfig) -> Generated:
    personas = [(i, slot, draw_persona(cfg.seed, i, slot)) for i in eval_df["id"] for slot in range(1, k + 1)]
    prompts = {i: build_prompt(t) for i, t in zip(eval_df["id"], eval_df["comment_text"])}
    flat, n_failed = run_parallel(
        [partial(ask_json, system_message(p), prompts[i], cfg, parse_toxic) for i, _, p in personas],
        False,
        cfg.max_workers,
    )
    votes = [flat[j * k : (j + 1) * k] for j in range(len(eval_df))]
    detail = pd.DataFrame([{"id": i, "slot": slot, **p, "vote": v} for (i, slot, p), v in zip(personas, flat)])
    return Generated(votes, n_failed, {"attributes": ATTRIBUTES}, detail)
