# 模倣器（人間の回答を模倣するシミュレータ）の共通部品。
#
# 模倣器は探索の外でオフラインに回答テーブルを作り、探索中は表を引くだけにする。
# 表は dataset/<データセット>/sim_<split>_data[_<名前>].csv に置き、search.py の --sim_table <名前> で選ぶ
# （名前なしは既定の表）。作り方は同じ名前の .json に残す（どのモデル・温度・seed で作ったかを表から辿れるように）。
#
# リポジトリルートから実行すること。

import hashlib
import json
import os
import shlex
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Callable, Literal, TypeVar

import backoff
import numpy as np
import openai
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# OpenAI API が受け付ける推論量。--reasoning_effort の choices と型注釈の両方に使う。
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

client = openai.OpenAI(timeout=60.0)


@dataclass(frozen=True)
class DatasetInfo:
    """模倣器を作れるデータセット（予約した回答者の実票を持つもの）。"""

    data_dir: str
    n_reserved: int  # 予約した回答者数 = 1事例あたりの票数 K
    tag: str  # sampled_<tag>_<split>_data.csv の <tag>


DATASETS = {
    "jigsaw-l3o": DatasetInfo("dataset/jigsaw-l3o", 3, "l3o"),
    "jigsaw-l3o-4k": DatasetInfo("dataset/jigsaw-l3o-4k", 3, "l3o"),
}


@dataclass(frozen=True)
class GenConfig:
    """模倣LLM の呼び出し設定。表の作り方の記録 (.json) にもそのまま残す。"""

    model: str
    reasoning_effort: ReasoningEffort
    temperature: float | None  # None なら API に渡さない (API の既定 1.0)
    seed: int
    max_workers: int


# 実回答の予算: few-shot プールのうち、模倣器を作るのに使ってよい事例数。
# どの方式もこの固定の事例（各 K 票）だけを使う（persona_nogold は実回答を使わない）
BUDGET = 300

# toxic の定義（Jigsaw / Perspective API の定義）。各方式のプロンプトで共通に使う
TOXIC_DEFINITION = (
    "toxic = rude, disrespectful, or unreasonable in a way that is likely to make someone leave a discussion"
)


@dataclass
class Generated:
    """生成方式の出力。votes は事例ごとの K 票（枠の順）。info は作り方の記録 (.json) に、
    detail は表の横の明細 CSV（例: ペルソナの属性）に保存する。"""

    votes: list[list[bool]]
    n_failed: int
    info: dict = field(default_factory=dict)
    detail: pd.DataFrame | None = None


def budget_pool(pool: pd.DataFrame, seed: int) -> pd.DataFrame:
    """few-shot プールから、実回答の予算の分（固定の BUDGET 件）を選ぶ。"""
    return pool.sample(n=BUDGET, random_state=seed)


def item_rng(seed: int, item_id, *keys) -> np.random.Generator:
    """事例（と枠などの追加のキー）ごとに固定した乱数。実行環境やライブラリのバージョンに依らない。"""
    digest = hashlib.sha256(":".join(map(str, (seed, item_id, *keys))).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def parse_toxic(obj: dict, content: str) -> bool:
    """{"toxic": bool} を読む。形が崩れていればリトライさせる。"""
    value = obj.get("toxic")
    if not isinstance(value, bool):
        raise MalformedResponse(content)
    return value


def resp_cols(k: int) -> list[str]:
    return [f"resp_{n}" for n in range(1, k + 1)]


def load_split(name: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """評価セットと few-shot プールを読み、列を resp_1..resp_K（bool）、gold（bool）にそろえて返す。

    予約1人のデータセットは票の列が resp なので resp_1 に改名する（以降の処理を K によらず同じにするため）。
    """
    info = DATASETS[name]
    eval_df = pd.read_csv(f"{info.data_dir}/sampled_{info.tag}_{split}_data.csv")
    pool = pd.read_csv(f"{info.data_dir}/fewshot_pool.csv")
    # few-shot プールは val/test と id が素になるよう data_select.py が分けている（リーク防止）
    assert not set(pool["id"]) & set(eval_df["id"]), "fewshot_pool が評価セットと重複しています"
    out = []
    for df in (eval_df, pool):
        df = df.rename(columns={"resp": "resp_1"})
        cols = ["gold", *resp_cols(info.n_reserved)]
        df[cols] = df[cols].astype(bool)
        out.append(df)
    return out[0], out[1]


def table_path(name: str, split: str, table: str | None) -> str:
    """模倣テーブルの置き場所（search.py の --sim_table と同じ規則）。"""
    suffix = "" if table is None else f"_{table}"
    return f"{DATASETS[name].data_dir}/sim_{split}_data{suffix}.csv"


def load_table(name: str, split: str, table: str | None) -> pd.DataFrame:
    """模倣テーブルを読み、列を sim_1..sim_K（bool、生成時の枠の順）にそろえて id をインデックスにする。"""
    df = pd.read_csv(table_path(name, split, table)).rename(columns={"sim": "sim_1"}).set_index("id")
    return df.astype(bool)


def save_table(
    name: str, split: str, table: str | None, ids, votes: list[list[bool]], meta: dict,
    detail: pd.DataFrame | None = None,
) -> str:
    """模倣テーブルと作り方の記録（と明細）を保存する。予約1人のデータセットは列名を sim にする。"""
    k = DATASETS[name].n_reserved
    path = table_path(name, split, table)
    cols = ["sim"] if k == 1 else [f"sim_{n}" for n in range(1, k + 1)]
    pd.DataFrame({"id": list(ids), **{c: [v[i] for v in votes] for i, c in enumerate(cols)}}).to_csv(
        path, index=False
    )
    with open(path[: -len(".csv")] + ".json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    if detail is not None:
        detail.to_csv(path[: -len(".csv")] + "_detail.csv", index=False)
    return path


def build_meta(
    name: str, split: str, table: str | None, method: str, cfg: GenConfig, n_items: int, gen: Generated
) -> dict:
    """表の作り方の記録。実行したコマンドもそのまま残す。"""
    return {
        "dataset": name,
        "split": split,
        "table": table,
        "method": method,
        **asdict(cfg),
        "n_items": n_items,
        "n_failed": gen.n_failed,
        **gen.info,
        "created": date.today().isoformat(),
        "command": "python " + shlex.join(sys.argv),
    }


class MalformedResponse(ValueError):
    """模倣器の出力が期待した形になっていない（リトライの対象にする）。"""


T = TypeVar("T")


@backoff.on_exception(
    backoff.expo,
    (
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.APIConnectionError,
        openai.InternalServerError,
        json.JSONDecodeError,
        MalformedResponse,
    ),
    max_tries=10,
)
def ask_json(system: str, user: str, cfg: GenConfig, parse: Callable[[dict, str], T]) -> T:
    """模倣LLM を1回呼び、JSON の応答を parse で解釈して返す。レートリミットや形の崩れは指数バックオフで再試行する。"""
    response = client.chat.completions.create(
        model=cfg.model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        reasoning_effort=cfg.reasoning_effort,
        max_completion_tokens=2048,
        response_format={"type": "json_object"},
        temperature=openai.omit if cfg.temperature is None else cfg.temperature,
    )
    content = response.choices[0].message.content
    assert content is not None
    return parse(json.loads(content), content)


def run_parallel(tasks: list[Callable[[], T]], fallback: T, max_workers: int) -> tuple[list[T], int]:
    """呼び出しを並列に実行する。リトライしきったものは fallback（non-toxic）で埋めて件数を返す。"""
    lock = threading.Lock()
    n_failed = 0

    def run(task: Callable[[], T]) -> T:
        nonlocal n_failed
        try:
            return task()
        except Exception as exc:
            with lock:
                n_failed += 1
                if n_failed <= 3:
                    print(f"[warn] 模倣器の呼び出しに失敗: {exc}")
            return fallback

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(executor.map(run, tasks), total=len(tasks)))
    if n_failed:
        print(f"[warn] {n_failed} 件が失敗し non-toxic として記録されました")
    return results, n_failed


def check_overwrite(path: str, overwrite: bool) -> None:
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"{path} が既にあります。作り直すなら --overwrite を付けてください。")
