# 模倣テーブルの忠実度を、実人間（予約した回答者の実票）と並べて測る。API は呼ばない。
#
# 既存の表を何本でも並べて比べられる（生成方式の比較用）。
# 表は生成時の枠の順で保存されているが、search.py は sim の枠を事例ごとに並べ替えて返すので、
# 枠どうしの突き合わせはせず、順番によらない指標（1票の平均、多数決、全員一致率、票数の分布、
# 割れた事例の重なり）で比べる。F1π は正例率 π で換算した F1。
#
# 使い方（リポジトリルートから）:
#   python simulators/fidelity.py --dataset jigsaw-l3o-4k --tables g1 g2 g3p persona_nogold --size 2000

import argparse
import json
import sys

import numpy as np
import pandas as pd

from common import DATASETS, load_split, load_table, resp_cols

sys.path.insert(0, "_adhitlas")
from datasets import get_adapter  # noqa: E402
from utils import _weighted_f1  # noqa: E402

# 評価LLM（Never-Ask）の事例ごとの予測を取る結果ファイル（補完性の指標に使う）。val の CSV の先頭からの並び
DEFAULT_LLM_RESULTS = {
    "jigsaw-l3o": "_adhitlas/results/toxic/07-1_l3o_real_k3_gpt5.5_gpt5.4nano_req54.json",
    "jigsaw-l3o-4k": "_adhitlas/results/toxic/08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54.json",
}


def positive_rate(name: str) -> float:
    """採点時に換算する正例率 π（アダプタの POSITIVE_RATE）。"""
    return get_adapter(name).POSITIVE_RATE


def load_llm_predictions(name: str, split: str, path: str | None) -> pd.Series | None:
    """評価LLM（Never-Ask）の val の予測を、評価セットの id に対応づけて返す。

    path を省くとデータセットごとの既定の結果ファイルを使う。"none"、既定が無いデータセット、val 以外では None。
    結果ファイルの予測は val の CSV の先頭からの並び（search.py は先頭 N 件を使う）。
    """
    path = path or DEFAULT_LLM_RESULTS.get(name)
    if path is None or path == "none" or split != "val":
        return None
    entry = next(e for e in json.load(open(path)) if e.get("name", "").startswith("Never-Ask"))
    y_pred = entry["metrics"]["raw"]["y_pred"]
    ids = load_split(name, split)[0]["id"]
    return pd.Series([c == "1" for c in y_pred], index=ids.iloc[: len(y_pred)].to_numpy())


def votes_metrics(votes: pd.DataFrame, gold: pd.Series, pi: float, llm: pd.Series | None, real: pd.DataFrame | None) -> dict:
    """1事例 K 票の表（列が K 本、行が事例）の指標。real を渡すと割れ方の重なりも出す。"""
    k = votes.shape[1]
    m: dict[str, float | str] = {}
    tpr = float(np.mean([votes[c][gold].mean() for c in votes]))
    tnr = float(np.mean([(~votes[c][~gold]).mean() for c in votes]))
    m["1票の正解率"] = float(np.mean([(votes[c] == gold).mean() for c in votes]))
    m["1票の TPR / TNR"] = f"{tpr:.3f} / {tnr:.3f}"
    m["1票の toxic 率"] = float(votes.to_numpy().mean())
    m["1票の F1π"] = float(np.mean([_weighted_f1(votes[c][gold].mean(), votes[c][~gold].mean(), pi) for c in votes]))
    n_tox = votes.sum(axis=1)
    if k > 1:
        maj = n_tox * 2 > k
        m["多数決の F1π"] = _weighted_f1(maj[gold].mean(), maj[~gold].mean(), pi)
        m["全員一致率"] = float(((n_tox == 0) | (n_tox == k)).mean())
        m["toxic 票数 " + " / ".join(map(str, range(k + 1)))] = " / ".join(
            f"{(n_tox == j).mean():.2f}" for j in range(k + 1)
        )
        if real is not None:
            r_tox = real.sum(axis=1)
            r_split, s_split = (r_tox > 0) & (r_tox < k), (n_tox > 0) & (n_tox < k)
            m["実人間で割れた事例のうち割れた割合"] = float(s_split[r_split].mean())
            m["toxic 票数の相関（実人間と）"] = float(n_tox.corr(r_tox))
    else:
        maj = votes.iloc[:, 0]
    if llm is not None:
        lw = llm != gold
        m["評価LLM と1票が一致する割合"] = float(np.mean([(votes[c] == llm).mean() for c in votes]))
        m["評価LLM が外した事例を多数決が正す割合" if k > 1 else "評価LLM が外した事例を1票が正す割合"] = float(
            (maj[lw] == gold[lw]).mean()
        )
    return m


def compare(eval_df: pd.DataFrame, tables: dict[str, pd.DataFrame], k: int, pi: float, llm: pd.Series | None) -> pd.DataFrame:
    """実人間と各表の指標を並べた表を返す。全部の表がそろっている事例だけを使う。"""
    df = eval_df.set_index("id")
    ids = df.index
    for t in tables.values():
        ids = ids.intersection(t.index)
    if llm is not None:
        ids = ids.intersection(llm.index)
    gold = df.loc[ids, "gold"]
    real = df.loc[ids, resp_cols(k)]
    llm = None if llm is None else llm.loc[ids]
    cols = {"実人間": votes_metrics(real, gold, pi, llm, None)}
    for label, t in tables.items():
        cols[label] = votes_metrics(t.loc[ids], gold, pi, llm, real)
    out = pd.DataFrame(cols)
    print(f"事例数 {len(ids)}（toxic {int(gold.sum())}）、π = {pi}")
    return out


def format_table(df: pd.DataFrame) -> str:
    # 実人間の列には「実人間との比較」の行がないので空欄にする
    return df.map(lambda v: "" if v is None or v != v else (f"{v:.3f}" if isinstance(v, float) else v)).to_string()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--tables", nargs="+", default=["default"],
                        help="比べる表の名前（sim_<split>_data_<名前>.csv）。default は既定の表 sim_<split>_data.csv")
    parser.add_argument("--size", type=int, default=None,
                        help="評価セットの先頭この件数だけを使う（search.py の --val_size と同じ）")
    parser.add_argument("--llm_results", default=None,
                        help="評価LLM（Never-Ask）の予測を取る結果ファイル。none で補完性の指標を出さない"
                             "（既定: データセットごとの代表的な実験）")
    args = parser.parse_args()

    k = DATASETS[args.dataset].n_reserved
    eval_df, _ = load_split(args.dataset, args.split)
    if args.size is not None:
        eval_df = eval_df.head(args.size)
    tables = {t: load_table(args.dataset, args.split, None if t == "default" else t) for t in args.tables}
    llm = load_llm_predictions(args.dataset, args.split, args.llm_results)
    print(format_table(compare(eval_df, tables, k, positive_rate(args.dataset), llm)))


if __name__ == "__main__":
    main()
