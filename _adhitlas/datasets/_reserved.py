# 回答者を予約した Jigsaw データセット (leave-k-out gold) の共通読み込み処理。
#
# dataset/jigsaw-loo/data_select.py が --n_reserved k で生成した CSV を読む。
# jigsaw-l3o と jigsaw-l3o-4k (どちらも k = 3) のアダプタから使う。レジストリには登録しない。
#
# 各例題の "human" は人間ソース名 -> 回答。k = 1 は bool を1つ、k >= 2 は予約順の
# bool のリストを持つ（search.py は bool を1要素のリストとして扱う）。
#   - "oracle": gold そのもの。何人分でも同じ答えなので1つだけ持つ
#   - "real"  : 予約した回答者の実際の票
#   - "sim"   : 模倣器の回答。模倣テーブルが無ければ None。列の順ではなく、事例ごとに固定した順に
#               並べ替える（_shuffled。k = 1 では何も変わらない）

import hashlib

import pandas as pd

from utils import format_task_input


def _tag(n_reserved: int) -> str:
    """予約人数からファイル名の略号を返す (1 -> "loo", 3 -> "l3o")。data_select.py と同じ規則。"""
    return "loo" if n_reserved == 1 else f"l{n_reserved}o"


def _shuffled(item_id: int, values: list[bool]) -> list[bool]:
    """模倣器の回答を事例 id から決まる固定の順に並べ替える。

    模倣器の枠の位置に癖があっても（枠1だけ特定の few-shot から作る、1回の応答で複数人分を出させると
    位置で true / false が偏る、など）、何回目の呼び出しで返るかに持ち込まないため。
    ハッシュで決めるので実行環境やライブラリのバージョンに依らず、評価のたびに変わることもない（S15）。
    """
    order = sorted(
        range(len(values)),
        key=lambda i: hashlib.sha256(f"{item_id}:{i}".encode()).digest(),
    )
    return [values[i] for i in order]


def load_examples(
    data_dir: str, n_reserved: int, split: str, sim_table: str | None = None
) -> list[dict]:
    """サンプリング済みCSVと模倣テーブルから例題リストを構築する。

    Args:
        data_dir (str): データセットのディレクトリ (リポジトリルートからの相対パス)。
        n_reserved (int): 予約した回答者数。
        split (str): "val" / "test"。
        sim_table (str | None): 模倣テーブルの名前 (--sim_table)。None なら sim_{split}_data.csv、
            指定すれば sim_{split}_data_{sim_table}.csv を読む。

    Returns:
        list[dict]: 各要素が "inputs" / "targets" / "human" を持つ辞書のリスト。

    Raises:
        ValueError: split が上記以外の場合。
    """
    if split not in ("val", "test"):
        raise ValueError(f"Unknown split: {split!r}. Use 'val' or 'test'.")
    df = pd.read_csv(f"{data_dir}/sampled_{_tag(n_reserved)}_{split}_data.csv")

    # 予約1人は resp / sim の1列、複数なら予約順に resp_1.. / sim_1.. の列を持つ
    if n_reserved == 1:
        resp_cols, sim_cols = ["resp"], ["sim"]
    else:
        resp_cols = [f"resp_{i + 1}" for i in range(n_reserved)]
        sim_cols = [f"sim_{i + 1}" for i in range(n_reserved)]

    # 模倣テーブルは後から生成する。無ければ sim は None のままにし、
    # --human_source sim が指定されたときに search.py 側で分かりやすく落とす。
    try:
        suffix = "" if sim_table is None else f"_{sim_table}"
        sim = (
            pd.read_csv(f"{data_dir}/sim_{split}_data{suffix}.csv")
            .set_index("id")[sim_cols]
            .astype(bool)
        )
    except FileNotFoundError:
        sim = None

    def pack(values: list) -> bool | list[bool]:
        return values[0] if n_reserved == 1 else values

    def sim_answer(item_id) -> bool | list[bool] | None:
        # 模倣テーブルは val の一部（例: 先頭2000件）だけを作ることがある。表にない事例は sim の回答なし (None) とし、
        # 評価に使う範囲 (--val_size) に欠けがないかは search.py が起動時に検査する
        if sim is None or item_id not in sim.index:
            return None
        return pack(_shuffled(item_id, [bool(v) for v in sim.loc[item_id]]))

    examples = []
    for _, row in df.iterrows():
        gold = bool(row["gold"])
        examples.append(
            {
                "inputs": format_task_input({"Comment": {"Text": row["comment_text"]}}),
                "targets": gold,
                "human": {
                    "oracle": gold if n_reserved == 1 else [gold],
                    "real": pack([bool(row[c]) for c in resp_cols]),
                    "sim": sim_answer(row["id"]),
                },
            }
        )
    return examples
