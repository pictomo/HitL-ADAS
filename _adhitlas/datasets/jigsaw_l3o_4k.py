# Jigsaw Unintended Bias (leave-three-out gold) の val / test を各4000件にしたデータセット用アダプタ。
#
# jigsaw-l3o と同じプール・同じ規則で、件数だけを 1000 -> 4000 (正例・負例 2000 件ずつ) にしたもの。
# val / test は jigsaw-l3o とは別に引き直した標本なので、jigsaw-l3o の val / test を含まない。
# 人間ソースの扱いは jigsaw-l3o と同じ。
#
# リポジトリルートから実行されることを前提にパスを解決する。

from functools import lru_cache

from datasets._reserved import load_examples

# プールが同じなので、例題・ドメイン・正例率 π は jigsaw-l3o と同じ
# (例題の id は jigsaw-l3o-4k の val / test / few-shot のいずれにも含まれない)
from datasets.jigsaw_l3o import DOMAIN, EXAMPLE_ANSWER, EXAMPLE_QUESTION, POSITIVE_RATE  # noqa: F401

DATA_DIR = "dataset/jigsaw-l3o-4k"


@lru_cache(maxsize=2)
def get_all_examples(split: str = "val", sim_table: str | None = None) -> list[dict]:
    """サンプリング済みCSVから有害コンテンツ判定の例題リストを構築する。

    Args:
        split (str): "val"（検証セット）/ "test"（テストセット）。
        sim_table (str | None): 模倣テーブルの名前（--sim_table）。None なら既定の sim_{split}_data.csv。

    Returns:
        list[dict]: 各要素が "inputs" / "targets" / "human" (人間ソース名 -> 回答のリスト) を持つ辞書のリスト。
    """
    return load_examples(DATA_DIR, 3, split, sim_table)
