# Jigsaw Unintended Bias (leave-three-out gold) データセット用アダプタ。
#
# dataset/jigsaw-loo/data_select.py --n_reserved 3 が生成した CSV を読む。
# 事例ごとに回答者を3人予約し、gold は残り（3人以上）の多数決。人間に最大3回聞ける設定
# (--max_asks) のためのデータ。
#
# "human" の値は予約順の bool のリスト (search.py は n 回目の呼び出しに n 番目の答えを返す)。
#   - "oracle": [gold]。何回聞いても同じなので1つだけ持つ。search.py が --max_asks 回分に複製し、
#               予約した回答者数 (3) まで聞ける
#   - "real"  : 予約した3人の実際の票
#   - "sim"   : 模倣器の回答 (sim_{split}_data.csv の sim_1..sim_3 を事例ごとに固定した順へ並べ替えたもの。
#               無ければ None。_reserved._shuffled)
#
# リポジトリルートから実行されることを前提にパスを解決する。

from functools import lru_cache

from datasets._reserved import load_examples

DATA_DIR = "dataset/jigsaw-l3o"

# このアダプタが属するドメイン（domains/ のキー）。プロンプトの文言と snippets を決める。
DOMAIN = "toxic"

# 採点時に重み付けで換算する正例率 π（プールの実測値。--prevalence_weighting）。
# l3o_pool（data_select.py --n_reserved 3 が作るプール）の gold の toxic 率 124,681 / 542,288。
POSITIVE_RATE = 0.229917

# メタプロンプトに注入する代表的なコメントの例 (val / test / few-shot のいずれにも含まれない)。
# 太字見出し **Comment**: が format_task_input の "Comment:" 行に対応する。
EXAMPLE_QUESTION = """**Comment**:
  Text: Stupid people and their expensive toys.  As am Apple stockholder I say, "thank you, suckers!!!\""""

EXAMPLE_ANSWER = "true (demeaning, insulting language directed at people)"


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
