# データセットアダプタのレジストリと取得ヘルパ。
#
# 各データセットは _adhitlas/datasets/<module>.py に実装し、以下の公開インターフェースを満たす:
#   - get_all_examples(split: str) -> list[dict]
#         各要素 {"inputs": str, "targets": bool, "human": dict[str, bool | list[bool] | None]}
#         "human" は人間ソース名 (--human_source) -> その回答。利用できないソースは None。
#         複数人に聞けるデータセットは bool のリスト (n 回目の呼び出しに n 番目を返す。real は予約順、sim は事例ごとに固定した順)
#         多クラスのドメイン (domains/<domain>.py の LABELS が None でない) では、targets と人間の回答は bool の
#         代わりにクラス名 (str)。画像つきの事例は "images" (目印 -> 画像ファイルのパス。images.py) も持つ。
#   - EXAMPLE_QUESTION: str                          # メタプロンプトに注入する代表的な事例
#   - EXAMPLE_ANSWER: str                            # その例の正解（説明つき文字列）
#   - DOMAIN: str                                    # 属するドメイン名（domains/ のキー）
#   - POSITIVE_RATE: float | None                    # 採点時に換算する正例率 π（プールの実測値）。多クラスは None
#   模倣テーブルを持つデータセット (jigsaw-l3o / jigsaw-l3o-4k) は、どの模倣テーブルを読むかを
#   get_all_examples(split, sim_table=...) で選べる (--sim_table)。
#   split は "val" / "test"
#
# _adhitlas/ はこのインターフェース越しにのみデータへアクセスし、データセット固有の
# 読み込み・整形ロジックを一切持たない（タスク汎用に保つ）。
# ドメインも --dataset から一意に決まる（DOMAIN 属性）。

import importlib
from types import ModuleType

# --dataset で指定する名前 -> 実装モジュール名のマッピング
_REGISTRY = {
    # gold = 予約した回答者3人を除いた残りの多数決 (leave-three-out)。人間に最大3回聞ける。
    # real は3回まで、sim は模倣テーブルを生成すれば3回まで、oracle も3回まで (何回聞いても同じ正解)
    "jigsaw-l3o": "jigsaw_l3o",
    # jigsaw-l3o と同じプール・規則で、val / test を各4000件にしたもの
    "jigsaw-l3o-4k": "jigsaw_l3o_4k",
    # ノイズ画像の 16 クラス分類 (ImageNet-16H のノイズ110・125)。oracle / real (1事例1回) が使える
    "imagenet16h": "imagenet16h",
}


def get_adapter(name: str) -> ModuleType:
    """データセット名からアダプタモジュールを取得する。

    Args:
        name (str): データセット名 (例: "jigsaw-l3o")。--dataset の値。

    Returns:
        ModuleType: 公開インターフェースを満たすアダプタモジュール。

    Raises:
        ValueError: 未登録のデータセット名が渡された場合。
    """
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown dataset: {name!r}. Known datasets: {known}")
    return importlib.import_module(f"datasets.{_REGISTRY[name]}")


def available_datasets() -> list[str]:
    """登録済みデータセット名の一覧を返す（--dataset の choices 用）。"""
    return sorted(_REGISTRY)
