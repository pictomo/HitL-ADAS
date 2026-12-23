# ドメインモジュールのレジストリと取得ヘルパ。
#
# ドメイン = 解くタスクの種類 (有害コンテンツ判定 / ノイズ画像の分類)。
# 探索ループ・score 計算・カンニング対策はドメインに依存せず、変わるのは
# 「メタLLM と評価LLM に見せる文字列」だけなので、その文字列をここに隔離する。
#
# 各ドメインは _adhitlas/domains/<module>.py に実装し、以下の公開インターフェースを満たす:
#   - TASK_NAME: str          # メタプロンプトに出すタスク名 (例: "Toxicity Classification")
#   - TASK_DESCRIPTION: str   # その一行説明
#   - VOCAB: dict[str, str]   # [ITEM] / [ITEMS] / [TOPIC] / [POS_LABEL] / [NEG_LABEL]、人間の答えの型
#                             # ([ANSWER_TYPE] / [ANSWER_TYPE_DOC] / [ANSWER_PLAIN] / [ANSWER_NAME] / [ANSWER_VALUES])、
#                             # 人間なしの指標の呼び名 [METRIC]。前から順に置き換えるので、値の中で別の語を使うなら
#                             # その語より前に置く。多クラスのドメインは [POS_LABEL] / [NEG_LABEL] を持たない
#   - ANSWER_FORMAT: str      # 評価LLM への回答形式の指示 (実行時とメタプロンプトで共用)
#   - LABELS: tuple[str, ...] | None  # 多クラスのドメインのクラス名 (答えはこのどれか)。None なら二値 (true / false)
#   - SNIPPETS: str           # snippets/ 配下のサブディレクトリ名
#   - THOUGHTS: dict[str, str]  # baseline キー -> thought 文字列
#   - THOUGHTS_MULTI: dict[str, str]  # 人間に複数回聞けるとき (--max_asks >= 2) に THOUGHTS を上書き・追加する分
#   - THOUGHTS_MULTI_ORACLE: dict[str, str]  # 同上、oracle のとき (何回聞いても同じ正解)
#   - THOUGHTS_LINEAR: dict[str, str]  # score_type linear のとき THOUGHTS を上書きする分。空なら linear 未対応
#   - THOUGHTS_LINEAR_FALLIBLE: dict[str, str]  # 同上、間違えうる人間に1回だけ聞けるとき
#
# ドメインは --dataset から一意に決まる (アダプタの DOMAIN 属性)。

import importlib
from types import ModuleType

# ドメイン名 -> 実装モジュール名のマッピング
_REGISTRY = {
    "toxic": "toxic",
    "imagenet": "imagenet",
}


def get_domain(name: str) -> ModuleType:
    """ドメイン名からドメインモジュールを取得する。

    Args:
        name (str): ドメイン名 (例: "toxic")。アダプタの DOMAIN 属性の値。

    Returns:
        ModuleType: 公開インターフェースを満たすドメインモジュール。

    Raises:
        ValueError: 未登録のドメイン名が渡された場合。
    """
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown domain: {name!r}. Known domains: {known}")
    return importlib.import_module(f"domains.{_REGISTRY[name]}")
