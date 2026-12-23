# ImageNet-16H (Steyvers ら, PNAS 2022) のノイズ110・125 の画像を 16 クラスに分けるデータセット用アダプタ。
#
# データは dataset/imagenet16h/data_select.py が作る (val / test 各1000件 = 500枚 × ノイズ2段階)。
# gold は画像の元のクラス。人間ソースは oracle (gold) と real (事例ごとに選んだ実人間1人の答え) で、
# 模倣器 (sim) は無い。人間には1事例1回しか聞けない (K = 1)。
#
# **ラベルの漏れに注意。** CSV の id・image_name・image_path は WordNet の ID (クラスがわかる) を、
# id・noise_level はノイズの段階を含む。LLM に渡る文字列 (inputs・例題) にはこれらを一切入れず、
# 事例には並びを乱数で混ぜた意味のない番号を振って、画像の目印 (images.image_marker) にだけ使う。
# 画像のパスは事例の "images" (目印 -> パス) に入れ、search.py がクロージャの中にだけ持つ。
# リポジトリルートから実行されることを前提にパスを解決する。

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from domains.imagenet import LABELS
from images import image_marker
from utils import format_task_input

DATA_DIR = "dataset/imagenet16h"
# CSV の image_path の起点
_IMAGE_ROOT = "dataset"
# 事例の並びを混ぜる乱数のシード (分割ごと)。CSV はクラス順に並んでいるので混ぜる。
# val と test の CSV はクラスの並びがほぼ同じで、同じシードだと同じ番号の事例のクラスが揃うので、分割ごとに変える
_ORDER_SEEDS = {"val": 0, "test": 1}

# このアダプタが属するドメイン（domains/ のキー）
DOMAIN = "imagenet"

# 正例率 π での換算は二値のドメイン用。多クラスのこのデータセットでは使わない
# (search.py が --prevalence_weighting を無効にする)
POSITIVE_RATE = None

_CLASS_LIST = ", ".join(LABELS)


def _task_text(marker: str) -> str:
    """1事例の入力テキスト。画像の目印と候補のクラスだけを書く (ノイズの段階は書かない)。"""
    return format_task_input(
        {
            "Image": {
                "Picture": f"{marker} (the image is attached; it may be degraded by visual noise)",
                "Candidate classes": _CLASS_LIST,
            }
        }
    )


# メタプロンプトに注入する事例の例。画像はメタLLM には見せないので、目印は実在しない番号 0 にする。
# 太字見出し **Image**: が format_task_input の "Image:" 行に対応する。
EXAMPLE_QUESTION = "**Image**:" + _task_text(image_marker(0))[len("Image:") :]

EXAMPLE_ANSWER = "one of the 16 class names, e.g. elephant (the image itself is attached only for the agents)"


@lru_cache(maxsize=2)
def _ordered(split: str) -> pd.DataFrame:
    """split の CSV を、評価に使う並び (乱数で混ぜた順) で返す。"""
    if split not in ("val", "test"):
        raise ValueError(f"Unknown split: {split!r}. Use 'val' or 'test'.")
    df = pd.read_csv(f"{DATA_DIR}/sampled_{split}_data.csv")
    order = np.random.default_rng(_ORDER_SEEDS[split]).permutation(len(df))
    return df.iloc[order].reset_index(drop=True)


@lru_cache(maxsize=2)
def get_all_examples(split: str = "val") -> list[dict]:
    """サンプリング済みCSVから、ノイズ画像の分類の例題リストを構築する。

    Args:
        split (str): "val" / "test"。

    Returns:
        list[dict]: 評価の並びの辞書のリスト。各要素は
            "inputs" (str): LLM への入力テキスト (画像の目印つき),
            "targets" (str): 採点用の gold (クラス名),
            "human" (dict): 人間ソース名 -> その回答 (oracle は gold、real は実人間1人の答え、sim は None),
            "images" (dict): 目印 -> 画像ファイルの絶対パス (評価LLM を呼ぶときに画像を差し込むのに使う)。

    Raises:
        ValueError: split が上記以外の場合。
        FileNotFoundError: 画像ファイルが無い場合。
    """
    df = _ordered(split)
    examples = []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        marker = image_marker(i)
        path = os.path.abspath(os.path.join(_IMAGE_ROOT, str(row.image_path)))
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"画像がありません: {path}。dataset/ImageNet-16H/ に OSF (https://osf.io/2ntrf/) の "
                "ノイズ画像を置いてください (DATA.md)。"
            )
        examples.append(
            {
                "inputs": _task_text(marker),
                "targets": str(row.gold),
                "human": {"oracle": str(row.gold), "real": str(row.resp_1), "sim": None},
                "images": {marker: path},
            }
        )
    return examples
