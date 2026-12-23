# タスクの評価・データ取得に関するユーティリティモジュール (ドメイン非依存)
#
# ADAS (https://github.com/ShengranHu/ADAS) のコードをもとに変更したもの

import random
import string
from functools import lru_cache

import numpy as np
import pandas as pd

from datasets import get_adapter


def random_id(length=4):
    """ランダムな英数字IDを生成する。

    大文字・小文字のアルファベットと数字を組み合わせて、指定された長さのランダムIDを返す。
    エージェントインスタンスの一意識別子として使用される。

    Args:
        length (int): 生成するIDの文字数。デフォルトは4。

    Returns:
        str: ランダムに生成された英数字の文字列。
    """
    characters = string.ascii_letters + string.digits
    return "".join(random.choices(characters, k=length))


def _format_value(v) -> str:
    """値を文字列に変換する。NaN/Noneは空文字として扱う。"""
    if pd.isna(v):
        return ""
    return str(v).strip()


def format_task_input(sections: dict[str, dict]) -> str:
    """1事例をLLMへの入力テキストに整形する（データセット・ドメイン非依存）。

    事例は {セクションラベル: {フィールドラベル: 値}} の順序付き辞書として渡される。
    セクションが複数ある場合は空行で区切って連結する。
    辞書に含まれる全フィールドを順に描画する（値が空/NaNでもラベル行は残す）。
    描画するフィールドの選択・順序は呼び出し側のデータセットアダプタが決める。

    Args:
        sections (dict[str, dict]): セクションラベル -> {フィールドラベル: 値}。
            有害コンテンツ判定は {"Comment": {...}}、画像の分類は {"Image": {...}}。

    Returns:
        str: "<セクションラベル>:" とインデントしたフィールド行からなる整形済みテキスト。
    """

    def _render(label: str, fields: dict) -> str:
        lines = [f"{label}:"]
        for key, value in fields.items():
            lines.append(f"  {key}: {_format_value(value)}")
        return "\n".join(lines)

    return "\n\n".join(_render(label, fields) for label, fields in sections.items())


@lru_cache(maxsize=8)
def get_all_examples(
    split: str = "val", dataset: str = "jigsaw-l3o", sim_table: str | None = None
) -> list[dict]:
    """指定データセットのアダプタから例題リストを取得する（ディスパッチャ）。

    データセット固有の読み込み・整形は _adhitlas/datasets/<name>.py のアダプタに委譲する。
    lru_cache により (split, dataset) ごとに初回のみアダプタを呼び、以降はキャッシュを返す。

    Args:
        split (str): "val"（検証セット）または "test"（テストセット）。
        dataset (str): データセット名（--dataset の値、例: "jigsaw-l3o"）。
        sim_table (str | None): 模倣テーブルの名前（--sim_table）。None なら既定のテーブル。
            指定は模倣テーブルを持つデータセットでのみ可（search.py が起動時に検査する）。

    Returns:
        list[dict]: 各要素が {"inputs": str, "targets": bool, "human": dict} の辞書リスト
            ("human" は人間ソース名 -> 回答。datasets/__init__.py 参照)。
    """
    adapter = get_adapter(dataset)
    if sim_table is None:
        return adapter.get_all_examples(split)
    return adapter.get_all_examples(split, sim_table=sim_table)


def parse_bool_prediction(prediction) -> bool:
    """LLMの出力をbool（正例/負例）に変換する。

    JSON boolean（Python bool型）や文字列 "true"/"false" を解釈する。
    判定不能な場合は False（負例）をデフォルトとする。
    どのドメインでも負例が多数派クラスなのでフォールバックとして妥当。

    Args:
        prediction: Info.content から取り出した値（bool, str, int, None など）。

    Returns:
        bool: True=正例、False=負例。
    """
    # JSON boolean として返ってきた場合はそのまま返す
    if isinstance(prediction, bool):
        return prediction
    if isinstance(prediction, int):
        return bool(prediction)
    if isinstance(prediction, str):
        s = prediction.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
        # 文字列内に "true"/"false" が混在する場合のファジーマッチ
        has_true = "true" in s
        has_false = "false" in s
        if has_true and not has_false:
            return True
        if has_false and not has_true:
            return False
    # 判定不能な場合はデフォルトの負例として扱う
    return False


def parse_label_prediction(prediction, labels: tuple[str, ...]) -> str | None:
    """多クラスのドメインで、LLM の出力をクラス名に変換する。

    大文字・小文字と前後の空白だけをそろえ、labels のどれかに一致すればそのクラス名を返す。
    それ以外 (文字列でない・余計な語を含む・どのクラスでもない) は None (読み取れない = 不正解として採点する)。

    Args:
        prediction: Info.content から取り出した値。
        labels (tuple[str, ...]): クラス名 (小文字。domains/<domain>.py の LABELS)。

    Returns:
        str | None: クラス名。読み取れなければ None。
    """
    if isinstance(prediction, str):
        s = prediction.strip().lower()
        if s in labels:
            return s
    return None


# ===== 評価指標 =====

# ブートストラップの再標本化回数と信頼水準 (結果ファイル先頭の options にも記録する)
NUM_BOOTSTRAP_SAMPLES = 100000
CONFIDENCE_LEVEL = 0.95
# score_type が expected_joint / linear のときのブートストラップの乱数シード (他の型は固定しない)
BOOTSTRAP_SEED = 0
# score の定義 (--score_type)。要求水準つきの3つは、分析用の metrics にすべての定義での score を記録する。
# linear は要求水準を持たないので、それ単独で記録する
SCORE_TYPES = ("expected_joint", "expected", "step", "linear")


def _confusion(label_pairs: list[tuple]) -> tuple[int, int, int, int]:
    """(y_true, y_pred) ペアのリストから (TP, FP, FN, TN) を数える。True を正例とする。"""
    tp = sum(1 for y_true, y_pred in label_pairs if y_true and y_pred)
    fp = sum(1 for y_true, y_pred in label_pairs if not y_true and y_pred)
    fn = sum(1 for y_true, y_pred in label_pairs if y_true and not y_pred)
    return tp, fp, fn, len(label_pairs) - tp - fp - fn


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """TP/FP/FN からF1を求める。正例予測も正例ラベルも0件のときは 0.0。"""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_f1(label_pairs: list[tuple]) -> float:
    """(y_true, y_pred) ペアのリストからF1スコアを計算する。

    True を正例とする（有害コンテンツ判定なら toxic）。
    precision と recall の調和平均として F1 を算出する。

    Args:
        label_pairs (list[tuple]): [(y_true: bool, y_pred: bool), ...] のリスト。

    Returns:
        float: F1スコア [0.0, 1.0]。正例予測も正例ラベルも0件のときは 0.0 を返す。
    """
    tp, fp, fn, _ = _confusion(label_pairs)
    return _f1_from_counts(tp, fp, fn)


def _weighted_f1(tpr, fpr, positive_rate: float):
    """正例の再現率 (TPR) と負例の誤検出率 (FPR) から、正例率 positive_rate の分布での F1 を求める。

    balanced に取った事例を、正例 π・負例 1-π の比率に換算して採点するのに使う。
    配列を渡すとブートストラップ標本ごとにまとめて計算する。正例を1件も当てないときは 0.0。
    """
    tp = positive_rate * np.asarray(tpr, dtype=float)
    fp = (1.0 - positive_rate) * np.asarray(fpr, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(tp > 0, 2 * tp / (tp + positive_rate + fp), 0.0)
    return f1 if f1.ndim else float(f1)


def _bootstrap_samples(
    label_pairs: list[tuple],
    n_repeat: int = 1,
    ask_counts: list[int] | None = None,
    num_bootstrap_samples: int = NUM_BOOTSTRAP_SAMPLES,
    seed: int | None = None,
    positive_rate: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """ブートストラップ標本ごとのF1と、同じ標本での1事例あたりの人間呼び出し回数を返す。

    各リサンプルでF1を再計算することで、線形でないF1の特性を正しく扱う。
    label_pairs は事例列を n_repeat 回並べたもの (search.py の examples * n_repeat) なので、
    事例ごとに TP/FP/FN の個数 (と呼び出し回数) を n_repeat 回分まとめてから事例単位で再標本化する。
    複製を独立な事例として引くと分散を過小評価するため (n_repeat=1 なら通常の再標本化と同じ)。
    chunk_size件ずつ numpy のベクトル演算でまとめて計算することで、
    Pythonループを最小限にしつつメモリ使用量も抑えている。

    positive_rate (π) を与えると、正例と負例を別々に (件数を固定して) 再標本化し、標本ごとの
    TPR / FPR と呼び出し回数を正例 π・負例 1-π の比率で組み合わせ直す (層別ブートストラップ)。

    Args:
        label_pairs (list[tuple]): [(y_true: bool, y_pred: bool), ...] のリスト。
        n_repeat (int): 各事例を繰り返し評価した回数。len(label_pairs) はその倍数であること。
        ask_counts (list[int] | None): label_pairs と同じ並びの、事例ごとの ask_human 呼び出し回数。
            None なら呼び出し回数は再標本化しない (人間なし)。
        num_bootstrap_samples (int): ブートストラップサンプル数。
        seed (int | None): 乱数シード。None なら固定しない。
        positive_rate (float | None): 換算先の正例率 π。None なら換算しない (通常の再標本化)。

    Returns:
        tuple[np.ndarray, np.ndarray | None]: (長さ num_bootstrap_samples の F1 配列 [0,1],
            同じ標本での1事例あたりの呼び出し回数の配列 (π を与えたら π で換算した値)。
            ask_counts が None なら None)。label_pairs が空なら空配列。

    Raises:
        ValueError: π を与えたのに正例か負例が1件も無い場合。
    """
    if not label_pairs:
        return np.array([]), (None if ask_counts is None else np.array([]))
    if len(label_pairs) % n_repeat:
        raise ValueError(f"len(label_pairs)={len(label_pairs)} is not a multiple of n_repeat={n_repeat}")

    # (n_repeat, 事例数) に並べ、事例ごとの TP/FP/FN 個数 (0..n_repeat) を集計する
    y_true_arr = np.array([bool(y_true) for y_true, _ in label_pairs]).reshape(n_repeat, -1)
    y_pred_arr = np.array([bool(y_pred) for _, y_pred in label_pairs]).reshape(n_repeat, -1)
    tp_per = np.sum(y_true_arr & y_pred_arr, axis=0)
    fp_per = np.sum(~y_true_arr & y_pred_arr, axis=0)
    fn_per = np.sum(y_true_arr & ~y_pred_arr, axis=0)
    asks_per = None if ask_counts is None else np.array(ask_counts).reshape(n_repeat, -1).sum(axis=0)
    n = tp_per.shape[0]
    rng = np.random.default_rng(seed)
    if positive_rate is not None:
        # 正解は複製間で同じなので、1複製目で事例を正例・負例に分ける
        pos = np.flatnonzero(y_true_arr[0])
        neg = np.flatnonzero(~y_true_arr[0])
        if pos.size == 0 or neg.size == 0:
            raise ValueError(
                "positive_rate で換算するには正例と負例の両方が必要です "
                f"(正例 {pos.size} 件、負例 {neg.size} 件)"
            )

    # chunk_size件ずつインデックス生成とF1計算をベクトル化して行う
    chunk_size = 10000
    f1_chunks = []
    ask_chunks = []
    remaining = num_bootstrap_samples
    while remaining > 0:
        cur = min(chunk_size, remaining)
        if positive_rate is None:
            indices = rng.integers(0, n, size=(cur, n))
            tp = np.sum(tp_per[indices], axis=1)
            fp = np.sum(fp_per[indices], axis=1)
            fn = np.sum(fn_per[indices], axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
                recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
                denom = precision + recall
                f1_chunks.append(np.where(denom > 0, 2 * precision * recall / denom, 0.0))
            if asks_per is not None:
                ask_chunks.append(np.sum(asks_per[indices], axis=1) / (n * n_repeat))
        else:
            # 正例・負例をそれぞれの件数のまま引き直す
            pos_idx = pos[rng.integers(0, pos.size, size=(cur, pos.size))]
            neg_idx = neg[rng.integers(0, neg.size, size=(cur, neg.size))]
            tpr = np.sum(tp_per[pos_idx], axis=1) / (pos.size * n_repeat)
            fpr = np.sum(fp_per[neg_idx], axis=1) / (neg.size * n_repeat)
            f1_chunks.append(_weighted_f1(tpr, fpr, positive_rate))
            if asks_per is not None:
                ask_pos = np.sum(asks_per[pos_idx], axis=1) / (pos.size * n_repeat)
                ask_neg = np.sum(asks_per[neg_idx], axis=1) / (neg.size * n_repeat)
                ask_chunks.append(positive_rate * ask_pos + (1.0 - positive_rate) * ask_neg)

        remaining -= cur

    asks = np.concatenate(ask_chunks) if asks_per is not None else None
    return np.concatenate(f1_chunks), asks


def _percentile_stats(samples: np.ndarray) -> tuple[float, float, float]:
    """ブートストラップ標本の配列から (信頼区間下限, 上限, 中央値) を求める (空配列なら全て 0.0)。"""
    if samples.size == 0:
        return 0.0, 0.0, 0.0
    # 信頼区間の下限・上限に対応するパーセンタイルを計算
    lower_percentile = (1.0 - CONFIDENCE_LEVEL) / 2.0
    upper_percentile = 1.0 - lower_percentile
    ci_lower = float(np.percentile(samples, lower_percentile * 100))
    ci_upper = float(np.percentile(samples, upper_percentile * 100))
    median = float(np.median(samples))
    return ci_lower, ci_upper, median


def _ci_text(ci_lower: float, ci_upper: float, median: float) -> str:
    """F1 の信頼区間と中央値を表示用文字列にする。"""
    return (
        f"95% Bootstrap Confidence Interval: "
        f"({ci_lower * 100:.1f}%, {ci_upper * 100:.1f}%), Median: {median * 100:.1f}%"
    )


def _stats_dict(point: float, samples: np.ndarray) -> dict:
    """点推定とブートストラップの中央値・信頼区間をまとめた辞書を返す。"""
    ci_lower, ci_upper, median = _percentile_stats(samples)
    return {"point": point, "median": median, "ci_lower": ci_lower, "ci_upper": ci_upper}


def _class_rates(label_pairs: list[tuple]) -> tuple[float, float]:
    """(TPR, FPR) = (正例のうち正例と予測した割合, 負例のうち正例と予測した割合) を返す。"""
    tp, fp, fn, tn = _confusion(label_pairs)
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return tpr, fpr


def _asks_per_instance(
    label_pairs: list[tuple], ask_counts: list[int], positive_rate: float | None
) -> float:
    """1事例あたりの人間呼び出し回数。positive_rate を与えたら正例・負例ごとの平均を π で組み合わせる。"""
    if not label_pairs:
        return 0.0
    if positive_rate is None:
        return sum(ask_counts) / len(label_pairs)
    pos = [c for (y_true, _), c in zip(label_pairs, ask_counts) if y_true]
    neg = [c for (y_true, _), c in zip(label_pairs, ask_counts) if not y_true]
    return positive_rate * sum(pos) / len(pos) + (1.0 - positive_rate) * sum(neg) / len(neg)


def _base_metrics(
    label_pairs: list[tuple],
    bootstrap_f1s: np.ndarray,
    n_repeat: int,
    seed: int | None,
    positive_rate: float | None,
) -> dict:
    """人間の有無によらない分析用の指標 (F1・混同行列・生データ) を返す。

    positive_rate (π) を与えたら、F1・precision・accuracy は正例 π・負例 1-π の比率に換算した値にする
    (recall は比率によらない)。混同行列と生データは換算しない実際の件数のまま残す。
    """
    tp, fp, fn, tn = _confusion(label_pairs)
    total = len(label_pairs)
    if positive_rate is None:
        f1 = _f1_from_counts(tp, fp, fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        accuracy = (tp + tn) / total if total else 0.0
    else:
        tpr, fpr = _class_rates(label_pairs)
        f1 = _weighted_f1(tpr, fpr, positive_rate)
        w_tp, w_fp = positive_rate * tpr, (1.0 - positive_rate) * fpr
        precision = w_tp / (w_tp + w_fp) if (w_tp + w_fp) > 0 else 0.0
        accuracy = w_tp + (1.0 - positive_rate) * (1.0 - fpr)
    return {
        "n_instances": total // n_repeat,
        "seed": seed,
        # 採点時に換算した正例率 π (換算しないなら None)
        "positive_rate": positive_rate,
        "f1": _stats_dict(f1, bootstrap_f1s),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "accuracy": accuracy,
        # 事例ごとの生データ (label_pairs と同じ並び。n_repeat > 1 なら複製ごとに続く)
        "raw": {
            "y_true": "".join("1" if y_true else "0" for y_true, _ in label_pairs),
            "y_pred": "".join("1" if y_pred else "0" for _, y_pred in label_pairs),
        },
    }


def _multiclass_base_metrics(label_pairs: list[tuple], n_repeat: int, seed: int | None) -> dict:
    """多クラスのドメインの、人間の有無によらない分析用の指標を返す。

    F1・混同行列・正例率は二値用なので持たない。生データはクラス名のリスト (読み取れなかった答えは None)。
    """
    total = len(label_pairs)
    return {
        "n_instances": total // n_repeat,
        "seed": seed,
        "accuracy": sum(t == p for t, p in label_pairs) / total if total else 0.0,
        # 事例ごとの生データ (label_pairs と同じ並び。n_repeat > 1 なら複製ごとに続く)
        "raw": {"y_true": [t for t, _ in label_pairs], "y_pred": [p for _, p in label_pairs]},
    }


def nohitl_metrics(
    label_pairs: list[tuple],
    n_repeat: int = 1,
    positive_rate: float | None = None,
    multiclass: bool = False,
) -> tuple[str, dict]:
    """人間なしの評価結果から、fitness 文字列と分析用の指標を返す。

    fitness 文字列は "95% Bootstrap Confidence Interval: (X.X%, Y.Y%), Median: Z.Z%"。
    ブートストラップは1回だけ行い、両方をその標本から求める。
    多クラスのドメインでは、同じ形の文字列で accuracy の CI と中央値を出す。

    Args:
        label_pairs (list[tuple]): [(y_true, y_pred), ...] のリスト (二値は bool、多クラスはクラス名)。
        n_repeat (int): 各事例を繰り返し評価した回数 (事例単位で再標本化する)。
        positive_rate (float | None): 換算先の正例率 π。None なら換算しない。多クラスでは使わない。
        multiclass (bool): 多クラスのドメインか。True なら F1 ではなく accuracy で採点する。

    Returns:
        tuple[str, dict]: (fitness 文字列, 分析用の指標)。
    """
    if multiclass:
        if positive_rate is not None:
            raise ValueError("多クラスのドメインは正例率で換算しない")
        acc_s, _, _ = _linear_bootstrap(label_pairs, [0] * len(label_pairs), n_repeat, 1, 0.0, BOOTSTRAP_SEED)
        metrics = _multiclass_base_metrics(label_pairs, n_repeat, BOOTSTRAP_SEED)
        metrics["accuracy_stats"] = _stats_dict(metrics["accuracy"], acc_s)
        return _ci_text(*_percentile_stats(acc_s)), metrics
    bootstrap_f1s, _ = _bootstrap_samples(label_pairs, n_repeat, positive_rate=positive_rate)
    return (
        _ci_text(*_percentile_stats(bootstrap_f1s)),
        _base_metrics(label_pairs, bootstrap_f1s, n_repeat, None, positive_rate),
    )


# ===== Human-in-the-Loop 用の指標 =====


def human_rate(human_count: int, num_instances: int, max_asks: int = 1) -> float:
    """人間呼び出し率 = 呼び出し総数 / (1事例あたりの問い合わせ上限 × 評価インスタンス数)。

    1事例あたり上限回数という予算の消費率として測る。上限1なら 呼び出し総数 / インスタンス数。

    Args:
        human_count (int): 1回の評価で ask_human が呼ばれた総回数 (上限2以上では上限超過の呼び出しを含まない)。
        num_instances (int): 評価したタスクインスタンス数 (n_repeat 適用後)。
        max_asks (int): 1事例あたりの問い合わせ上限 (--max_asks)。

    Returns:
        float: 人間依存度 [0,1] (上限1では理論上 1 を超え得るが、同一事例への重複問い合わせは罰則扱い)。
    """
    return human_count / (max_asks * num_instances) if num_instances else 0.0


def constrained_score(f1_median: float, h_rate: float, requirement: float) -> float:
    """制約付きスカラースコアを算出する。

    要求水準を満たすエージェントは常に未達エージェントより高いスコアになる。

    Args:
        f1_median (float): ブートストラップF1の中央値 [0,1]。
        h_rate (float): 人間呼び出し率 [0,1]。
        requirement (float): 要求水準 (F1中央値の下限) [0,1]。

    Returns:
        float: F1中央値が要求水準以上なら 1 - h_rate (人間依存が低いほど高い、[0,1])。
            未達なら f1_median - requirement (負値)。
    """
    if f1_median >= requirement:
        return 1.0 - h_rate
    return f1_median - requirement


def expected_score(
    bootstrap_f1s: np.ndarray, h_rate: float | np.ndarray, requirement: float
) -> float:
    """ブートストラップ標本ごとの制約付きスコア (constrained_score) の平均を算出する。

    F1 のばらつきを無視して中央値で段差を付ける代わりに、各標本で「要求水準以上なら 1 - h_rate、
    未達なら F1 - requirement」を求めて平均する。大幅未達では ≈ F1 - requirement、
    要求水準付近では ≈ P(F1 >= requirement) * (1 - h_rate) となり、連続的に変化する。

    Args:
        bootstrap_f1s (np.ndarray): ブートストラップ標本ごとのF1 [0,1]。空なら F1=0 とみなす。
        h_rate (float | np.ndarray): 人間呼び出し率 [0,1]。float なら全標本で共通の値 (expected)、
            配列なら bootstrap_f1s と同じ標本ごとの値 (expected_joint)。
        requirement (float): 要求水準 [0,1]。

    Returns:
        float: スコアの期待値 [-requirement, 1]。
    """
    if bootstrap_f1s.size == 0:
        return -requirement
    return float(
        np.mean(np.where(bootstrap_f1s >= requirement, 1.0 - h_rate, bootstrap_f1s - requirement))
    )


def _linear_bootstrap(
    label_pairs: list[tuple],
    ask_counts: list[int],
    n_repeat: int,
    max_asks: int,
    ask_cost: float,
    seed: int,
    num_bootstrap_samples: int = NUM_BOOTSTRAP_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """linear の accuracy・human_rate・score のブートストラップ標本を、同じ再標本から求める。

    _bootstrap_samples と同じく、n_repeat の複製は事例ごとにまとめてから事例単位で再標本化する。
    score は標本ごとに accuracy - ask_cost * human_rate を当てはめる (両者の相関を保つため)。
    """
    if not label_pairs:
        return np.array([]), np.array([]), np.array([])
    # 二値は bool 同士、多クラスはクラス名同士 (読み取れなかった答えは None で、どの gold とも一致しない) を比べる
    correct = np.array([t == p for t, p in label_pairs], dtype=bool).reshape(n_repeat, -1)
    correct_per = np.sum(correct, axis=0)
    asks_per = np.array(ask_counts).reshape(n_repeat, -1).sum(axis=0)
    n = correct_per.shape[0]
    rng = np.random.default_rng(seed)
    accs, hs = [], []
    remaining = num_bootstrap_samples
    while remaining > 0:
        cur = min(10000, remaining)
        indices = rng.integers(0, n, size=(cur, n))
        accs.append(np.sum(correct_per[indices], axis=1) / (n * n_repeat))
        hs.append(np.sum(asks_per[indices], axis=1) / (n * n_repeat * max_asks))
        remaining -= cur
    acc_s, h_s = np.concatenate(accs), np.concatenate(hs)
    return acc_s, h_s, acc_s - ask_cost * h_s


def _linear_fitness(
    label_pairs: list[tuple],
    ask_counts: list[int],
    n_repeat: int,
    max_asks: int,
    positive_rate: float | None,
    ask_cost: float | None,
    multiclass: bool = False,
) -> tuple[str, float, float, dict]:
    """score = accuracy - ask_cost * human_rate の fitness を返す。fitness_string の linear 版。

    要求水準を持たないので P(F1>=R) も段差もない。ブートストラップは分析用の指標のためだけに行う
    (F1 の CI と、accuracy・human_rate・score の CI。score の値そのものは全事例での点推定)。
    多クラスのドメインでは F1 と混同行列を持たない。
    """
    if ask_cost is None:
        raise ValueError("score_type 'linear' には ask_cost が必要です")
    if positive_rate is not None:
        raise ValueError("score_type 'linear' は正例率で換算しない (accuracy をそのまま使う)")
    h_rate = _asks_per_instance(label_pairs, ask_counts, None) / max_asks
    if multiclass:
        metrics = _multiclass_base_metrics(label_pairs, n_repeat, BOOTSTRAP_SEED)
    else:
        bootstrap_f1s, _ = _bootstrap_samples(label_pairs, n_repeat, ask_counts, seed=BOOTSTRAP_SEED)
        metrics = _base_metrics(label_pairs, bootstrap_f1s, n_repeat, BOOTSTRAP_SEED, None)
    accuracy = metrics["accuracy"]
    score = accuracy - ask_cost * h_rate
    # accuracy・human_rate・score の信頼区間は、F1 とは別に同じ再標本から求める (score は両者の相関込み)
    acc_s, h_s, score_s = _linear_bootstrap(label_pairs, ask_counts, n_repeat, max_asks, ask_cost, BOOTSTRAP_SEED)
    metrics["accuracy_stats"] = _stats_dict(accuracy, acc_s)
    metrics["human_rate"] = _stats_dict(h_rate, h_s)
    metrics["score"] = {"linear": score}
    metrics["score_stats"] = _stats_dict(score, score_s)
    metrics["raw"]["asks"] = "".join(np.base_repr(min(c, max_asks), 36) for c in ask_counts)
    text = f"accuracy: {accuracy * 100:.1f}% | human_rate: {h_rate:.3f} | score: {score:.4f}"
    return text, score, h_rate, metrics


def fitness_string(
    label_pairs: list[tuple],
    ask_counts: list[int],
    requirement: float | None,
    score_type: str,
    n_repeat: int = 1,
    max_asks: int = 1,
    positive_rate: float | None = None,
    ask_cost: float | None = None,
    multiclass: bool = False,
) -> tuple[str, float, float, dict]:
    """fitness表示文字列・ランキング用スコア・人間呼び出し率・分析用の指標をまとめて返す。

    ブートストラップは1回だけ行い、信頼区間・全 score_type の score・指標をすべてその標本から求める。
    F1 と呼び出し回数は同じ標本で再標本化する (expected_joint はその標本ごとの human_rate を使う)。

    Args:
        label_pairs (list[tuple]): [(y_true, y_pred), ...] のリスト。
        ask_counts (list[int]): label_pairs と同じ並びの、事例ごとの ask_human 呼び出し回数。
        requirement (float | None): 要求水準。linear では使わない (None)。
        score_type (str): ランキングに使う score の定義 (SCORE_TYPES のいずれか)。
            "expected_joint" (F1 と human_rate を同じ標本で再標本化した expected_score)、
            "expected" (human_rate は全体の値で固定)、"step" (constrained_score)、
            "linear" (accuracy - ask_cost * human_rate。要求水準なし)。
        n_repeat (int): 各事例を繰り返し評価した回数 (事例単位で再標本化する)。
        max_asks (int): 1事例あたりの問い合わせ上限 (human_rate の分母に掛かる)。
        positive_rate (float | None): 換算先の正例率 π。与えたら F1・human_rate・P(F1>=R)・score を
            正例 π・負例 1-π の比率に換算し、ブートストラップは正例・負例ごとに行う。
            linear では換算しない (None)。
        ask_cost (float | None): linear の c (人間1回の費用を正解何件分とみなすか)。linear でだけ使う。
        multiclass (bool): 多クラスのドメインか (label_pairs がクラス名の組)。linear でだけ使える。

    Returns:
        tuple[str, float, float, dict]: (メタLLMに見せる fitness 文字列, ランキング用スコア,
            人間呼び出し率, 分析用の指標)。
    """
    if score_type not in SCORE_TYPES:
        raise ValueError(f"Unknown score_type: {score_type!r}")
    if score_type == "linear":
        return _linear_fitness(label_pairs, ask_counts, n_repeat, max_asks, positive_rate, ask_cost, multiclass)
    if multiclass:
        raise ValueError(f"多クラスのドメインは score_type 'linear' でだけ採点できます (score_type={score_type!r})")
    assert requirement is not None
    seed = BOOTSTRAP_SEED if score_type == "expected_joint" else None
    bootstrap_f1s, ask_means = _bootstrap_samples(
        label_pairs, n_repeat, ask_counts, seed=seed, positive_rate=positive_rate
    )
    assert ask_means is not None
    ci_lower, ci_upper, median = _percentile_stats(bootstrap_f1s)
    h_rate = _asks_per_instance(label_pairs, ask_counts, positive_rate) / max_asks
    h_samples = ask_means / max_asks
    p_met = float(np.mean(bootstrap_f1s >= requirement)) if bootstrap_f1s.size else 0.0
    scores = {
        "expected_joint": expected_score(bootstrap_f1s, h_samples, requirement),
        "expected": expected_score(bootstrap_f1s, h_rate, requirement),
        "step": constrained_score(median, h_rate, requirement),
    }
    score = scores[score_type]

    metrics = _base_metrics(label_pairs, bootstrap_f1s, n_repeat, seed, positive_rate)
    metrics["human_rate"] = _stats_dict(h_rate, h_samples)
    metrics["p_met"] = p_met
    metrics["score"] = scores
    # 呼び出し回数は上限で丸めて1文字にする (上限1では重複呼び出しも1。human_rate とは一致しないことがある)
    metrics["raw"]["asks"] = "".join(np.base_repr(min(c, max_asks), 36) for c in ask_counts)

    if score_type == "expected_joint":
        # メタLLM には CI を見せない (ばらつきは score と P(F1>=R) に織り込み済み)
        f1_point = metrics["f1"]["point"]
        text = (
            f"P(F1>={requirement:.2f}): {p_met:.2f} | F1: {f1_point * 100:.1f}% | "
            f"human_rate: {h_rate:.3f} | score: {score:.4f}"
        )
        return text, score, h_rate, metrics
    if score_type == "step":
        head = f"Requirement {requirement:.2f} {'MET' if median >= requirement else 'NOT met'}"
    else:
        head = f"P(F1>={requirement:.2f}): {p_met:.2f}"
    text = (
        f"{head} | {_ci_text(ci_lower, ci_upper, median)} | "
        f"human_rate: {h_rate:.3f} | score: {score:.4f}"
    )
    return text, score, h_rate, metrics
