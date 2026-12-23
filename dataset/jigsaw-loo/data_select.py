# Jigsaw Unintended Bias データセットから、人間ノードが実票を返せる評価データを構築するスクリプト。
#
# all_data.csv の toxicity は全アノテータの票の平均なので、そのまま gold にすると、人間ノードとして票を返す
# 回答者自身が gold の構成員になってしまう（リーク）。そこで事例ごとに回答者を k 人予約し、
# gold は残り全員の多数決とする（leave-k-out gold）。k は --n_reserved で決める。
# 予約は事例の固定属性なので、gold はエージェントの挙動に依存しない。
# k = 1 は dataset/jigsaw-loo/ に、k >= 2 は dataset/jigsaw-l{k}o/ に出力する。
#
# 原データはコピーせず隣のディレクトリを相対参照する。リポジトリルートから実行すること。

import argparse
import os

import numpy as np
import pandas as pd

RAW_DIR = "dataset/jigsaw-unintended-bias-in-toxicity-classification"

# gold 側に残す最低人数。回答者プールに入れるにはユニーク評価者数が 予約人数 + これ 以上必要。
N_GOLD_MIN = 3

VAL_SIZE_PER_CLASS = 500
TEST_SIZE_PER_CLASS = 500
# few-shot プール（模倣器が使う実回答の元）は、模倣器の適用先（balanced な val）と分布を揃える
FEWSHOT_SIZE_PER_CLASS = 500

SEED = 0


def tag(n_reserved: int) -> str:
    """予約人数からデータセット名の略号を返す (1 -> "loo", 3 -> "l3o")。"""
    return "loo" if n_reserved == 1 else f"l{n_reserved}o"


def resp_cols(n_reserved: int) -> list[str]:
    """予約者の票の列名。予約1人は resp、複数なら予約順に resp_1, resp_2, ...。"""
    return ["resp"] if n_reserved == 1 else [f"resp_{i + 1}" for i in range(n_reserved)]


def build_pool(n_reserved: int) -> pd.DataFrame:
    """個別アノテーションから (id, gold, resp..., n_annotators) のプールを構築する。

    Args:
        n_reserved (int): 事例ごとに予約する回答者数。

    Returns:
        pd.DataFrame: id をインデックスに持ち、gold/resp... が bool、n_annotators が int の表。
    """
    n_min = n_reserved + N_GOLD_MIN
    print("読み込み: toxicity_individual_annotations.csv (417MB)...")
    ann = pd.read_csv(
        f"{RAW_DIR}/toxicity_individual_annotations.csv",
        usecols=["id", "worker", "toxic"],
        dtype={"id": "int64", "worker": "int64", "toxic": "int8"},
    )
    print(f"  生行数: {len(ann):,}")

    # 同一 worker が同一事例に複数回答している行が 1.29% ある。1人1票に正規化する。
    ann = ann.drop_duplicates(subset=["id", "worker"], keep="first")
    print(f"  (id, worker) 重複除去後: {len(ann):,}")

    n_workers = ann.groupby("id")["toxic"].size()
    keep = n_workers[n_workers >= n_min].index
    print(f"  n >= {n_min} の事例: {len(keep):,} / {len(n_workers):,} "
          f"(除外 {len(n_workers) - len(keep):,})")
    ann = ann[ann["id"].isin(set(keep))].copy()

    # 事例内での評価者の並び順を決定論的な擬似ランダムで決める。
    # random_state ではなく (worker, id) から直接導出することで、実行環境や
    # pandas のバージョンに依らず常に同じ予約結果になる。
    order_key = (
        (ann["worker"].to_numpy() * 2654435761 + ann["id"].to_numpy() * 40503)
        % (2**31)
    ).astype("int64")
    ann["_order"] = order_key
    ann = ann.sort_values(["id", "_order"], kind="stable")
    ann["_rank"] = ann.groupby("id").cumcount()

    # 予約者の票を予約順に列へ並べる (resp または resp_1..resp_k)
    reserved = ann[ann["_rank"] < n_reserved]
    resp = reserved.pivot(index="id", columns="_rank", values="toxic").astype(bool)
    resp.columns = resp_cols(n_reserved)
    gold_pool = ann[ann["_rank"] >= n_reserved].groupby("id")["toxic"].agg(["sum", "size"])

    # gold プールが偶数人で票が半々に割れる事例は gold が定義できないので除外する
    tie = (gold_pool["size"] % 2 == 0) & (gold_pool["sum"] * 2 == gold_pool["size"])
    print(f"  gold 同点で除外: {int(tie.sum()):,} 事例 ({tie.mean() * 100:.3f}%)")

    gold = (gold_pool["sum"] / gold_pool["size"] >= 0.5)[~tie]
    pool = pd.concat(
        [
            gold.rename("gold"),
            resp.loc[gold.index],
            (gold_pool["size"] + n_reserved).loc[gold.index].rename("n_annotators"),
        ],
        axis=1,
    )
    print(f"  プール: {len(pool):,} 事例 "
          f"(toxic {int(pool['gold'].sum()):,} / non-toxic {int((~pool['gold']).sum()):,})")
    return pool


def load_pool(n_reserved: int, out_dir: str, rebuild: bool) -> pd.DataFrame:
    """プールをキャッシュから読む。無いか --rebuild 指定時は再構築して保存する。"""
    cache = f"{out_dir}/{tag(n_reserved)}_pool.csv.gz"
    if not rebuild and os.path.exists(cache):
        print(f"キャッシュから読み込み: {cache}")
        return pd.read_csv(cache, index_col="id")
    pool = build_pool(n_reserved)
    pool.to_csv(cache)
    print(f"キャッシュ保存: {cache}")
    return pool


def attach_comments(frames: dict) -> dict:
    """サンプリング済みの id 集合にだけ comment_text を結合する。

    all_data.csv は 916MB あるため、全件をメモリに載せずチャンクで読み、
    必要な数千件だけを拾う。

    Args:
        frames (dict): 名前 -> id をインデックスに持つ DataFrame。

    Returns:
        dict: comment_text 列を加えた同じ構造の辞書。
    """
    wanted = set()
    for df in frames.values():
        wanted |= set(df.index)
    print(f"comment_text を結合: 対象 {len(wanted):,} 件 (all_data.csv をチャンク読み)")

    chunks = []
    for chunk in pd.read_csv(
        f"{RAW_DIR}/all_data.csv", usecols=["id", "comment_text"], chunksize=200_000
    ):
        hit = chunk[chunk["id"].isin(wanted)]
        if len(hit):
            chunks.append(hit)
    texts = pd.concat(chunks).set_index("id")["comment_text"]
    print(f"  取得: {len(texts):,} 件")

    out = {}
    for name, df in frames.items():
        joined = df.join(texts, how="inner")
        # comment_text が NaN の行（全体で4件）はLLMへの入力を作れないので除外する
        n_before = len(joined)
        joined = joined[joined["comment_text"].notna()]
        if n_before != len(joined):
            print(f"  {name}: comment_text が NaN の {n_before - len(joined)} 件を除外")
        out[name] = joined
    return out


def sample_balanced(pool: pd.DataFrame, n_per_class: int, rng) -> pd.Index:
    """gold で層化して各クラス n_per_class 件の id を引く。

    name="id" を付けるのは、これを .loc の indexer に使うと結果の DataFrame が
    この Index の名前を引き継ぐため。名前が無いと CSV の id 列が
    ヘッダ無し (Unnamed: 0) で書き出され、読み手が id を引けなくなる。
    """
    tox = pool.index[pool["gold"]].to_numpy()
    non = pool.index[~pool["gold"]].to_numpy()
    return pd.Index(
        np.concatenate(
            [
                rng.choice(tox, n_per_class, replace=False),
                rng.choice(non, n_per_class, replace=False),
            ]
        ),
        name="id",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="キャッシュを無視してプールを原データから再構築する",
    )
    parser.add_argument(
        "--n_reserved",
        type=int,
        default=3,
        help="事例ごとに予約する回答者数 (デフォルト: 3 = jigsaw-l3o)",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="出力先 (デフォルト: 予約1人なら dataset/jigsaw-loo、k 人なら dataset/jigsaw-l{k}o)",
    )
    parser.add_argument(
        "--val_per_class",
        type=int,
        default=VAL_SIZE_PER_CLASS,
        help=f"val の1クラスあたりの件数 (デフォルト: {VAL_SIZE_PER_CLASS})",
    )
    parser.add_argument(
        "--test_per_class",
        type=int,
        default=TEST_SIZE_PER_CLASS,
        help=f"test の1クラスあたりの件数 (デフォルト: {TEST_SIZE_PER_CLASS})",
    )
    args = parser.parse_args()
    k = args.n_reserved
    out_dir = args.out_dir or f"dataset/jigsaw-{tag(k)}"
    os.makedirs(out_dir, exist_ok=True)

    pool = load_pool(k, out_dir, args.rebuild)
    rng = np.random.RandomState(SEED)

    # val / test / fewshot が互いに素になるよう、プールから順に引いて都度取り除く。
    remaining = pool
    splits = {}
    for name, n_per_class in [
        ("val", args.val_per_class),
        ("test", args.test_per_class),
        ("fewshot", FEWSHOT_SIZE_PER_CLASS),
    ]:
        ids = sample_balanced(remaining, n_per_class, rng)
        splits[name] = remaining.loc[ids].sample(frac=1, random_state=SEED)
        remaining = remaining.drop(ids)

    # id の重複が無いことを確認する
    all_ids = [set(df.index) for df in splits.values()]
    for i, a in enumerate(all_ids):
        for b in all_ids[i + 1 :]:
            assert not (a & b), "split 間で id が重複しています"
    print("split 間の id 重複チェック: OK")

    splits = attach_comments(splits)

    rcols = resp_cols(k)
    cols = ["comment_text", "gold", *rcols, "n_annotators"]
    paths = {
        "val": f"{out_dir}/sampled_{tag(k)}_val_data.csv",
        "test": f"{out_dir}/sampled_{tag(k)}_test_data.csv",
        "fewshot": f"{out_dir}/fewshot_pool.csv",
    }
    print()
    for name, df in splits.items():
        df.index.name = "id"
        df[cols].to_csv(paths[name])
        print(f"{name:<8} {len(df):>5} 件  gold toxic 率 {df['gold'].mean():.3f}")
        answers = {c: df[c] for c in rcols}
        if k > 1:
            # 予約者全員の多数決 (k が偶数で同数なら toxic 側に倒す)
            answers["majority"] = df[rcols].sum(axis=1) * 2 >= k
            agree = df[rcols].nunique(axis=1).eq(1).mean()
            print(f"         予約者 {k} 人の全員一致率 {agree:.3f}")
        for label, resp in answers.items():
            acc = (resp == df["gold"]).mean()
            rec = resp[df["gold"]].mean()
            spec = (~resp[~df["gold"]]).mean()
            tp = (resp & df["gold"]).sum()
            fp = (resp & ~df["gold"]).sum()
            prec = tp / (tp + fp) if tp + fp else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            print(
                f"         回答者 {label:<8}: acc {acc:.4f}  recall {rec:.4f}  spec {spec:.4f}  "
                f"precision {prec:.4f}  F1 {f1:.4f}"
            )
        print(f"         -> {paths[name]}")


if __name__ == "__main__":
    main()
