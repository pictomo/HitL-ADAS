# 模倣テーブルを生成する入口。方式は simulators/methods/ のモジュールで切り替える。
#
# 生成した表は dataset/<データセット>/sim_<split>_data[_<名前>].csv に、作り方の記録を同じ名前の .json に保存し、
# 実人間と並べた忠実度（simulators/fidelity.py）を表示する。温度を上げる方式では、同じ設定で作り直しても
# 同じ表にはならないので、一度作った表を固定して使い、作り直したら別条件として扱うこと。
#
#   --limit N     評価セットから N 件だけ抜いて忠実度を表示し、表は保存しない（下見用）
#   --show_prompt 最初の事例のプロンプトを表示して終わる（LLM は呼ばない）
#
# 使い方（リポジトリルートから）:
#   python simulators/build.py --dataset jigsaw-l3o-4k --method g2 --name g2 --size 2000

import argparse
from typing import cast

import pandas as pd

from common import (
    DATASETS,
    REASONING_EFFORTS,
    GenConfig,
    ReasoningEffort,
    build_meta,
    check_overwrite,
    load_split,
    save_table,
    table_path,
)
from fidelity import compare, format_table, load_llm_predictions, positive_rate
from methods import METHODS


def _temperature(value: str) -> float | str:
    """--temperature の値。none は API に温度を渡さない（API の既定 1.0）ことを表す。"""
    return "none" if value == "none" else float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--name", default=None,
                        help="表の名前。sim_<split>_data_<名前>.csv に保存し、search.py の --sim_table <名前> で読む"
                             "（省略すると既定の表 sim_<split>_data.csv）")
    parser.add_argument("--split", default="val", choices=("val", "test"),
                        help="模倣テーブルを作る対象 split（デフォルト: val。最終評価は real で行うので通常は val だけ）")
    parser.add_argument("--model", default="gpt-5.4-mini",
                        help="模倣LLM（デフォルト: gpt-5.4-mini）。評価LLM とは別モデルにすること")
    parser.add_argument("--reasoning_effort", default="none", choices=REASONING_EFFORTS,
                        help="模倣LLM の推論量（デフォルト: none）。none 以外では温度を 1 以外にできない")
    parser.add_argument("--temperature", type=_temperature, default=None,
                        help="模倣LLM の温度（デフォルト: 方式ごとの既定。g2 / g3p は 0、persona_nogold は 1.0）。"
                             "none で API に渡さない")
    parser.add_argument("--seed", type=int, default=0,
                        help="実回答の予算（300件）の抽出と、くじの乱数シード（デフォルト: 0）")
    parser.add_argument("--max_workers", type=int, default=16, help="並列実行数（デフォルト: 16）")
    parser.add_argument("--size", type=int, default=None,
                        help="評価セットの先頭この件数だけで表を作る（search.py の --val_size と同じ。例: jigsaw-l3o-4k で 2000）")
    parser.add_argument("--limit", type=int, default=None, help="評価セットからこの件数だけ抜いて忠実度を表示し、表は保存しない")
    parser.add_argument("--show_prompt", action="store_true", help="最初の事例のプロンプトを表示して終わる（LLM は呼ばない）")
    parser.add_argument("--llm_results", default=None,
                        help="補完性の報告に使う評価LLM（Never-Ask）の予測の結果ファイル。none で出さない"
                             "（既定: fidelity.py のデータセットごとの既定）")
    parser.add_argument("--overwrite", action="store_true", help="既存のテーブルがあっても作り直す")
    args = parser.parse_args()

    method = METHODS[args.method]
    k = DATASETS[args.dataset].n_reserved
    cfg = GenConfig(
        model=args.model,
        reasoning_effort=cast(ReasoningEffort, args.reasoning_effort),
        temperature=(
            method.DEFAULT_TEMPERATURE
            if args.temperature is None
            else None if args.temperature == "none" else float(args.temperature)
        ),
        seed=args.seed,
        max_workers=args.max_workers,
    )
    eval_df, pool = load_split(args.dataset, args.split)
    if args.size is not None:
        eval_df = eval_df.head(args.size)

    if args.show_prompt:
        system, user = method.example_prompt(eval_df, pool, k, cfg)
        print(f"[system]\n{system}\n\n[user]\n{user}")
        return
    if args.limit is None:
        check_overwrite(table_path(args.dataset, args.split, args.name), args.overwrite)
    else:
        eval_df = eval_df.sample(n=args.limit, random_state=args.seed)

    print(f"方式={args.method}  model={cfg.model}  effort={cfg.reasoning_effort}  temperature={cfg.temperature}")
    print(f"対象: {args.dataset} {args.split} {len(eval_df)} 件（1事例 {k} 票）")
    gen = method.generate(eval_df, pool, k, cfg)
    votes = gen.votes

    if args.limit is None:
        meta = build_meta(args.dataset, args.split, args.name, args.method, cfg, len(eval_df), gen)
        path = save_table(args.dataset, args.split, args.name, eval_df["id"], votes, meta, gen.detail)
        print(f"\n保存: {path}")
    else:
        print("\n--limit 指定のため保存しません")

    sim = pd.DataFrame(votes, index=eval_df["id"].to_numpy(), columns=[f"sim_{n}" for n in range(1, k + 1)])
    llm = load_llm_predictions(args.dataset, args.split, args.llm_results)
    print()
    print(format_table(compare(eval_df, {args.name or "生成した表": sim}, k, positive_rate(args.dataset), llm)))


if __name__ == "__main__":
    main()
