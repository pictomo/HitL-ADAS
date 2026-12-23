# エージェントアーキテクチャの自動探索・評価を行うメインモジュール
# 解くタスク (ドメイン) は --dataset から決まり、ドメイン固有の文言は domains/<domain>.py が持つ
# LLMを用いて新しいエージェント設計を提案・評価し、進化的に最適なエージェントを探索する
#
# ADAS (https://github.com/ShengranHu/ADAS) の Meta Agent Search をもとに、人間への問い合わせを扱えるように変更したもの

import argparse
import copy
import json
import logging
import os
import shlex
import sys
import threading
import time
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor

import backoff

import openai
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

from adhitlas_prompt import (
    baseline_keys,
    get_baselines,
    hitl_baseline_keys,
    get_prompt,
    linear_thoughts,
    get_reflexion_prompt,
)
from datasets import get_adapter, available_datasets
from domains import get_domain
from images import make_attacher

# OpenAI APIクライアントの初期化
client = openai.OpenAI(timeout=60.0)

from utils import (
    CONFIDENCE_LEVEL,
    NUM_BOOTSTRAP_SAMPLES,
    get_all_examples,
    random_id,
    fitness_string,
    nohitl_metrics,
    parse_bool_prediction,
    parse_label_prediction,
    compute_f1,
    human_rate,
)

# エージェント間でやり取りされる情報を保持する名前付きタプル
# name: フィールド名, author: 生成者, content: 内容, iteration_idx: イテレーション番号
Info = namedtuple("Info", ["name", "author", "content", "iteration_idx"])

# LLMの出力フォーマットを指定するテンプレート (JSON形式での応答を強制)
FORMAT_INST = (
    lambda request_keys: f"""Reply EXACTLY with the following JSON format.\n{str(request_keys)}\nDO NOT MISS ANY REQUEST FIELDS and ensure that your response is a well-formed JSON object!\n"""
)
# LLMの役割記述テンプレート
ROLE_DESC = lambda role: f"You are a {role}."
# デバッグ出力フラグ (--debug フラグで ON になる)
PRINT_LLM_DEBUG = False
# 探索モードフラグ (evaluate_forward_fn が探索中か最終評価かに応じて自動更新する)
SEARCHING_MODE = True
# エージェント評価用モデル (__main__で args.eval_model から上書きされる)
EVAL_MODEL = "gpt-5-nano"
# エージェント評価用推論量 (--eval_reasoning_effort から上書きされる)
EVAL_REASONING_EFFORT = "minimal"
# エージェント評価用の温度 (--eval_temperature から上書きされる)。None なら API に渡さない (API の既定値 1.0)
EVAL_TEMPERATURE = None
# メタLLM用推論量 (--meta_reasoning_effort から上書きされる)
META_REASONING_EFFORT = "none"
# 評価エージェントのLLM応答の最大トークン数
# (メタプロンプトの [MAX_COMPLETION_TOKENS] にも埋め込まれ、生成コードへの制約として提示される)
MAX_COMPLETION_TOKENS = 4096
# メタLLM (エージェント生成) の応答の最大トークン数
# (生成されるコードは長いので、評価エージェントの上限とは別に持つ)
META_MAX_COMPLETION_TOKENS = 8192

# 評価LLM (LLMAgentBase.query) の呼び出し回数と、そのうち応答を読み取れず空欄で補った回数、その原因の内訳
# (原因 -> 回数。API のエラーは "状態コード:エラーコード" (例 "400:pc_blocked" は安全フィルタの拒否)、それ以外は例外の型名)。
# evaluate_forward_fn が評価ごとに 0 にリセットし、結果の metrics に記録する (失敗は採点上は負例になるため)
_LLM_STATS_LOCK = threading.Lock()
# blocked_retries は、安全フィルタの拒否 (400:pc_blocked) で送り直した回数 (送り直して通ったものも含む)
_LLM_STATS: dict = {"calls": 0, "failed": 0, "failure_kinds": {}, "blocked_retries": 0}
# LLM の呼び出しが安全フィルタに拒否されたとき、同じ依頼を送り直す回数の上限。
# 上限まで拒否されたら、評価LLM では失敗 (不正解)、メタLLM ではその世代の生成の失敗になる
BLOCKED_RETRIES = 2


def _llm_failure_kind(e: BaseException) -> str:
    """評価LLM の呼び出しが失敗した原因の短い名前 (_LLM_STATS の failure_kinds のキー)。"""
    if isinstance(e, openai.APIStatusError):
        return f"{e.status_code}:{getattr(e, 'code', None) or type(e).__name__}"
    return type(e).__name__

# 人間エキスパートの呼び出し回数を集計するスレッドセーフカウンタ
# evaluate_forward_fn が評価ごとに 0 にリセットし、HumanExpert.ask が加算する
_HUMAN_CALL_LOCK = threading.Lock()
_HUMAN_CALL_COUNT = 0
# forward から参照される人間オラクル。evaluate_forward_fn が評価ごとに設定する
# (forward は exec で globals() スコープに束縛されるため、モジュールグローバルとして見える)
ask_human = None
# forward から参照される読み取り専用の要求水準。evaluate_forward_fn が設定する
REQUIREMENT_LEVEL = 1.0
# forward から参照される読み取り専用の、人間1回の費用 c (--ask_cost。score_type linear のときだけ値を持つ)。
# evaluate_forward_fn が設定する
ASK_COST = None
# forward から参照される読み取り専用の、1事例あたりの人間への問い合わせ上限 (--max_asks)。
# evaluate_forward_fn が設定する
MAX_ASKS = 1


class HumanQueryLimitExceeded(Exception):
    """1事例あたりの問い合わせ上限 (MAX_ASKS >= 2) を超えて ask_human を呼んだときの例外。

    forward のスコープ (globals) から見えるので、生成エージェントは捕まえて自分の判断で答えを返せる。
    捕まえ損ねた場合も evaluate_forward_fn がその事例だけ既定の予測で埋める (評価全体は止めない)。
    """


# 評価LLM への回答形式の指示 (__main__ で domains/<domain>.py の値に上書きされる)。
# snippets/<domain>/utility_code.py の [ANSWER_FORMAT] と必ず同一になる (同じ定数から供給する)
ANSWER_FORMAT = ""
# 多クラスのドメインのクラス名 (__main__ で domains/<domain>.py の LABELS に上書きされる)。
# None なら二値で、答えを parse_bool_prediction で読み、F1 (人間なし) か要求水準つきの score で採点する。
# クラス名なら答えを parse_label_prediction で読み、accuracy で採点する
LABELS = None
# 画像つきの事例で、評価LLM へのメッセージ中の画像の目印の直後に画像を差し込む関数 (images.make_attacher)。
# evaluate_forward_fn が評価ごとに設定する。画像を持たないデータセットでは None (メッセージは文字列のまま)
_attach_images = None

# カンニング対策の簡易静的チェックで禁止する識別子
# (正解ラベルへ ask_human 以外で到達しようとするコードを検出する。クロージャが本来の防壁で、これは補助的なトリップワイヤ)
_FORBIDDEN_IDENTIFIERS = (
    "get_all_examples",
    "id_to_label",
    "content_to_label",
    "_lookup_label",
    "id_to_human",
    "content_to_human",
    "_lookup_human",
    "__closure__",
    "__globals__",
    "func_closure",
    "co_consts",
    "gi_frame",
    # 画像つきの事例。目印 -> 画像のパス (クラスがわかるファイル名) を持つクロージャと、
    # 評価の並びの CSV の id (同じくクラスを含む) や gold を返すアダプタの関数
    "_attach_images",
    "getclosurevars",
    "_ordered(",
    # 評価用の CSV を直接読むこと
    "sampled_val_data",
    "sampled_test_data",
    "sim_pool",
)


def _is_binary() -> bool:
    """答えが true / false のドメインか。False なら答えはクラス名で、accuracy で採点する
    (F1 と正例率での換算は二値用なので使わない)。"""
    return LABELS is None


# API の使用トークン数 (モデル -> 種類 -> 数)。この実行 (プロセス) の分を数え、結果ファイルの実行メタ情報の
# "token_usage" に、実行ごとのキー (_PROCESS_KEY) で書く。途中から再開した実行は別のキーになるので、
# 全部の和がその結果ファイルの総使用量になる
_TOKEN_USAGE: dict = {}
_TOKEN_USAGE_LOCK = threading.Lock()
_PROCESS_KEY = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} pid {os.getpid()}"


def _record_token_usage(model: str, usage) -> None:
    """応答の usage を _TOKEN_USAGE に足す (usage が無い応答は呼び出し回数だけ数える)。"""
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    counts = {
        "calls": 1,
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "cached_input_tokens": getattr(prompt_details, "cached_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", 0) or 0,
    }
    with _TOKEN_USAGE_LOCK:
        totals = _TOKEN_USAGE.setdefault(model, {})
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v


def _save_archive(file_path: str, archive: list) -> None:
    """archive を file_path に JSON として書き出す (親ディレクトリが無ければ作成する) 。

    先頭が実行メタ情報なら、この実行の API の使用トークン数をその "token_usage" に書き添える。

    同じディレクトリの一時ファイルに書いてから置き換える (os.replace は同じファイルシステム内で不可分)。
    書き込みの途中でプロセスが止まっても、元の結果ファイルが壊れないようにするため。
    """
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    if archive and _RUN_META_KEY in archive[0]:
        with _TOKEN_USAGE_LOCK:
            usage = copy.deepcopy(_TOKEN_USAGE)
        if usage:
            archive[0].setdefault("token_usage", {})[_PROCESS_KEY] = usage
    tmp_path = f"{file_path}.tmp"
    with open(tmp_path, "w") as json_file:
        json.dump(archive, json_file, indent=4)
    os.replace(tmp_path, file_path)


# 実行メタ情報エントリ (results/{expr_name}.json 先頭に追記する run_command/options) を
# 識別するための専用キー。agentエントリ (name/code/fitness/generation等) とは衝突しない
_RUN_META_KEY = "run_command"

# 一度でも評価結果 (fitness) が記録された後は変更不可とするオプション
# (変更すると既存エントリと新規エントリの公平な比較ができなくなるため)
_LOCKED_OPTION_KEYS = (
    "model",
    "eval_model",
    "dataset",
    "meta_reasoning_effort",
    "eval_reasoning_effort",
    "n_repeat",
    "requirement_level",
    "cheat_guard",
    "human_source",
    "score_type",
    "max_asks",
    "prevalence_weighting",
    "sim_table",
    "ask_cost",
    "eval_temperature",
)


def _extract_run_meta(archive: list) -> tuple:
    """archive先頭の実行メタ情報エントリを取り出す。無ければ (None, archive) を返す。"""
    if archive and _RUN_META_KEY in archive[0]:
        return archive[0], archive[1:]
    return None, archive


def _build_run_meta(args, prev_meta: dict | None = None) -> dict:
    """現在のコマンドライン引数から実行メタ情報エントリを構築する。

    options には解決済みの全コマンドライン引数に加え、コマンドラインから変えられない
    ブートストラップの設定 (再標本化回数・信頼水準) も記録する。
    前の実行の使用トークン数 (prev_meta の "token_usage") は引き継ぐ (この実行の分は _save_archive が書き足す)。
    """
    meta: dict = {
        _RUN_META_KEY: "python " + shlex.join(sys.argv),
        "options": {
            **vars(args),
            "num_bootstrap_samples": NUM_BOOTSTRAP_SAMPLES,
            "confidence_level": CONFIDENCE_LEVEL,
        },
    }
    if prev_meta and prev_meta.get("token_usage"):
        meta["token_usage"] = copy.deepcopy(prev_meta["token_usage"])
    return meta


def _check_locked_options(prev_meta, args) -> None:
    """既に評価済みのエントリがある場合、比較不能になる設定変更を拒否する。"""
    if prev_meta is None:
        return
    prev_options = prev_meta.get("options", {})
    for key in _LOCKED_OPTION_KEYS:
        # 記録の無いキーは、指定なし (None) とみなす
        prev_value = prev_options.get(key)
        new_value = getattr(args, key)
        if prev_value != new_value:
            raise SystemExit(
                f"--{key} は既に評価済みのエントリがあるため変更できません "
                f"(前回: {prev_value!r}, 今回: {new_value!r})。"
                "別の --expr_name で新しい実験として実行してください。"
            )


def _check_baseline_target_additions(
    prev_meta, target_names: set, has_generation: bool, baselines: dict
) -> None:
    """1世代以上生成済みの場合、新しいbaselineを対象に追加することを拒否する (対象の縮小は許容) 。"""
    if prev_meta is None or not has_generation:
        return
    prev_baselines_spec = prev_meta.get("options", {}).get("baselines")
    if prev_baselines_spec is None:
        return
    # 前回の指定は前回の人間ソース・問い合わせ上限で解釈する
    # (human_source を持たない古い結果ファイルは oracle 相当、max_asks を持たないものは1回まで)
    prev_options = prev_meta.get("options", {})
    prev_source = prev_options.get("human_source", "oracle")
    prev_max_asks = prev_options.get("max_asks") or 1
    prev_keys = _resolve_baseline_keys(prev_baselines_spec, prev_source, prev_max_asks)
    prev_names = {baselines[k]["name"] for k in prev_keys if k in baselines}
    added = target_names - prev_names
    if added:
        raise SystemExit(
            "--baselines: 既に1世代以上生成済みのため、新しいbaselineを対象に追加できません "
            f"(追加された対象: {sorted(added)})。"
            "対象を減らす変更のみ許容されます。別の --expr_name で新しい実験として実行してください。"
        )


def _evaluated_examples(split: str, args, final: bool) -> list[dict]:
    """評価に使う事例 (--val_size / --test_size で先頭 N 件に絞ったもの。--n_repeat の複製前)。

    final が True なら最終評価 (--test_size)、False なら探索中の評価 (--val_size) の範囲。
    模倣テーブルは val の一部だけを作ることがあるので、回答の有無の検査もこの範囲だけで行う。
    """
    examples = get_all_examples(split, args.dataset, args.sim_table)
    size = args.test_size if final else args.val_size
    return examples if size is None else examples[:size]


def _check_human_source_available(args) -> None:
    """評価に使う各 split で --human_source の回答テーブルが揃っているか起動時に検査する。

    evaluate_forward_fn でも検出されるが、test の評価は探索を全部終えた後になるので、LLM を呼ぶ前に落とす。

    Raises:
        SystemExit: いずれかの split で選択した人間ソースの回答が得られない場合。
    """
    # 人間なしは回答テーブルを使わない (test 側も none に揃っていることは起動時に検査済み)
    if args.human_source == "none":
        return
    targets = [("--human_source", args.human_source, "val", False)]
    if args.test_eval:
        targets.append(("--test_human_source", args.test_human_source, args.test_split, True))
    for opt, source, split, final in targets:
        examples = _evaluated_examples(split, args, final)
        if not any(e["human"][source] is None for e in examples):
            continue
        # sim は探索用 (val) の模倣テーブルをまだ生成していないことが多いので、作り方を案内する
        if source == "sim" and opt == "--human_source":
            table = "既定" if args.sim_table is None else f"--sim_table {args.sim_table!r} の"
            hint = (
                f"simulators/README.md の手順で{table}模倣テーブルを生成する（表が val の一部だけなら、"
                "--val_size をその範囲に合わせる）か、"
            )
        elif source == "sim":
            hint = "最終評価は real で行う想定で、test の模倣テーブルは作っていません。"
        else:
            hint = f"dataset={args.dataset!r} はこのソースを持ちません。"
        tail = (
            "別の --test_human_source を指定するか、--no_test_eval を付けてください。"
            if opt == "--test_human_source"
            else "別のソースを指定してください。"
        )
        raise SystemExit(
            f"{opt} {source} の回答が dataset={args.dataset!r} の "
            f"split={split!r} で得られません。\n  {hint}{tail}"
        )


def _resolve_max_asks(args) -> None:
    """--max_asks を検査し、未指定なら既定値に解決する (人間なしでは何もしない)。

    既定は、探索に使う人間ソースが1事例あたりに用意している回答者数 (jigsaw-l3o の real / sim は3)。
    oracle は何回聞いても正解を返すので、そのデータセットが予約した回答者数 (real / sim の回答数。無ければ1)
    まで聞けることにする。
    最終評価の人間ソースも同じ回数に応えられる必要がある。
    _check_human_source_available の後に呼ぶこと (回答テーブルが揃っている前提)。

    Raises:
        SystemExit: 指定された回数に応えられない人間ソースがある場合。
    """
    if args.human_source == "none":
        return

    def available(source: str, split: str, final: bool) -> int:
        examples = _evaluated_examples(split, args, final)
        if source == "oracle":
            counts = [
                available(s, split, final)
                for s in ("real", "sim")
                if all(e["human"][s] is not None for e in examples)
            ]
            return max(counts, default=1)
        return min(
            1 if isinstance(a, (bool, str)) else len(a) for a in (e["human"][source] for e in examples)
        )

    if args.max_asks is None:
        args.max_asks = available(args.human_source, "val", False)
    targets = [("--human_source", args.human_source, "val", False)]
    if args.test_eval:
        targets.append(("--test_human_source", args.test_human_source, args.test_split, True))
    for opt, source, split, final in targets:
        n = available(source, split, final)
        if n < args.max_asks:
            raise SystemExit(
                f"--max_asks {args.max_asks} に対し、{opt} {source} は dataset={args.dataset!r} の "
                f"split={split!r} で1事例あたり {n} 人分の回答しか持ちません。"
            )


def _positive_rate(args) -> float | None:
    """採点時に換算する正例率 π (アダプタの POSITIVE_RATE)。換算しないなら None。"""
    return get_adapter(args.dataset).POSITIVE_RATE if args.prevalence_weighting else None


def _metrics(result: tuple, args) -> dict:
    """評価結果 (label_pairs, human_count, num_instances, ask_counts, llm_stats) から記録する指標を求める。

    人間なし (none) は fitness (F1 か accuracy の CI 文字列) だけを持つ。
    HITL ありは fitness に加えて score と human_rate を持つ。
    どちらも分析用の指標 metrics を持つ (メタLLM には見せない。adhitlas_prompt.HIDDEN_ENTRY_KEYS)。
    """
    label_pairs, _, _, ask_counts, llm_stats = result
    multiclass = not _is_binary()
    if args.human_source == "none":
        text, metrics = nohitl_metrics(label_pairs, args.n_repeat, _positive_rate(args), multiclass)
        metrics["llm_calls"] = llm_stats
        return {"fitness": text, "metrics": metrics}
    text, score, h_rate, metrics = fitness_string(
        label_pairs,
        ask_counts,
        args.requirement_level,
        args.score_type,
        args.n_repeat,
        args.max_asks,
        _positive_rate(args),
        args.ask_cost,
        multiclass,
    )
    # 評価LLM の呼び出し回数と、応答を読み取れず空欄 (= 負例) で補った回数 (メタLLM には見せない)
    metrics["llm_calls"] = llm_stats
    return {"fitness": text, "score": score, "human_rate": h_rate, "metrics": metrics}


def _record_val_metrics(entry: dict, result: tuple, args) -> None:
    """評価結果から検証指標を entry に書き込み、生成時だけ使うフィールド (debug_thought / reflection) を除く。"""
    entry.update(_metrics(result, args))
    # linear は要求水準を持たない (c は結果ファイルの options に記録する)
    if args.human_source != "none" and args.score_type != "linear":
        entry["requirement_level"] = args.requirement_level
    for key in ("debug_thought", "reflection"):
        entry.pop(key, None)


def _is_broken_val(result: tuple) -> bool:
    """壊れたエージェント (F1≈0 かつ人間呼び出し≈0) かどうかを判定する。

    要求水準を満たせない弱いエージェントは「壊れている」とはみなさず (負スコアで残す)、
    何も返せず人間にも委ねない (=実質クラッシュ) エージェントのみを壊れたものとして扱う。
    多クラスのドメインでは F1 の代わりに accuracy で見る。
    """
    label_pairs, human_count, num_instances, _, _ = result
    if _is_binary():
        quality = compute_f1(label_pairs)
    else:
        quality = sum(t == p for t, p in label_pairs) / len(label_pairs) if label_pairs else 0.0
    h = human_count / num_instances if num_instances else 0.0
    return quality < 0.01 and h < 0.01


def _answer_list(answer, source: str, max_asks: int) -> list:
    """1事例の人間回答を、ask_human が返す順のリストにする (1人分しか持たないデータセットは bool 1つ、
    多クラスのドメインではクラス名1つ)。

    oracle は何回聞いても同じ正解を返すので、上限の回数分だけ並べる。
    """
    answers = [answer] if isinstance(answer, (bool, str)) else answer
    return answers[:1] * max_asks if source == "oracle" else answers


def _check_cheat_guard(forward_str: str) -> None:
    """生成コードがラベルへ ask_human 以外で直接アクセスしようとしていないか簡易チェックする。

    ヒット時は例外を投げ、search() のデバッグループでメタLLMに再生成させる (ソフトな防御)。
    クロージャによる隠蔽が本来の防壁であり、これは誤検知を許容する補助的なトリップワイヤ。
    """
    hits = [tok for tok in _FORBIDDEN_IDENTIFIERS if tok in forward_str]
    if hits:
        raise Exception(
            "Forbidden identifier(s) detected: "
            + ", ".join(hits)
            + ". The ONLY sanctioned way to obtain a correct label is ask_human(taskInfo), "
            "and every such call is counted. Remove any direct label/closure/global access."
        )


def _resolve_baseline_keys(spec: str, human_source: str, max_asks: int = 1) -> list:
    """--baselines の指定文字列を baseline キーの一覧に解決する。

    キー集合はドメインに依存せず、人間ソースと問い合わせ上限だけで決まる (baseline_keys())。
    カンマ区切りの各トークンは 'all' (その人間ソースの全キー)・'hitl' (hitl_baseline_keys()。
    HITLネイティブ4種、2回以上聞けるなら6種。人間なしでは使えない)・または個別キーのいずれかとして展開する。
    'hitl,all,sc' のようにキーワードと個別キーを混在・重複指定しても、重複を除いて
    順序を保ったまま和集合に展開される。未知のキーはタイプミス検出のためエラーにする。
    空文字列を指定した場合は対象なし (空リスト) として扱う (実行設定だけ保存したい場合などに使う)。
    """
    spec = spec.strip()
    if not spec:
        return []
    keys: list = []
    seen = set()
    valid_keys = baseline_keys(human_source, max_asks)
    keywords = ["all"] if human_source == "none" else ["all", "hitl"]
    for tok in (t.strip() for t in spec.split(",")):
        if tok == "all":
            expanded = list(valid_keys)
        elif tok == "hitl" and "hitl" in keywords:
            expanded = hitl_baseline_keys(max_asks)
        elif tok in valid_keys:
            expanded = [tok]
        else:
            valid = ", ".join(f"'{k}'" for k in keywords) + ", " + ", ".join(valid_keys)
            raise SystemExit(
                f"Unknown --baselines key for --human_source {human_source}: '{tok}'. "
                f"Valid keys: {valid}"
            )
        for k in expanded:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def _positive_int(value: str) -> int:
    """1以上の整数のみを許可するargparse用の型バリデータ。"""
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got {ivalue})")
    return ivalue


def _nonnegative_int(value: str) -> int:
    """0以上の整数のみを許可するargparse用の型バリデータ。"""
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (got {ivalue})")
    return ivalue


def _unit_float(value: str) -> float:
    """[0, 1]の範囲のみを許可するargparse用の型バリデータ (F1中央値のスケールに対応)。"""
    fvalue = float(value)
    if not (0.0 <= fvalue <= 1.0):
        raise argparse.ArgumentTypeError(f"must be in [0, 1] (got {fvalue})")
    return fvalue


class APIUnavailableError(BaseException):
    """API が使えなくなった (クレジット切れ・認証エラー・再試行し尽くした) ので、実験全体を止めるための例外。

    BaseException にするのは、評価中の `except Exception` (LLMAgentBase.query や生成エージェントのコード) に
    握りつぶされないため。握りつぶされると、答えが空欄 (= 負例) のまま評価が「成功」として記録されてしまう。
    """


# API が使えなくなったことを全スレッドに知らせる。立ったら以後の呼び出しは API を呼ばずに中止する
_API_ABORT = threading.Event()
# 最初に起きた原因 (中止の表示に使う。並列の呼び出しのどれが先に投げても、本当の原因を出すため)
_API_ABORT_REASON: list[str] = []
_API_ABORT_LOCK = threading.Lock()
# 一時的な失敗とみなして再試行するエラー
_RETRYABLE_API_ERRORS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)
# 再試行しても回復しないエラー (認証・権限)。クレジット切れは RateLimitError の code で見分ける
_FATAL_API_ERRORS = (openai.AuthenticationError, openai.PermissionDeniedError)


def _is_insufficient_quota(e: Exception) -> bool:
    """クレジット切れか。レート制限と同じ RateLimitError (429) で返るので、エラーの type と code で見分ける。

    type か code が "insufficient_quota"、または code が "credit_balance_exhausted" のものをクレジット切れとみなす。
    """
    if not isinstance(e, openai.RateLimitError):
        return False
    return "insufficient_quota" in (getattr(e, "type", None), getattr(e, "code", None)) or getattr(
        e, "code", None
    ) == "credit_balance_exhausted"


@backoff.on_exception(
    backoff.expo,
    _RETRYABLE_API_ERRORS,
    max_tries=10,
    # クレジット切れは待っても回復しないので再試行しない。ほかのスレッドが中止を決めたら、それ以上待たない
    giveup=lambda e: _is_insufficient_quota(e) or _API_ABORT.is_set(),
)
def _create_with_retry(**kwargs):
    return client.chat.completions.create(**kwargs)


def _create_completion_resending_blocked(on_retry, **request):
    """_create_completion を呼び、安全フィルタの拒否 (400:pc_blocked) なら同じ依頼のまま BLOCKED_RETRIES 回まで送り直す。

    それでも拒否されたら例外のまま返す。送り直すたびに on_retry() を呼ぶ。
    """
    for attempt in range(BLOCKED_RETRIES + 1):
        try:
            return _create_completion(**request)
        except openai.BadRequestError as e:
            if getattr(e, "code", None) != "pc_blocked" or attempt == BLOCKED_RETRIES:
                raise
            on_retry()
    raise AssertionError("unreachable")


def _count_eval_blocked_retry():
    with _LLM_STATS_LOCK:
        _LLM_STATS["blocked_retries"] += 1


def _create_completion(**kwargs):
    """chat.completions.create を呼ぶ。一時的な失敗は再試行し、API が使えなくなったら実験全体を止める。

    クレジット切れ・認証エラーは再試行せず、レート制限・タイムアウト・接続・サーバーのエラーは再試行し尽くしたら、
    _API_ABORT を立てて APIUnavailableError を投げる。立った後の呼び出しは API を呼ばずにすぐ投げる。
    """
    if _API_ABORT.is_set():
        raise APIUnavailableError(_API_ABORT_REASON[0])
    try:
        response = _create_with_retry(**kwargs)
        _record_token_usage(kwargs.get("model", "?"), getattr(response, "usage", None))
        return response
    except (*_RETRYABLE_API_ERRORS, *_FATAL_API_ERRORS) as e:
        with _API_ABORT_LOCK:
            if not _API_ABORT_REASON:
                _API_ABORT_REASON.append(f"{type(e).__name__}: {e}")
        _API_ABORT.set()
        raise APIUnavailableError(_API_ABORT_REASON[0]) from e


# API の失敗した試行の数 (種類 -> 回数)。レート制限に当たっているか (並列数を下げるべきか) を見るために数える。
# OpenAI の SDK は失敗した呼び出しを自分で再試行し (既定で2回)、その後で _create_with_retry の backoff が再試行する。
# SDK は試行が失敗するたびに openai._base_client のロガーへ原因つきの DEBUG の記録を出すので、それを数える
_API_FAILURES: Counter = Counter()
_API_FAILURES_LOCK = threading.Lock()
# 失敗が続くときに累計を画面に出す間隔 (秒)
_API_FAILURES_REPORT_INTERVAL = 30.0
_api_failures_last_report = 0.0


def _api_failure_kind(record: logging.LogRecord) -> str | None:
    """SDK のログの記録から、失敗した試行の種類 (429 / 5xx / ほかの状態コード / timeout / connection) を返す。"""
    if record.msg == "Encountered httpx.HTTPStatusError":
        err = record.exc_info[1] if record.exc_info else None
        code = getattr(getattr(err, "response", None), "status_code", None)
        if code is None:
            return "http"
        return "5xx" if code >= 500 else str(code)
    if record.msg == "Encountered httpx.TimeoutException":
        return "timeout"
    if record.msg == "Encountered Exception":
        return "connection"
    return None


def _format_api_failures(counts: Counter) -> str:
    return ", ".join(f"{kind} ×{n}" for kind, n in counts.most_common())


class _APIFailureCounter(logging.Handler):
    """SDK の失敗した試行を _API_FAILURES に数え、失敗が続くときは累計をときどき画面に出す。"""

    def emit(self, record: logging.LogRecord) -> None:
        global _api_failures_last_report
        kind = _api_failure_kind(record)
        if kind is None:
            return
        now = time.monotonic()
        with _API_FAILURES_LOCK:
            _API_FAILURES[kind] += 1
            report = now - _api_failures_last_report >= _API_FAILURES_REPORT_INTERVAL
            if report:
                _api_failures_last_report = now
                text = _format_api_failures(_API_FAILURES)
        if report:
            print(f"[API] 失敗した試行の累計 (再試行したものを含む): {text}", flush=True)


def _install_api_failure_counter() -> None:
    """SDK のロガーに失敗の数え役を付ける (__main__ から一度だけ呼ぶ)。

    数えるのに DEBUG の記録が要るのでロガーの水準を DEBUG にする。ほかのハンドラは付けないので、
    記録が画面に出ることはない (ルートにハンドラが無ければ、WARNING 未満は Python の既定で捨てられる)。
    """
    logger = logging.getLogger("openai._base_client")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(_APIFailureCounter(level=logging.DEBUG))


def get_json_response_from_gpt(msg, model, system_message):
    """GPTモデルからJSON形式のレスポンスを取得する。

    レートリミット時には指数バックオフで自動リトライし、API が使えなくなったら実験全体を止める (_create_completion)。
    単一メッセージの問い合わせに使用する。
    EVAL_REASONING_EFFORT でエージェント評価の推論量を、EVAL_TEMPERATURE で温度を制御する (None なら渡さない)。
    画像つきの事例では、msg 中の画像の目印の直後に画像を差し込む (_attach_images)。

    Args:
        msg (str): ユーザーメッセージ。
        model (str): 使用するGPTモデル名。
        system_message (str): システムメッセージ。

    Returns:
        dict: パース済みのJSONディクショナリ。
    """
    sampling = {} if EVAL_TEMPERATURE is None else {"temperature": EVAL_TEMPERATURE}
    request = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": msg if _attach_images is None else _attach_images(msg)},
        ],
        reasoning_effort=EVAL_REASONING_EFFORT,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        response_format={"type": "json_object"},
        **sampling,
    )
    response = _create_completion_resending_blocked(_count_eval_blocked_retry, **request)
    content = response.choices[0].message.content
    assert content is not None
    json_dict = json.loads(content)
    assert json_dict is not None
    return json_dict


@backoff.on_exception(backoff.expo, json.JSONDecodeError, max_tries=10)
def get_json_response_from_gpt_reflect(msg_list, model):
    """GPTモデルからリフレクション用のJSONレスポンスを取得する。

    複数メッセージの会話履歴 (msg_list) を渡して、リフレクションや
    デバッグのための多ターン対話に使用する。
    レートリミット時には指数バックオフで自動リトライし、API が使えなくなったら実験全体を止める (_create_completion)。
    安全フィルタに拒否されたら、同じ依頼のまま BLOCKED_RETRIES 回まで送り直す。
    応答が META_MAX_COMPLETION_TOKENS で打ち切られると壊れたJSONが返るため、
    JSONDecodeError も同じくリトライ対象に含める。
    META_REASONING_EFFORT でメタLLMの推論量を制御する。

    Args:
        msg_list (list[dict]): メッセージ履歴のリスト (role/contentの辞書) 。
        model (str): 使用するGPTモデル名。

    Returns:
        dict: パース済みのJSONディクショナリ。
    """
    response = _create_completion_resending_blocked(
        lambda: print("[メタLLM] 安全フィルタに拒否されたので、同じ依頼を送り直します", flush=True),
        model=model,
        messages=msg_list,
        reasoning_effort=META_REASONING_EFFORT,
        max_completion_tokens=META_MAX_COMPLETION_TOKENS,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    assert content is not None
    json_dict = json.loads(content)
    assert json_dict is not None
    return json_dict


class LLMAgentBase:
    """LLMエージェントの基底クラス。

    プロンプトの構築、GPTへの問い合わせ、応答のパースを担当する。

    Attributes:
        output_fields (list): LLMに出力させるフィールド名のリスト (例: ['thinking', 'answer']) 。
        agent_name (str): エージェントの名前。
        role (str): LLMに与える役割の説明。
        model (str): 使用するGPTモデル名。
        id (str): エージェントインスタンスの一意識別子。
    """

    def __init__(
        self,
        output_fields: list,
        agent_name: str,
        role="helpful assistant",
        model=None,
    ) -> None:
        """LLMエージェントを初期化する。

        Args:
            output_fields (list): LLMに出力させるフィールド名のリスト。
            agent_name (str): エージェントの名前。
            role (str): LLMに与える役割の説明。
            model (str | None): 使用するGPTモデル名。None の場合は EVAL_MODEL を使用。
        """
        self.output_fields = output_fields
        self.agent_name = agent_name
        self.role = role
        self.model = model if model is not None else EVAL_MODEL
        # 各インスタンスに一意のIDを付与
        self.id = random_id()

    def generate_prompt(self, input_infos, instruction) -> tuple[str, str]:
        """LLMに送るプロンプトを構築する。

        入力情報 (Infoオブジェクトのリスト) と指示文から、
        システムプロンプトとユーザープロンプトを生成する。
        answerフィールドにはtrue/falseのみを返す旨の指示が付加される。

        Args:
            input_infos (list): 入力情報のInfoオブジェクトのリスト。
            instruction (str): タスクの指示文。

        Returns:
            tuple: (システムプロンプト, ユーザープロンプト)
        """
        # システムプロンプトの構築 (役割 + 出力フォーマット指定)
        output_fields_and_description = {key: _field_description(key) for key in self.output_fields}
        system_prompt = (
            ROLE_DESC(self.role) + "\n\n" + FORMAT_INST(output_fields_and_description)
        )

        # 入力情報をMarkdown形式のテキストに変換
        input_infos_text = ""
        for input_info in input_infos:
            if isinstance(input_info, Info):
                field_name, author, content, iteration_idx = input_info
            else:
                continue
            if author == self.__repr__():
                author += " (yourself)"
            if field_name == "task":
                input_infos_text += f"# Your Task:\n{content}\n\n"
            elif iteration_idx != -1:
                input_infos_text += (
                    f"### {field_name} #{iteration_idx + 1} by {author}:\n{content}\n\n"
                )
            else:
                input_infos_text += f"### {field_name} by {author}:\n{content}\n\n"

        # 入力情報テキストと指示文を結合して最終プロンプトを生成
        prompt = input_infos_text + instruction
        return system_prompt, prompt

    def query(self, input_infos: list, instruction, iteration_idx=-1) -> list[Info]:
        """入力情報と指示文を基にLLMに問い合わせ、結果をInfoリストとして返す。

        プロンプトを構築してGPTに問い合わせ、JSONレスポンスをパースして
        Infoオブジェクトのリストに変換する。エラー時は不足フィールドの補完を試みる。

        Args:
            input_infos (list): 入力情報のInfoオブジェクトのリスト。
            instruction (str): タスクの指示文。
            iteration_idx (int): イテレーション番号 (-1は番号なし) 。

        Returns:
            list[Info]: 出力情報のInfoオブジェクトのリスト。
        """
        system_prompt, prompt = self.generate_prompt(input_infos, instruction)
        response_json: dict = {}
        with _LLM_STATS_LOCK:
            _LLM_STATS["calls"] += 1
        try:
            response_json = get_json_response_from_gpt(
                prompt, self.model, system_prompt
            )
            assert len(response_json) == len(
                self.output_fields
            ), "not returning enough fields"
        except Exception as e:
            kind = _llm_failure_kind(e)
            with _LLM_STATS_LOCK:
                _LLM_STATS["failed"] += 1
                _LLM_STATS["failure_kinds"][kind] = _LLM_STATS["failure_kinds"].get(kind, 0) + 1
            if PRINT_LLM_DEBUG:
                print(f"[LLMAgent DEBUG] exception in query: {type(e).__name__}: {e}")
                print(f"[LLMAgent DEBUG] response_json at exception: {response_json}")
            if "maximum context length" in str(e) and SEARCHING_MODE:
                raise AssertionError(
                    "The context is too long. Please try to design the agent to have shorter context."
                )
            # 不足フィールドを空文字で補完し、余分なフィールドを削除する
            for key in self.output_fields:
                if not key in response_json and len(response_json) < len(
                    self.output_fields
                ):
                    response_json[key] = ""
            for key in copy.deepcopy(list(response_json.keys())):
                if (
                    len(response_json) > len(self.output_fields)
                    and not key in self.output_fields
                ):
                    del response_json[key]
        output_infos = []
        for key, value in response_json.items():
            info = Info(key, self.__repr__(), value, iteration_idx)
            output_infos.append(info)
        return output_infos

    def __repr__(self):
        return f"{self.agent_name} {self.id}"

    def __call__(self, input_infos: list, instruction, iteration_idx=-1):
        return self.query(input_infos, instruction, iteration_idx=iteration_idx)


def _field_description(key: str) -> str:
    """LLMAgentBase の出力欄の説明。名前に "answer" を含む欄には回答形式の指示を付ける。
    """
    if "answer" in key:
        return f"Your {key}. {ANSWER_FORMAT}"
    return f"Your {key}."


class HumanExpert:
    """人間エキスパートへの問い合わせインターフェース。

    forward からは ask_human(taskInfo) として呼び出され、その事例に対する人間1人の判断 (bool。
    多クラスのドメインではクラス名) を返す。何を返すかは --human_source で決まり、oracle なら gold そのもの、real なら予約した
    アノテータの実票、sim なら模倣器の回答になる。**oracle 以外では正解とは限らない。**
    呼び出すたびにスレッドセーフなカウンタ (_HUMAN_CALL_COUNT) を加算する (human_rate の算出に使う)。

    回答は evaluate_forward_fn 内のローカルなマッピングを、ask のクロージャ経由でのみ参照する。
    回答表も問い合わせ回数もインスタンスの属性としては持たないので、forward 側から
    ask_human._lookup(...) のように回答を直接引いたり、回数を書き換えたりはできない
    (クロージャの中身に触る __closure__ はカンニング対策の禁止識別子)。外部情報を得る唯一の経路が
    この (カウントされる) 呼び出し。

    同じ事例への n 回目の呼び出しは n 人目の回答者の答えを返す (--max_asks 回まで)。上限を超えた
    呼び出しは、上限1なら同じ答えを返して回数にも加算し、上限2以上なら
    回数に加算せず HumanQueryLimitExceeded を投げる。
    """

    def __init__(self, lookup_fn, max_asks: int = 1, asked: dict | None = None) -> None:
        # lookup_fn: task -> (事例キー, 予約順の回答リスト)
        # asked: 事例キー -> 呼び出し回数。評価側が事例ごとの回数を読むために渡す (forward からは見えない)
        if asked is None:
            asked = {}

        def ask(taskInfo) -> bool | str:
            global _HUMAN_CALL_COUNT
            key, answers = lookup_fn(taskInfo)
            with _HUMAN_CALL_LOCK:
                n = asked.get(key, 0)
                # 上限2以上で上限を超えた呼び出しは答えを返さないので数えない
                if n < max_asks or max_asks == 1:
                    _HUMAN_CALL_COUNT += 1
                    asked[key] = n + 1
            if n >= max_asks:
                if max_asks > 1:
                    raise HumanQueryLimitExceeded(
                        f"ask_human may be called at most {max_asks} times for the same item"
                    )
                n = max_asks - 1
            answer = answers[n]
            return answer if isinstance(answer, str) else bool(answer)

        self.ask = ask

    def __call__(self, taskInfo) -> bool | str:
        return self.ask(taskInfo)


class AgentSystem:
    """タスク (ドメインは --dataset で決まる) を解くエージェントシステム。

    forward()メソッドは探索中に動的に差し替えられる。
    """

    def forward(self, _taskInfo: Info) -> Info | str:
        raise NotImplementedError


def search(args):
    """エージェントアーキテクチャの探索を実行する。

    初期アーカイブの評価後、LLMを使って新しいエージェントの提案・リフレクション・
    評価を繰り返し、進化的にアーカイブを拡張していく。
    結果は各世代ごとにJSONファイルに保存される。

    n_generation < max_gen の場合は探索をスキップする (test評価のみが目的のケース) 。
    fitness が欠けているエントリがある場合は先に評価し、同じ実行内でそのまま生成フェーズに進む。

    Args:
        args: コマンドライン引数 (モデル名、世代数、保存先など) 。
    """
    file_path = os.path.join(args.save_dir, f"{args.expr_name}.json")
    if os.path.exists(file_path):
        with open(file_path, "r") as json_file:
            full_archive = json.load(json_file)
    else:
        full_archive = []
    prev_meta, archive = _extract_run_meta(full_archive)

    # 一度でも評価済みのエントリがあれば、比較不能になる設定変更を拒否する
    if any("fitness" in e for e in archive):
        _check_locked_options(prev_meta, args)

    # ターゲット baseline の決定 ('all' は人間ソースごとの全baseline、'hitl' は HITL ネイティブの hitl_baseline_keys())
    # ドメインは --dataset から一意に決まる (アダプタの DOMAIN 属性)
    adapter = get_adapter(args.dataset)
    baselines = get_baselines(adapter.DOMAIN, args.human_source, args.max_asks or 1, args.score_type)
    target_keys = _resolve_baseline_keys(args.baselines, args.human_source, args.max_asks or 1)
    target_names = {baselines[k]["name"] for k in target_keys if k in baselines}

    # 1世代以上生成済みの場合、新しいbaselineを対象に追加することを拒否する (対象の縮小は許容)
    has_generation = any(isinstance(e.get("generation"), int) for e in archive)
    _check_baseline_target_additions(prev_meta, target_names, has_generation, baselines)

    run_meta = _build_run_meta(args, prev_meta)

    def _save(body: list) -> None:
        _save_archive(file_path, [run_meta] + body)

    # 他に書き込みが発生しない場合でも、今回の実行コマンド/オプションを必ず記録する
    _save(archive)

    if archive:
        # 評価前保存で中断された未完成エントリ (fitness無し生成エージェント) を再評価して完了させる
        if (
            isinstance(archive[-1].get("generation"), int)
            and "fitness" not in archive[-1]
        ):
            incomplete = archive[-1]
            print(
                f"Resuming evaluation of incomplete entry for generation {incomplete['generation']}"
            )
            result = None
            try:
                result = evaluate_forward_fn(args, incomplete["code"], "val")
            except Exception as e:
                print(f"Re-evaluation failed: {e}")
            # 要求未達の弱いエージェントも (負スコアで) 残す。壊れたエージェントのみ破棄する。
            if result is not None and result[0] and not _is_broken_val(result):
                _record_val_metrics(archive[-1], result, args)
            else:
                archive.pop()
            _save(archive)
        if archive and isinstance(archive[-1].get("generation"), int):
            start = archive[-1]["generation"]
        else:
            start = 0
    else:
        start = 0

    # 不足している baseline を先頭に挿入 (start 計算後なので生成エージェントの位置に影響しない)
    existing_names = {e.get("name") for e in archive}
    missing_baselines = [
        copy.deepcopy(baselines[k])
        for k in target_keys
        if k in baselines and baselines[k]["name"] not in existing_names
    ]
    archive = missing_baselines + archive

    # 不足 baseline を追加した場合はファイルに反映する
    if missing_baselines:
        _save(archive)

    # 現在の最大世代番号が n_generation を超えていれば探索をスキップ
    gen_nums = [
        e["generation"] for e in archive if isinstance(e.get("generation"), int)
    ]
    max_gen = max(gen_nums) if gen_nums else 0
    if max_gen > args.n_generation:
        return

    # ターゲット baseline に fitness が欠けていれば評価する (評価後、同じ実行内でそのまま生成フェーズに移る)
    for solution in archive:
        if "fitness" in solution:
            continue
        if solution.get("name") not in target_names:
            continue

        solution["generation"] = "initial"
        print(f"============Initial Archive: {solution['name']}=================")

        # 評価前にアーカイブを書き出し (クラッシュ時にどのエージェントを評価中か確認可能)
        _save(archive)

        try:
            result = evaluate_forward_fn(args, solution["code"], "val")
        except Exception as e:
            print("During evaluating initial archive:")
            print(e)
            continue

        _record_val_metrics(solution, result, args)

        _save(archive)

    # 新しいエージェントを生成する
    for n in range(start, args.n_generation):
        print(f"============Generation {n + 1}=================")
        # メタプロンプトを構築して新しいエージェントを提案させる
        system_prompt, prompt = get_prompt(
            archive,
            EVAL_MODEL,
            EVAL_REASONING_EFFORT,
            MAX_COMPLETION_TOKENS,
            args.requirement_level,
            adapter.EXAMPLE_QUESTION,
            adapter.EXAMPLE_ANSWER,
            args.human_source,
            adapter.DOMAIN,
            args.score_type,
            args.max_asks,
            ask_cost=args.ask_cost,
            eval_temperature=args.eval_temperature,
        )
        msg_list = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            next_solution = get_json_response_from_gpt_reflect(msg_list, args.model)

            # 2回のリフレクションで設計を洗練させる
            Reflexion_prompt_1, Reflexion_prompt_2 = get_reflexion_prompt(
                archive[-1] if n > 0 else None
            )
            # Reflexion 1
            msg_list.append({"role": "assistant", "content": str(next_solution)})
            msg_list.append({"role": "user", "content": Reflexion_prompt_1})
            next_solution = get_json_response_from_gpt_reflect(msg_list, args.model)
            # Reflexion 2
            msg_list.append({"role": "assistant", "content": str(next_solution)})
            msg_list.append({"role": "user", "content": Reflexion_prompt_2})
            next_solution = get_json_response_from_gpt_reflect(msg_list, args.model)
        except Exception as e:
            print("During LLM generate new solution:")
            print(e)
            continue

        # 評価前にアーカイブに追加して書き出し (クラッシュ時にどのコードを評価中か確認可能)
        next_solution["generation"] = n + 1
        archive.append(next_solution)
        _save(archive)

        # 提案されたエージェントの評価 (失敗時はデバッグを試みる)
        result = None
        for _ in range(args.debug_max):
            try:
                if args.cheat_guard:
                    _check_cheat_guard(archive[-1]["code"])
                result = evaluate_forward_fn(args, archive[-1]["code"], "val")
                if _is_broken_val(result) and SEARCHING_MODE:
                    # このエラー文はデバッグループでメタLLM に渡る。判定に使う指標に合わせた文にする
                    if args.human_source == "none":
                        raise Exception("All 0 F1" if _is_binary() else "All 0 accuracy")
                    if not _is_binary():
                        raise Exception("No correct predictions and no human calls (likely broken agent)")
                    if args.score_type == "linear":
                        raise Exception(
                            "No correct True predictions and no human calls (likely broken agent)"
                        )
                    raise Exception(
                        "All 0 F1 with no human calls (likely broken agent)"
                    )
                break
            except Exception as e:
                result = None
                print("During evaluation:")
                print(e)
                msg_list.append({"role": "assistant", "content": str(archive[-1])})
                msg_list.append(
                    {
                        "role": "user",
                        "content": f"Error during evaluation:\n{e}\nCarefully consider where you went wrong in your latest implementation. Using insights from previous attempts, try to debug the current code to implement the same thought. Repeat your previous thought in 'thought', and put your thinking for debugging in 'debug_thought'",
                    }
                )
                try:
                    next_solution = get_json_response_from_gpt_reflect(
                        msg_list, args.model
                    )
                    next_solution["generation"] = n + 1
                    archive[-1] = next_solution
                    _save(archive)
                except Exception as e:
                    print("During LLM generate new solution:")
                    print(e)
                    continue
                continue

        if result is None or not result[0]:
            # 評価が全て失敗した場合はアーカイブから除去して保存
            archive.pop()
            _save(archive)
            continue

        # 適応度・スコア・人間呼び出し率を算出し、不要なフィールドを除去して最終保存
        _record_val_metrics(archive[-1], result, args)

        _save(archive)

    # 生成に失敗した世代 (メタLLM の応答が使えない、デバッグしても評価できない) はエージェントが加わらないまま進むので、
    # 世代数とエージェント数が食い違ったら知らせる
    n_generated = sum(isinstance(e.get("generation"), int) and "fitness" in e for e in archive)
    if n_generated < args.n_generation:
        print(f"[注意] {args.n_generation} 世代のうち、エージェントが加わったのは {n_generated} 世代です。")


def evaluate(args):
    """探索済みアーカイブの全エージェントを最終評価する。

    評価先は --test_split / --test_human_source で決まる。既定は test 分割 (＝データ汎化の確認) で、
    人間ソースは sim で探索したときだけ real、それ以外は探索と同じ。sim で探索して `--test_split val`
    とすれば「探索と同一データのまま人間ノードだけを実物に差し替える」比較になる (sim-to-real ギャップ)。

    test_fitness が未設定のエントリのみ評価し、結果を同一ファイルに上書き保存する。
    ターゲット外の baseline エージェントはスキップする。

    Args:
        args: コマンドライン引数。
    """
    file_path = os.path.join(args.save_dir, f"{args.expr_name}.json")
    with open(file_path, "r") as json_file:
        full_archive = json.load(json_file)
    prev_meta, archive = _extract_run_meta(full_archive)
    run_meta = _build_run_meta(args, prev_meta)

    def _save(body: list) -> None:
        _save_archive(file_path, [run_meta] + body)

    # 他に書き込みが発生しない場合でも、今回の実行コマンド/オプションを必ず記録する
    _save(archive)

    baselines = get_baselines(
        get_adapter(args.dataset).DOMAIN, args.human_source, args.max_asks or 1, args.score_type
    )
    all_baseline_names = {v["name"] for v in baselines.values()}
    target_keys = _resolve_baseline_keys(args.baselines, args.human_source, args.max_asks or 1)
    target_names = {baselines[k]["name"] for k in target_keys if k in baselines}

    for sol in archive:
        if "test_fitness" in sol:
            continue
        if "fitness" not in sol:
            continue
        if (
            sol.get("name") in all_baseline_names
            and sol.get("name") not in target_names
        ):
            continue
        print(f"current_gen: {sol['generation']}, name: {sol.get('name', '?')}")
        try:
            result = evaluate_forward_fn(
                args, sol["code"], args.test_split, args.test_human_source, final=True
            )
        except Exception as e:
            print(e)
            continue
        for key, value in _metrics(result, args).items():
            sol[f"test_{key}"] = value

        _save(archive)


def evaluate_forward_fn(args, forward_str, split="val", human_source=None, final=False):
    """エージェントのforward関数を動的に定義し、--dataset のデータセットで評価する。

    文字列として渡されたforward関数をexecで動的に定義し、
    AgentSystemにセットして、マルチスレッドで判定タスク群を評価する。
    split="val" では検証データ、split="test" ではテストデータを使用する。

    Args:
        args: コマンドライン引数 (データサイズ、ワーカー数など) 。
        forward_str (str): forward()関数のソースコード文字列。
        split (str): 使用するデータ分割 ("val" または "test")。
        human_source (str | None): ask_human が返す回答のソース。None なら args.human_source。
            test 評価だけ別ソースにする (val=sim で探索し test=real で検証する) ために使う。
        final (bool): 最終評価 (evaluate) か。True なら --test_size、False なら --val_size で
            先頭N件に絞る (--test_split val でも最終評価は --test_size に従う)。

    Returns:
        tuple: (label_pairs, human_count, num_instances, ask_counts, llm_stats)
            label_pairs (list[tuple]): 各問題の (y_true: bool, y_pred: bool) ペア。
            human_count (int): この評価で ask_human が呼ばれた総回数。
            num_instances (int): 評価したタスクインスタンス数 (n_repeat 適用後)。
            ask_counts (list[int]): label_pairs と同じ並びの、事例ごとの ask_human 呼び出し回数
                (合計は human_count に一致する。人間なしでは全て 0)。
            llm_stats (dict): {"calls": 評価LLM の呼び出し回数, "failed": 応答を読み取れず空欄で補った回数}。
    """
    global SEARCHING_MODE, _HUMAN_CALL_COUNT, ask_human, REQUIREMENT_LEVEL, MAX_ASKS, ASK_COST, _attach_images
    # 最終評価は split によらず探索外として扱う (--test_split val でも test と同じく、
    # 入力長超過の事例を空の回答で埋めて評価を続ける。1件のエラーで test_fitness が丸ごと欠けないように)
    SEARCHING_MODE = not final
    # この評価の人間呼び出しカウンタと評価LLM の呼び出しの集計をリセット (executor.map 完了まで誰も加算しない)
    _HUMAN_CALL_COUNT = 0
    with _LLM_STATS_LOCK:
        _LLM_STATS.update(calls=0, failed=0, failure_kinds={}, blocked_retries=0)
    with _API_FAILURES_LOCK:
        api_failures_before = _API_FAILURES.copy()

    # forward関数を動的に定義してAgentSystemにセット
    # modified from https://github.com/luchris429/DiscoPOP/blob/main/scripts/launch_evo.py
    namespace = {}
    exec(forward_str, globals(), namespace)
    names = list(namespace.keys())
    if len(names) != 1:
        raise AssertionError(f"{len(names)} things in namespace. Please only provide 1")
    func = namespace[names[0]]
    if not callable(func):
        raise AssertionError(f"{func} is not callable")
    setattr(AgentSystem, "forward", func)

    # split・データセットに応じてデータを読み込む (アダプタ経由)
    examples = _evaluated_examples(split, args, final) * args.n_repeat

    questions = [example["inputs"] for example in examples]
    answers = [example["targets"] for example in examples]  # list[bool] (多クラスのドメインではクラス名)
    # 画像つきの事例は、評価LLM を呼ぶときにテキスト中の目印の直後へ画像を差し込む。
    # 目印 -> 画像のパスの対応はクロージャの中にだけ持つ (パスにはクラスがわかるファイル名が入る)
    image_paths = {m: path for e in examples for m, path in e.get("images", {}).items()}
    _attach_images = make_attacher(image_paths) if image_paths else None
    # 読み取れなかった答え・上限超過・エラーのときの既定の予測。二値は負例、
    # 多クラスは None (どのクラスとも一致しないので不正解)
    default_prediction = False if _is_binary() else None

    print(f"problem length: {len(examples)}")
    max_workers = min(len(examples), args.max_workers) if args.multiprocessing else 1

    # 各問題をInfoオブジェクトに変換してタスクキューを作成
    task_queue = []
    for q in questions:
        taskInfo = Info("task", "User", q, -1)
        task_queue.append(taskInfo)

    # 人間ノードの回答は --human_source で切り替える。採点に使う answers (= gold) とは別物で、
    # human_source が oracle のときだけ両者が一致する。
    source = human_source or args.human_source
    max_asks = args.max_asks or 1
    if source == "none":
        # 人間なしは回答テーブルを持たない。ask_human も置かない (下) ので、このマップは参照されない
        human_answers = [None] * len(examples)
    else:
        if any(example["human"][source] is None for example in examples):
            raise SystemExit(
                f"human_source {source} の回答テーブルがデータセット "
                f"{args.dataset!r} の split={split!r} に存在しません。"
                "DATA.md の手順で生成してください。"
            )
        # 回答は予約順のリストに揃える (oracle の上限は _resolve_max_asks が検査済み)
        human_answers = [_answer_list(e["human"][source], source, max_asks) for e in examples]
    if source != "none" and any(len(a) < max_asks for a in human_answers):
        raise SystemExit(
            f"--max_asks {max_asks} に対し、human_source {source} の回答が足りない事例があります "
            f"(dataset={args.dataset!r}, split={split!r})。"
        )

    # 人間の回答への参照は ask_human (カウントされる) 経由のクロージャのみに限定する。
    # タスクInfoのオブジェクト識別子をキーにすることで、整形文字列が衝突するコメント
    # (異なるコメントが同一テキストに整形される場合) でも一意に回答を引ける。
    # content による照合はフォールバック (エージェントが元のtaskInfoを渡さなかった場合の保険、最初の一致を採用)。
    # 事例のキー (examples 上の位置) は同じ事例への問い合わせ回数の集計にも使う。
    # これらのマップはモジュールグローバルにしない (forward からの直接読み取り=カンニングを防ぐ)。
    id_to_human = {id(t): i for i, t in enumerate(task_queue)}
    content_to_human: dict = {}
    for i, q in enumerate(questions):
        content_to_human.setdefault(q, i)

    def _lookup_human(task):
        if isinstance(task, Info):
            i = id_to_human.get(id(task))
            if i is None:
                i = content_to_human[task.content]
        else:
            i = content_to_human[task]
        return i, human_answers[i]

    # forward から参照される人間オラクル・要求水準・問い合わせ上限を評価ごとに差し替える
    # (人間なしでは ask_human も要求水準も持たない)
    asked: dict = {}
    ask_human = None if source == "none" else HumanExpert(_lookup_human, max_asks, asked)
    REQUIREMENT_LEVEL = args.requirement_level
    ASK_COST = args.ask_cost
    MAX_ASKS = max_asks

    agent = AgentSystem()

    # 上限超過の例外をエージェントが捕まえ損ねた事例は、評価全体を止めずにその事例だけ
    # 既定の予測 (二値では負例、多クラスでは不正解) で埋める。他の例外は評価を止める。
    over_limit = object()

    def _forward(task):
        try:
            return agent.forward(task)
        except HumanQueryLimitExceeded:
            return over_limit

    # マルチスレッドで全タスクを並列評価
    label_pairs = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(executor.map(_forward, task_queue), total=len(task_queue)))
    # 生成エージェントのコードが APIUnavailableError まで握りつぶしていても、壊れた評価を記録させない
    if _API_ABORT.is_set():
        raise APIUnavailableError(_API_ABORT_REASON[0])
    n_over_limit = sum(r is over_limit for r in results)
    if n_over_limit:
        print(f"HumanQueryLimitExceeded を捕まえ損ねた事例: {n_over_limit} 件 (既定の予測で採点)")

    # 各結果を正解ラベルと比較して (y_true, y_pred) ペアを構築
    if PRINT_LLM_DEBUG:
        for i, r in enumerate(results[:3]):
            raw = r.content if isinstance(r, Info) else r
            print(f"[DEBUG] sample[{i}] raw={raw!r}  true_label={answers[i]}")

    for q_idx, res in enumerate(results):
        if res is over_limit:
            label_pairs.append((answers[q_idx], default_prediction))
            continue
        try:
            if isinstance(res, Info):
                extracted_answer = res.content
            else:
                extracted_answer = res
            if LABELS is None:
                predicted = parse_bool_prediction(extracted_answer)
            else:
                predicted = parse_label_prediction(extracted_answer, LABELS)
            correct_label = answers[q_idx]
        except Exception:
            # エラー時はデフォルトの負例として記録
            label_pairs.append((answers[q_idx], default_prediction))
            continue
        label_pairs.append((correct_label, predicted))

    # 全スレッド join 済みなのでカウンタのスナップショットはレースしない
    human_count = _HUMAN_CALL_COUNT
    num_instances = len(examples)
    h_rate = human_rate(human_count, num_instances, max_asks)
    accuracy = sum(t == p for t, p in label_pairs) / len(label_pairs) if label_pairs else 0.0
    if args.score_type == "linear":
        # linear は F1 を使わないので、採点と同じ accuracy・human_rate・score を出す
        print(
            f"accuracy: {accuracy:.4f}  human_rate: {h_rate:.4f}  "
            f"score: {accuracy - args.ask_cost * h_rate:.4f}"
        )
    elif not _is_binary():
        # 多クラスの人間なしは accuracy で採点する
        print(f"accuracy: {accuracy:.4f}")
    else:
        print(f"F1 (raw): {compute_f1(label_pairs):.4f}  human_rate: {h_rate:.4f}")
    ask_counts = [asked.get(i, 0) for i in range(num_instances)]
    with _LLM_STATS_LOCK:
        llm_stats = copy.deepcopy(_LLM_STATS)
    if llm_stats["blocked_retries"]:
        print(f"安全フィルタの拒否で送り直した回数: {llm_stats['blocked_retries']} 回")
    if llm_stats["failed"]:
        kinds = ", ".join(f"{k} ×{n}" for k, n in sorted(llm_stats["failure_kinds"].items(), key=lambda kv: -kv[1]))
        print(
            f"評価LLM の応答を読み取れず空欄で補った呼び出し: {llm_stats['failed']} / {llm_stats['calls']} 回 ({kinds})"
        )
    # この評価の間の API の失敗した試行 (再試行したもの。並列に動く他の呼び出しの分も含む)
    with _API_FAILURES_LOCK:
        api_failures = _API_FAILURES - api_failures_before
    if api_failures:
        print(f"[API] この評価の間に失敗した試行 (再試行したもの): {_format_api_failures(api_failures)}")
    return label_pairs, human_count, num_instances, ask_counts, llm_stats


def _resolve_args(args, parser: argparse.ArgumentParser) -> None:
    """コマンドライン引数の組み合わせを検査し、未指定の値を実値に解決する (args をその場で書き換える)。

    結果ファイルの options (= vars(args)) には解決後の値が記録されるので、search() より前に呼ぶこと。
    データセットを読む検査 (人間ソースの回答テーブル・問い合わせ上限) もここで行い、LLM を呼び始める前に落とす。

    Raises:
        SystemExit: 組み合わせが不正な場合 (parser.error か、データセットに照らして応えられない場合)。
    """
    # 未指定なら、模倣器 (sim) で探索したときは実際の人間 (real)、それ以外は探索と同じソースで最終評価を行う。
    # 結果ファイルの options にも、ここで解決した値が記録される。
    if args.test_human_source is None:
        args.test_human_source = "real" if args.human_source == "sim" else args.human_source

    # 人間なし (none) は探索と最終評価の両方で揃っていなければならない
    # (HITL で探索したエージェントは ask_human を呼ぶし、人間なしで探索したものは呼ばない)。
    # 要求水準とカンニング対策は HITL の目的関数に属するので、none では持たない。
    if args.sim_table is not None and "sim" not in (args.human_source, args.test_human_source):
        parser.error("--sim_table は --human_source か --test_human_source が sim のときだけ指定できます")
    if (args.human_source == "none") != (args.test_human_source == "none"):
        parser.error(
            "--human_source none と --test_human_source none は組み合わせてのみ使えます "
            f"(--human_source {args.human_source}, --test_human_source {args.test_human_source})"
        )
    # 多クラスのドメインは accuracy でしか採点できない。人間を使うなら linear だけで、正例率での換算は使えない
    domain = get_domain(get_adapter(args.dataset).DOMAIN)
    if domain.LABELS is not None:
        if args.human_source != "none" and args.score_type != "linear":
            parser.error(
                f"--dataset {args.dataset} は答えが true / false でないので、人間を使うなら --score_type linear だけです"
            )
        args.prevalence_weighting = False
    if args.human_source == "none":
        if args.requirement_level is not None:
            parser.error("--human_source none では --requirement_level を指定できません")
        if args.score_type is not None:
            parser.error("--human_source none では --score_type を指定できません")
        if args.max_asks is not None:
            parser.error("--human_source none では --max_asks を指定できません")
        if args.ask_cost is not None:
            parser.error("--human_source none では --ask_cost を指定できません")
        args.cheat_guard = False
    elif args.score_type == "linear":
        # 要求水準を持たない採点
        if args.requirement_level is not None:
            parser.error("--score_type linear では --requirement_level を指定できません")
        if args.ask_cost is None:
            parser.error("--score_type linear には --ask_cost が必要です")
        if args.human_source == "oracle":
            if args.test_human_source != "oracle":
                parser.error("--score_type linear で --human_source oracle なら、最終評価も oracle にしてください")
            if args.max_asks not in (None, 1):
                parser.error("--score_type linear で --human_source oracle なら、--max_asks は 1 だけです")
            args.max_asks = 1
        elif args.test_human_source == "oracle":
            parser.error("--score_type linear で間違えうる人間を使うなら、最終評価に oracle は使えません")
        # linear 用の baseline の説明があるかは、問い合わせ上限を解決した後に確かめる (_resolve_max_asks の後)。
        # accuracy をそのまま使い、正例率では換算しない
        args.prevalence_weighting = False
    else:
        if args.ask_cost is not None:
            parser.error("--ask_cost は --score_type linear のときだけ指定できます")
        if args.requirement_level is None:
            args.requirement_level = 0.90
        if args.score_type is None:
            args.score_type = "expected_joint"

    # 保存先はドメイン別に分ける (_adhitlas/results/<domain>/)。--human_source と同様、
    # ここで実値に解決してから options に記録する。
    if args.save_dir is None:
        args.save_dir = f"_adhitlas/results/{get_adapter(args.dataset).DOMAIN}/"

    # 人間ソースのテーブルが揃っているかを、LLM を呼び始める前に確認する
    _check_human_source_available(args)
    # 問い合わせ上限も、結果ファイルに記録する前 (search() 内) に実値へ解決する
    _resolve_max_asks(args)
    # linear 用の baseline の説明が無い組み合わせ (adhitlas_prompt.linear_thoughts が空) では使えない
    if args.score_type == "linear":
        domain = get_adapter(args.dataset).DOMAIN
        if not linear_thoughts(get_domain(domain), args.human_source, args.max_asks):
            raise SystemExit(
                f"--score_type linear は --dataset {args.dataset} (ドメイン {domain}) の "
                f"--human_source {args.human_source}・--max_asks {args.max_asks} では使えません "
                "(このドメインにはこの組み合わせの linear 用の baseline の説明がありません)"
            )


if __name__ == "__main__":
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n_repeat",
        type=_positive_int,
        default=1,
        help="各サンプルを何回繰り返し評価するか (デフォルト: 1)",
    )
    parser.add_argument(
        "--val_size",
        type=_positive_int,
        default=None,
        help=(
            "探索中のval評価に使うサンプル数の上限 (先頭からN件、デフォルト: 全件)。"
            "APIコスト削減用。test評価には影響しない。"
            "他オプションと異なりロック対象外で、2回目以降の実行から変更できる"
            "(変更後に新規評価されるエントリのみ反映され、既存のfitnessは再評価しない)"
        ),
    )
    parser.add_argument(
        "--test_size",
        type=_positive_int,
        default=None,
        help=(
            "最終評価 (test_fitness) に使うサンプル数の上限 (先頭からN件、デフォルト: 全件)。"
            "--test_split val のときも最終評価はこちらに従う。"
            "--val_size と同じくロック対象外で、既存の test_fitness は再評価しない"
        ),
    )
    parser.add_argument(
        "--no_multiprocessing",
        dest="multiprocessing",
        action="store_false",
        default=True,
        help="マルチスレッドでの並列評価を無効にする",
    )
    parser.add_argument(
        "--max_workers",
        type=_positive_int,
        default=48,
        help="並列評価の最大スレッド数 (デフォルト: 48)",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help=(
            "結果JSONファイルの保存ディレクトリ "
            "(デフォルト: _adhitlas/results/<ドメイン>/。ドメインは --dataset から決まる)"
        ),
    )
    parser.add_argument(
        "--expr_name",
        type=str,
        default="adhitlas",
        help="実験名。結果ファイル名は {expr_name}.json になる (デフォルト: adhitlas)",
    )
    parser.add_argument(
        "--n_generation",
        type=_nonnegative_int,
        default=15,
        help="生成するエージェントの世代数上限。0 を指定するとbaseline評価のみ行う (デフォルト: 15)",
    )
    parser.add_argument(
        "--debug_max",
        type=_positive_int,
        default=3,
        help="評価失敗時にメタLLMへデバッグ依頼する最大回数 (デフォルト: 3)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5.4-mini",
        help="新しいエージェントを生成するメタLLMのモデル名 (デフォルト: gpt-5.4-mini)",
    )
    parser.add_argument(
        "--eval_model",
        type=str,
        default="gpt-5-nano",
        help="エージェントのforward関数内で使用するLLMのモデル名 (デフォルト: gpt-5-nano)",
    )
    parser.add_argument(
        "--meta_reasoning_effort",
        type=str,
        default="none",
        help="メタLLM (エージェント生成) の推論量: none/low/medium/high (デフォルト: none)",
    )
    parser.add_argument(
        "--eval_reasoning_effort",
        type=str,
        default="minimal",
        help="評価LLM (forward関数内) の推論量: minimal/low/medium/high (デフォルト: minimal)",
    )
    parser.add_argument(
        "--eval_temperature",
        type=float,
        default=None,
        help=(
            "評価LLM (forward関数内) の温度 (デフォルト: 指定なし = API に渡さず、API の既定値 1.0)。\n"
            "  指定するとすべての評価LLM の呼び出しに渡し、メタプロンプトのモデルの制約の文にも書き添える。\n"
            "  生成エージェントからは変えられない。メタLLM の温度には影響しない"
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="LLMの生の入出力をデバッグ表示する (デフォルト: 無効)",
    )
    parser.add_argument(
        "--no_test_eval",
        dest="test_eval",
        action="store_false",
        default=True,
        help="テストデータでの評価 (test_fitness の算出) を無効にする",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="jigsaw-l3o",
        choices=available_datasets(),
        help="使用するデータセット名 (デフォルト: jigsaw-l3o)。_adhitlas/datasets/ のアダプタに対応",
    )
    parser.add_argument(
        "--human_source",
        type=str,
        default="oracle",
        choices=("oracle", "real", "sim", "none"),
        help=(
            "ask_human が何を返すか (デフォルト: oracle)。採点用の gold は常に不変で、\n"
            "  人間ノードの回答だけが切り替わる。\n"
            "  oracle: gold そのもの (完全オラクル。配線チェック用)\n"
            "  real  : 予約した回答者の実際の答え (不完全な人間)\n"
            "  sim   : 模倣器の回答 (simulators/build.py が生成したテーブル。--sim_table で選ぶ)\n"
            "  none  : 人間なし (Meta Agent Search)。F1 (多クラスのデータセットでは accuracy) を最大化する。\n"
            "          --requirement_level は指定できず、cheat_guard は無効になる"
        ),
    )
    parser.add_argument(
        "--test_human_source",
        type=str,
        default=None,
        choices=("oracle", "real", "sim", "none"),
        help=(
            "最終評価 (test_fitness) での人間ソース\n"
            "  (デフォルト: real。--human_source が oracle なら oracle、none なら none)。\n"
            "  模倣器 (sim) は探索用で、最終評価は実際の人間で行う想定 (sim で探索すれば sim-to-real の比較になる)。\n"
            "  none は --human_source none と組み合わせるときだけ使える (片方だけ none はエラー)。"
        ),
    )
    parser.add_argument(
        "--sim_table",
        type=str,
        default=None,
        help=(
            "sim が読む模倣テーブルの名前 (デフォルト: 指定なし = sim_val_data.csv)。\n"
            "  NAME を指定すると dataset/<dataset>/sim_val_data_NAME.csv を読む (模倣器の比較用)。\n"
            "  --human_source / --test_human_source のどちらかが sim のときだけ指定できる。"
        ),
    )
    parser.add_argument(
        "--test_split",
        type=str,
        default="test",
        choices=("val", "test"),
        help=(
            "最終評価に使うデータ分割 (デフォルト: test)。\n"
            "  test: 別データでの汎化を見る\n"
            "  val : 探索と同一データのまま人間ノードだけ差し替える (--test_human_source と併用)"
        ),
    )
    parser.add_argument(
        "--requirement_level",
        type=_unit_float,
        default=None,
        help=(
            "要求水準: forwardが満たすべきF1中央値の下限 (デフォルト: 0.90。--human_source none と\n"
            "  --score_type linear では指定不可)。\n"
            "  これを満たす範囲で human_rate (人間呼び出し率) の最小化を目指す。1実行=1水準。\n"
            "  純LLMのF1より高く設定すると探索が非自明になる。"
        ),
    )
    parser.add_argument(
        "--max_asks",
        type=_positive_int,
        default=None,
        help=(
            "1事例あたり人間に問い合わせられる上限 (デフォルト: 人間ソースが用意している回答者数。\n"
            "  jigsaw-l3o / jigsaw-l3o-4k は 3、imagenet16h は 1。--human_source none では指定不可)。\n"
            "  n 回目の呼び出しは n 人目の回答者の答えを返す。上限を超えると、1 なら同じ答えを返し、\n"
            "  2 以上なら HumanQueryLimitExceeded を投げる (1 なら回数に加算し、2 以上なら加算しない)。\n"
            "  human_rate は 呼び出し総数 / (max_asks × 事例数)。"
        ),
    )
    parser.add_argument(
        "--score_type",
        choices=["expected_joint", "expected", "step", "linear"],
        default=None,
        help=(
            "score の定義 (デフォルト: expected_joint。--human_source none では指定不可)。\n"
            "  expected_joint: expected の human_rate も標本ごとに求めたもの (F1 と human_rate を同じ標本で\n"
            "    再標本化し、乱数シードを固定する)。fitness 文字列には F1 の CI を出さない。\n"
            "  expected: ブートストラップ標本ごとに step の式を当てはめた平均 (F1 のばらつきを考慮。\n"
            "    human_rate は全体の値で固定)。\n"
            "  step: F1中央値 >= 要求水準なら 1 - human_rate、未達なら F1中央値 - 要求水準。\n"
            "  linear: accuracy - c × human_rate (c は --ask_cost)。要求水準を持たず、正例率で換算しない。\n"
            "    --max_asks 1 のときだけ使える。"
        ),
    )
    parser.add_argument(
        "--ask_cost",
        type=_unit_float,
        default=None,
        help=(
            "--score_type linear の c: 人間に1回聞く費用を、正解何件分とみなすか (必須。linear 以外では指定不可)。"
        ),
    )
    parser.add_argument(
        "--no_cheat_guard",
        dest="cheat_guard",
        action="store_false",
        default=True,
        help="生成コードの禁止識別子チェック (カンニング対策のソフトな静的ガード) を無効にする",
    )
    parser.add_argument(
        "--no_prevalence_weighting",
        dest="prevalence_weighting",
        action="store_false",
        default=True,
        help=(
            "正例率での換算を無効にする。\n"
            "  既定では val / test を balanced (正例・負例同数) で評価し、F1・human_rate・score を\n"
            "  データセットの正例率 π (アダプタの POSITIVE_RATE) の比率に換算して採点する。\n"
            "  --score_type linear では、指定しなくても無効になる (accuracy をそのまま使う)。"
        ),
    )
    parser.add_argument(
        "--baselines",
        type=str,
        default="all",
        help=(
            "使用するbaseline agentをカンマ区切りで指定、または 'all'/'hitl' でセットを選択 (デフォルト: all)\n"
            "  'hitl': HITLネイティブ4種 (always_ask, never_ask, confidence_defer, verify_defer)。\n"
            "    2回以上聞けるなら always_ask_majority, confidence_defer_majority を加えた6種\n"
            "  'all': 'hitl' + 元のADAS baseline 5種 (sc, reflexion, debate, qd, role)\n"
            "  --human_source none では 'hitl' と HITL 専用キーは使えず、'all' は\n"
            "    cot, sc, reflexion, debate, qd, role の6種 (cot は none 専用)\n"
            "  空文字列 '' を指定すると対象なし (実行設定だけ保存したい場合などに使う)\n"
            "  未知のキーを指定するとエラー終了する (タイプミス検出)\n"
            "  例1 (基準ベンチマーク) : --baselines never_ask,always_ask --n_generation 0 --no_test_eval\n"
            "  例2 (HITLのみで本実行) : --baselines hitl --requirement_level 0.90 --n_generation 15\n"
            "  例3 (全baselineで本実行) : --baselines all --requirement_level 0.90 --n_generation 15"
        ),
    )

    args = parser.parse_args()
    _resolve_args(args, parser)

    # グローバル変数に反映 (exec() 経由の生成エージェントコードから args にアクセスできないため)
    PRINT_LLM_DEBUG = args.debug
    EVAL_MODEL = args.eval_model
    EVAL_REASONING_EFFORT = args.eval_reasoning_effort
    EVAL_TEMPERATURE = args.eval_temperature
    _install_api_failure_counter()
    META_REASONING_EFFORT = args.meta_reasoning_effort
    # ドメインは --dataset から一意に決まるので、独立したオプションにはしない。
    # 結果ファイルの options (= vars(args)) にも入れない (dataset から再導出できる派生値のため)
    _domain = get_domain(get_adapter(args.dataset).DOMAIN)
    ANSWER_FORMAT = _domain.ANSWER_FORMAT
    LABELS = _domain.LABELS

    try:
        # search
        search(args)

        # evaluate
        if args.test_eval:
            evaluate(args)
    except APIUnavailableError as e:
        # 結果ファイルは各エージェントの評価前に書き出しているので、壊れた評価値は記録されていない。
        # クレジットの追加などで API が使えるようになったら、同じコマンドで評価中だったところから再開できる
        print(f"\n[中止] API が使えなくなったため実験を止めました: {e}", file=sys.stderr)
        print("[中止] API が使えるようになったら、同じコマンドで再開できます。", file=sys.stderr)
        sys.exit(2)
