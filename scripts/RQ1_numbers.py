"""実験1 (RQ1) の表の数値を、結果ファイルから出す。

使い方 (リポジトリルートから): python scripts/RQ1_numbers.py

- 条件は、人間の条件 (人間なし・オラクル・実人間) ごとに「手設計」と「探索」。
  どちらも、候補のうち val で最良のものの test の score を出す。
- 有害コンテンツ判定の score は、事例ごとの記録から採点し直す (要求水準 0.54、正例率 π で換算、乱数は固定)。
  - 1000件 (jigsaw-l3o): 人間なし 06-1、オラクル 07-2 の val で選び 07-3 の test で測る、実人間 07-1。
  - 4000件 (jigsaw-l3o-4k): 人間なし 08-2、実人間 08-1。
- ImageNet-16H の score は accuracy − c × 人間の使用率 (c はオラクル 0.55、実人間 0.24)。人間なしは accuracy。
- 同じ test の事例どうしの比較 (対応のあるブートストラップ)
  - 有害コンテンツ判定: score 自体がブートストラップの平均なので、差の区間は二重のブートストラップで出す
    (外側で test の事例を引き直し、その標本の上で score を内側のブートストラップで計算し直す)。
    事例は (正解, a の答え, a が聞いた回数, b の答え, b が聞いた回数) の 128 区分に分けて数える。
  - ImageNet-16H: score は事例ごとの (正解なら1) − c × (聞いたら1) の平均なので、その差の平均と 95% 区間。
- 伸びの切り分け: 人間に聞いた事例だけ LLM 単体 (Never-Ask / Chain-of-Thought) の答えに差し替えたものと、
  LLM 単体との差を「LLM 側の工夫」、差し替える前との差を「人間の寄与」とする。
"""
import ast
import json
import os
import sys

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "_adhitlas"))
import utils  # noqa: E402

PI = 0.229917
REQ = 0.54
K = 3
RES = os.path.join(REPO, "_adhitlas", "results")


def _m(m):
    return ast.literal_eval(m) if isinstance(m, str) else m


def _load(domain, name):
    with open(os.path.join(RES, domain, name + ".json")) as f:
        return [e for e in json.load(f) if "name" in e]


def _has_test(e):
    return isinstance(e.get("test_metrics"), (dict, str)) and e.get("test_fitness") != "SKIPPED"


# ===== 有害コメント判定 =====


def toxic_score(metrics):
    """事例ごとの記録から expected_joint の score・F1・人間の使用率を採点し直す。"""
    r = _m(metrics)["raw"]
    yt = [c == "1" for c in r["y_true"]]
    yp = [c == "1" for c in r["y_pred"]]
    asks = [int(c) for c in r["asks"]] if "asks" in r else [0] * len(yt)
    np.random.seed(0)
    _, score, h, met = utils.fitness_string(list(zip(yt, yp)), asks, REQ, "expected_joint", 1, K, PI, None, False)
    return score, met["f1"]["point"], h, len(yt)


def toxic_val_key(e, none):
    # 人間なしの探索は val の F1 で選んでいる（score は F1 について増えるので同じ選び方）
    return _m(e["metrics"])["f1"]["point"] if none else float(e["score"])


def toxic_cells(name, none, val_name=None):
    """(手設計, 探索) それぞれの val の最良を test で測った値。"""
    out = []
    for hand in (True, False):
        es = [e for e in _load("toxic", name) if (e["generation"] == "initial") == hand and e.get("metrics")]
        if val_name:  # val は別のファイル（07-2）で選ぶ
            v = {(e["generation"], e["name"]): e for e in _load("toxic", val_name)}
            best = max(es, key=lambda e: toxic_val_key(v[(e["generation"], e["name"])], none))
        else:
            best = max(es, key=lambda e: toxic_val_key(e, none))
        if not _has_test(best):
            out.append(None)
            continue
        s, f1, h, n = toxic_score(best["test_metrics"])
        out.append(dict(src=name, gen=best["generation"], name=best["name"], score=s, f1=f1, h=h, n=n, entry=best))
    return out


def _arrays(e):
    r = _m(e["test_metrics"])["raw"]
    yt = np.array([c == "1" for c in r["y_true"]])
    yp = np.array([c == "1" for c in r["y_pred"]])
    asks = np.array([int(c) for c in r["asks"]]) if "asks" in r else np.zeros(len(yt), int)
    return yt, yp, asks


def _wf1(yt, yp):
    tpr = (yt & yp).sum() / yt.sum()
    fpr = (~yt & yp).sum() / (~yt).sum()
    tp, fp, fn = PI * tpr, (1 - PI) * fpr, PI * (1 - tpr)
    return 2 * tp / (2 * tp + fp + fn)


def _toxic_utils(C, n):
    """区分ごとの件数 C（…, 128）から、a・b それぞれの効用（要求水準つき）を出す。"""
    cell = np.arange(128)
    yt, pa, aa, pb, ab = cell >> 6 & 1, cell >> 5 & 1, cell >> 3 & 3, cell >> 2 & 1, cell & 3

    def util(p, asks):
        tp, fn = C @ ((yt == 1) & (p == 1)), C @ ((yt == 1) & (p == 0))
        fp, tn = C @ ((yt == 0) & (p == 1)), C @ ((yt == 0) & (p == 0))
        tpr, fpr = tp / (tp + fn), fp / (fp + tn)
        f1 = 2 * PI * tpr / (2 * PI * tpr + (1 - PI) * fpr + PI * (1 - tpr))
        return np.where(f1 >= REQ, 1 - (C @ asks) / (K * n), f1 - REQ), f1

    return util(pa, aa), util(pb, ab)


def compare(label, a, b, n_outer=2000, n_inner=1000):
    """同じ test の事例どうしで b − a を比べる（a・b は toxic_cells のセル）。"""
    ya, pa, aa = _arrays(a["entry"])
    yb, pb, ab = _arrays(b["entry"])
    assert (ya == yb).all(), "test の事例がそろっていない"
    n = len(ya)
    counts = np.bincount(ya * 64 + pa * 32 + aa * 8 + pb * 4 + ab, minlength=128)
    rng = np.random.default_rng(0)
    # 点は表の score の差。1段: F1 の差の区間
    diff = b["score"] - a["score"]
    C = rng.multinomial(n, counts / n, size=n_outer)
    (_, fa), (_, fb) = _toxic_utils(C, n)
    flo, fhi = np.percentile(fb - fa, [2.5, 97.5])
    # 2段: 外側の標本ごとに score を計算し直した差の区間
    outer = []
    for c in C:
        (ia, _), (ib, _) = _toxic_utils(rng.multinomial(n, c / n, size=n_inner), n)
        outer.append(ib.mean() - ia.mean())
    lo, hi = np.percentile(outer, [2.5, 97.5])
    (_, f0a), (_, f0b) = _toxic_utils(counts[None], n)
    print(f"  {label}: score の差 {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]、F1 の差 {f0b[0] - f0a[0]:+.3f} [{flo:+.3f}, {fhi:+.3f}]")


# ===== ImageNet =====


def imagenet_cells(name, none):
    out = []
    for hand in (True, False):
        es = [e for e in _load("imagenet", name) if (e["generation"] == "initial") == hand and e.get("metrics")]

        def acc(m):
            r = _m(m)["raw"]
            return float(np.mean(np.array(r["y_true"]) == np.array(r["y_pred"])))

        if none:
            best = max(es, key=lambda e: acc(e["metrics"]))
            s, h = acc(best["test_metrics"]), 0.0
        else:
            best = max(es, key=lambda e: float(e["score"]))
            s, h = float(best["test_score"]), float(best["test_human_rate"])
        out.append(dict(src=name, gen=best["generation"], name=best["name"], score=s, f1=None, h=h,
                        n=len(_m(best["test_metrics"])["raw"]["y_true"]), entry=best))
    return out


def compare_imagenet(label, a, b, c, n_boot=4000):
    """同じ test の事例どうしで b − a を比べる（a・b は imagenet_cells のセル。c は人間の費用）。"""
    def util(cell):
        r = _m(cell["entry"]["test_metrics"])["raw"]
        asks = np.array([int(x) for x in r["asks"]]) if "asks" in r else np.zeros(len(r["y_true"]), int)
        return np.array(r["y_true"]), (np.array(r["y_true"]) == np.array(r["y_pred"])) - c * asks

    ya, ua = util(a)
    yb, ub = util(b)
    assert (ya == yb).all(), "test の事例がそろっていない"
    d = ub - ua
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  {label}: score の差 {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


def decompose(label, domain, name, ref_name, toxic):
    """生成したエージェント（test あり）の、LLM 側の工夫・人間の寄与・聞いた事例の割合・1件あたりの呼び出し。"""
    es = [e for e in _load(domain, name) if _has_test(e)]
    ref = next(e for e in es if e["name"] == ref_name)

    def arr(e):
        m = _m(e["test_metrics"])
        r = m["raw"]
        a = np.array([int(c) for c in r["asks"]]) if isinstance(r.get("asks"), str) else np.zeros(len(r["y_true"]), int)
        calls = (m.get("llm_calls") or {}).get("calls")
        return np.array(list(r["y_true"])), np.array(list(r["y_pred"])), a, (calls / len(a) if calls else None)

    def metric(yt, yp):
        return _wf1(yt == "1", yp == "1") if toxic else float(np.mean(yt == yp))

    yt, yr, _, _ = arr(ref)
    base = metric(yt, yr)
    llm, hum, rate, cpi = [], [], [], []
    for e in es:
        if e["generation"] == "initial":
            continue
        y, p, a, c = arr(e)
        assert (y == yt).all()
        q = p.copy()
        q[a > 0] = yr[a > 0]
        llm.append(metric(y, q) - base)
        hum.append(metric(y, p) - metric(y, q))
        rate.append(float((a > 0).mean()))
        if c:
            cpi.append(c)
    calls = f"、1件あたりの呼び出し 中央値 {np.median(cpi):.1f} / 最大 {max(cpi):.1f}" if cpi else ""
    print(f"  {label}: LLM 側の工夫 平均 {np.mean(llm):+.3f} / 最大 {max(llm):+.3f}、人間の寄与 平均 {np.mean(hum):+.3f}、"
          f"聞いた事例の割合 平均 {np.mean(rate):.2f}{calls}（生成 {len(llm)}個、基準 {ref_name} {base:.3f}）")


def show(domain, cond, cells):
    for label, c in zip(("手設計", "探索"), cells):
        if c is None:
            print(f"  {domain:8} {cond:6} {label:4}  （test なし）")
            continue
        f1 = f" F1 {c['f1']:.3f}" if c["f1"] is not None else ""
        print(f"  {domain:8} {cond:6} {label:4}  score {c['score']:+.3f}{f1} h {c['h']:.3f}  "
              f"（{c['gen']}「{c['name'][:34]}」、{c['src'][:5]}、test {c['n']}件）")


def main():
    print("RQ1 の主な表: val で最良のものの test の score（性質として F1・人間の使用率 h を添える）")
    none1 = toxic_cells("06-1_l3o_none_gpt5.5_gpt5.4nano_pw", True)
    orc1 = toxic_cells("07-3_l3o_oracle2oracle_k3_gpt5.5_gpt5.4nano_req54", False,
                       val_name="07-2_l3o_oracle2real_k3_gpt5.5_gpt5.4nano_req54")
    real1 = toxic_cells("07-1_l3o_real_k3_gpt5.5_gpt5.4nano_req54", False)
    show("有害", "人間なし", none1)
    show("有害", "オラクル", orc1)
    show("有害", "実人間", real1)
    in_none = imagenet_cells("16-1_imagenet16h_none_gpt6.1sol_gpt6luna", True)
    in_orc = imagenet_cells("16-2_imagenet16h_oracle_c55_gpt6.1sol_gpt6luna", False)
    in_real = imagenet_cells("16-3_imagenet16h_real_c24_gpt6.1sol_gpt6luna", False)
    show("ImageNet", "人間なし", in_none)
    show("ImageNet", "オラクル", in_orc)
    show("ImageNet", "実人間", in_real)

    print("\n補足: 有害コメント判定を val・test 各4000件で（人間なしと実人間の2つだけ）")
    none4 = toxic_cells("08-2_l3o4k_none_gpt5.5_gpt5.4nano", True)
    real4 = toxic_cells("08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54", False)
    show("有害4k", "人間なし", none4)
    show("有害4k", "実人間", real4)

    print("\n同じ test の事例どうしの比較（b − a）")
    compare("1000件 人間なし: 探索（Meta Agent Search） − 手設計", none1[0], none1[1])
    compare("1000件 オラクル: 探索 − 手設計", orc1[0], orc1[1])
    compare("1000件 実人間: 探索 − 手設計", real1[0], real1[1])
    compare("1000件 オラクルの探索 − 人間なしの探索（オラクルで測る）", none1[1], orc1[1])
    compare("1000件 実人間の探索 − 人間なしの探索", none1[1], real1[1])
    compare("4000件 人間なし: 探索（Meta Agent Search） − 手設計", none4[0], none4[1])
    compare("4000件 実人間: 探索 − 手設計", real4[0], real4[1])
    compare("4000件 実人間の探索 − 人間なしの探索", none4[1], real4[1])
    compare_imagenet("ImageNet 人間なし: 探索（Meta Agent Search） − 手設計", in_none[0], in_none[1], 0)
    compare_imagenet("ImageNet オラクル: 探索 − 手設計", in_orc[0], in_orc[1], 0.55)
    compare_imagenet("ImageNet 実人間: 探索 − 手設計", in_real[0], in_real[1], 0.24)
    compare_imagenet("ImageNet オラクルの探索 − 人間なしの探索（c 0.55）", in_none[1], in_orc[1], 0.55)
    compare_imagenet("ImageNet 実人間の探索 − 人間なしの探索（c 0.24）", in_none[1], in_real[1], 0.24)

    print("\n考察: 生成したエージェントの伸びの切り分け（有害は F1、ImageNet は正解率の差。test）")
    na, cot = "Never-Ask (Chain-of-Thought)", "Chain-of-Thought"
    decompose("有害1000件 人間なし（6-1）", "toxic", "06-1_l3o_none_gpt5.5_gpt5.4nano_pw", cot, True)
    decompose("有害1000件 オラクル（7-3）", "toxic", "07-3_l3o_oracle2oracle_k3_gpt5.5_gpt5.4nano_req54", na, True)
    decompose("有害1000件 実人間（7-1）", "toxic", "07-1_l3o_real_k3_gpt5.5_gpt5.4nano_req54", na, True)
    decompose("有害4000件 実人間（08-1）", "toxic", "08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54", na, True)
    decompose("ImageNet 人間なし（16-1）", "imagenet", "16-1_imagenet16h_none_gpt6.1sol_gpt6luna", cot, False)
    decompose("ImageNet オラクル（16-2）", "imagenet", "16-2_imagenet16h_oracle_c55_gpt6.1sol_gpt6luna", na, False)
    decompose("ImageNet 実人間（16-3）", "imagenet", "16-3_imagenet16h_real_c24_gpt6.1sol_gpt6luna", na, False)
    # 08-2 は生成の test が val の最良だけなので、同じ test の事例の 08-1 の Never-Ask を基準にする
    y4, p4, _ = _arrays(none4[1]["entry"])
    yn, pn, _ = _arrays(next(e for e in _load("toxic", "08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54") if e["name"] == na))
    assert (y4 == yn).all()
    print(f"  有害4000件 人間なし（08-2、val の最良だけ）: LLM 側の工夫 {_wf1(y4, p4) - _wf1(yn, pn):+.3f}（基準は 08-1 の {na}）")


if __name__ == "__main__":
    main()
