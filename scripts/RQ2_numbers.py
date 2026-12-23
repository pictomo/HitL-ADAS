"""実験2 (RQ2) の表の数値を、結果ファイルから出す。

使い方 (リポジトリルートから): python scripts/RQ2_numbers.py   (数分かかる)

- 対象は、模倣器で探索して実人間で測った 10-1〜10-4 と、参照の実人間 → 実人間 (08-1)。
  08-1 は4000件で回したので、val・test とも先頭2000件で score を採点し直し、val の最良も2000件の val で選び直す。
- score は要求水準 0.54、正例率 π で換算。
- (1) val の最良の test の score、(2) val と test の score の一致相関係数 (CCC。初期アーカイブを含む全21個)。
- (1) の 95% 区間と、模倣器どうしの差の区間は、RQ1_numbers.py の compare と同じ二重ブートストラップ
  (test の事例を外側 2,000 回引き直し、その上で score を内側 1,000 回で計算し直す)。
"""
import ast
import itertools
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
N = 2000
RES = os.path.join(REPO, "_adhitlas", "results", "toxic")
RUNS = [
    ("Label-Conditioned Sampling", "10-1_l3o4k_sim2real_g1_k3_gpt5.5_gpt5.4nano_req54", False),
    ("Label-and-Error-Conditioned Sampling", "10-2_l3o4k_sim2real_g2_k3_gpt5.5_gpt5.4nano_req54", False),
    ("Calibrated LLM Estimation", "10-3_l3o4k_sim2real_g3p_k3_gpt5.5_gpt5.4nano_req54", False),
    ("Persona Role-Play", "10-4_l3o4k_sim2real_persona_nogold_k3_gpt5.5_gpt5.4nano_req54", False),
    ("（参照）実人間 → 実人間", "08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54", True),
]
B = 4000


def _m(m):
    return ast.literal_eval(m) if isinstance(m, str) else m


def rescore(metrics):
    """結果ファイルの事例ごとの記録から、先頭 N 件で expected_joint の score・F1・h・P を出す（乱数は固定）。"""
    r = _m(metrics)["raw"]
    yt = [c == "1" for c in r["y_true"]][:N]
    yp = [c == "1" for c in r["y_pred"]][:N]
    asks = [int(c) for c in r["asks"]][:N]
    np.random.seed(0)
    _, score, h, met = utils.fitness_string(list(zip(yt, yp)), asks, REQ, "expected_joint", 1, K, PI, None, False)
    return score, met["f1"]["point"], h, met.get("p_met")


def entries(name, rescore_2000):
    """(generation, name, val score, test score, test の F1・h・P) の一覧。"""
    d = json.load(open(os.path.join(RES, name + ".json")))[1:]
    out = []
    for e in d:
        if not e.get("metrics") or not e.get("test_metrics"):
            continue
        if rescore_2000:
            v = rescore(e["metrics"])[0]
            ts, tf1, th, tp = rescore(e["test_metrics"])
        else:
            tm = _m(e["test_metrics"])
            v, ts = float(e["score"]), float(e["test_score"])
            tf1, th, tp = tm["f1"]["point"], float(e["test_human_rate"]), tm.get("p_met")
        out.append((e["generation"], e["name"], v, ts, tf1, th, tp))
    return out


def rank(a):
    a = np.asarray(a, float)
    r = np.empty(len(a))
    r[a.argsort()] = np.arange(len(a))
    for v in np.unique(a):
        i = np.where(a == v)[0]
        r[i] = r[i].mean()
    return r


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def boot_ci(x, y, f, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if x[i].std() > 0 and y[i].std() > 0:
            vals.append(f(x[i], y[i]))
    return np.percentile(vals, [2.5, 97.5])


def test_arrays(e):
    """val の最良の test の事例ごとの (正解, 予測, 聞いた回数)。先頭 N 件。"""
    r = _m(e["test_metrics"])["raw"]
    yt = np.array([c == "1" for c in r["y_true"]])[:N]
    yp = np.array([c == "1" for c in r["y_pred"]])[:N]
    asks = np.array([int(c) for c in r["asks"]])[:N]
    return yt, yp, asks


def _util(C, n, yt, p, asks):
    """区分ごとの件数 C から score の各標本の効用（要求水準つき）を出す。"""
    tp, fn = C @ ((yt == 1) & (p == 1)), C @ ((yt == 1) & (p == 0))
    fp, tn = C @ ((yt == 0) & (p == 1)), C @ ((yt == 0) & (p == 0))
    tpr, fpr = tp / (tp + fn), fp / (fp + tn)
    f1 = 2 * PI * tpr / (2 * PI * tpr + (1 - PI) * fpr + PI * (1 - tpr))
    return np.where(f1 >= REQ, 1 - (C @ asks) / (K * n), f1 - REQ)


def nested_boot(arrs, n_outer=2000, n_inner=1000, seed=0):
    """同じ test の事例で測った複数のエージェントの score の外側標本（n_outer × エージェント数）。"""
    yt, n = arrs[0][0], len(arrs[0][0])
    key = yt.astype(int)
    for a in arrs:
        assert (a[0] == yt).all(), "test の事例がそろっていない"
        key = key * 8 + a[1] * 4 + a[2]
    uniq, inv = np.unique(key, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq))
    cols, k = [], uniq.copy()
    for _ in arrs:
        cols.append((k % 8 >> 2, k % 4))
        k = k // 8
    cols, cyt = cols[::-1], k
    rng = np.random.default_rng(seed)
    out = np.empty((n_outer, len(arrs)))
    for i, c in enumerate(rng.multinomial(n, counts / n, size=n_outer)):
        ci = rng.multinomial(n, c / n, size=n_inner)
        for j, (p, a) in enumerate(cols):
            out[i, j] = _util(ci, n, cyt, p, a).mean()
    return out


def main():
    rows = []
    for label, name, re2000 in RUNS:
        es = entries(name, re2000)
        v = [e[2] for e in es]
        t = [e[3] for e in es]
        best = max(es, key=lambda e: e[2])  # val の score が最良（同点は先）
        gen = [e for e in es if e[0] != "initial"]
        lo, hi = boot_ci(v, t, ccc)
        rows.append((label, best, gen, v, t, ccc(v, t), (lo, hi)))

    print(f"== 判断基準（全{len(rows[0][3])}個 = 出発点6 + 生成15）==")
    print("| 探索に使った人間 | (1) val の最良の test の score | (2) val と test の score の CCC [95% CI] |")
    for label, best, gen, v, t, c, (lo, hi) in rows:
        print(f"| {label} | {best[3]:.3f}（第{best[0]}世代） | {c:.2f} [{lo:.2f}, {hi:.2f}] |")

    print("\n== 内訳（val の最良の test）==")
    print("| 探索に使った人間 | F1 | 人間の使用率 | P(F1 ≥ 要求水準) |")
    for label, best, *_ in rows:
        print(f"| {label} | {best[4]:.3f} | {best[5]:.3f} | {best[6]:.2f} |")

    print("\n== 参考 ==")
    print("| 探索に使った人間 | 生成15個の test の score 平均 / 最大 | 選び損ね | ピアソン（21個）| 順位相関（21個 / 生成15個）|")
    for label, best, gen, v, t, c, _ in rows:
        gt = [e[3] for e in gen]
        regret = max(t) - best[3]
        pr = np.corrcoef(v, t)[0, 1]
        sp21 = np.corrcoef(rank(v), rank(t))[0, 1]
        sp15 = np.corrcoef(rank([e[2] for e in gen]), rank(gt))[0, 1]
        print(f"| {label} | {np.mean(gt):.3f} / {max(gt):.3f} | {regret:.3f} | {pr:.2f} | {sp21:.2f} / {sp15:.2f} |")

    print("\n== (1) の score の 95% 区間（二重ブートストラップ）==")
    arrs = []
    for label, name, re2000 in RUNS:
        best = max(entries(name, re2000), key=lambda e: e[2])
        d = json.load(open(os.path.join(RES, name + ".json")))[1:]
        arrs.append(test_arrays(next(e for e in d if (e["generation"], e["name"]) == best[:2])))
    S = nested_boot(arrs)
    for j, (label, best, *_) in enumerate(rows):
        lo, hi = np.percentile(S[:, j], [2.5, 97.5])
        print(f"| {label} | {best[3]:.3f} [{lo:.3f}, {hi:.3f}] |")
    print("差（b − a、同じ test の事例）")
    for a, b in itertools.combinations(range(len(rows)), 2):
        lo, hi = np.percentile(S[:, b] - S[:, a], [2.5, 97.5])
        print(f"  {rows[b][0]} − {rows[a][0]}: {rows[b][1][3] - rows[a][1][3]:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
