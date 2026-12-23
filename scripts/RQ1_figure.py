"""実験1の図 (有害コンテンツ判定、test 4000件。人間の使用率と F1) の座標を、結果ファイルから出す。

使い方 (リポジトリルートから): python scripts/RQ1_figure.py [確認用の SVG の出力先]
- 確認用の SVG を書き出し、論文の図に使った座標を標準出力に出す。
- 点は、実人間で探索したときの生成15個と手設計6個、人間なしの Meta Agent Search の val の最良と、人間なしの手設計の val の最良。
- F1 と人間の使用率は、データセットの正例率 π で換算した値。横の破線は要求水準 0.54。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from RQ1_numbers import REQ, _has_test, _load, toxic_cells, toxic_score  # noqa: E402
from svg import C_INK, C_REQ, Axes, circle, line, rect, svg, text  # noqa: E402

REAL = "08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54"
NONE = "08-2_l3o4k_none_gpt5.5_gpt5.4nano"
C_GEN, C_HAND, C_NONE = "#2a78d6", "#9a998f", "#eb6834"
XLIM, YLIM = (-0.04, 1.04), (0.44, 0.59)


def points(name, hand):
    """(人間の使用率, F1, エントリ名) の一覧。test を測ったものだけ。"""
    out = []
    for e in _load("toxic", name):
        if e.get("metrics") and (e["generation"] == "initial") == hand and _has_test(e):
            _, f1, h, _ = toxic_score(e["test_metrics"])
            out.append((h, f1, e["name"]))
    return out


def main():
    gen, hand = points(REAL, False), points(REAL, True)
    none_hand, none_best = [(0.0, c["f1"], c["name"]) for c in toxic_cells(NONE, True)]
    real_best = toxic_cells(REAL, False)[1]
    best = next(p for p in gen if p[2] == real_best["name"])

    # 確認用の SVG
    out = sys.argv[1] if len(sys.argv) > 1 else "RQ1_h_f1.svg"
    W, H, left, top, size_w, size_h = 760, 520, 80, 100, 600, 340
    ax = Axes(left, top, size_w, size_h, XLIM, YLIM)
    fmt = lambda v: f"{v:g}"
    b = [text(left, 30, "人間の使用率と F1（有害コメント判定、test 4000件）", 15, C_INK, weight="500"),
         text(left, 52, "● 実人間で探索（生成15個）　■ 手設計（6個）　○ 実人間で探索の val の最良", 11),
         text(left, 70, "◆ 人間なしの Meta Agent Search（val の最良）　◇ 人間なしの手設計（val の最良）", 11)]
    b += ax.frame([0, 0.25, 0.5, 0.75, 1.0], [0.44, 0.48, 0.52, 0.56], fmt, fmt, "人間の使用率 h（π 換算）", "F1（π 換算）")
    b.append(line(ax.px(XLIM[0]), ax.py(REQ), ax.px(XLIM[1]), ax.py(REQ), C_REQ, 1.2, "4 3"))
    b.append(text(ax.px(XLIM[1]) - 4, ax.py(REQ) - 6, "要求水準", 11, C_REQ, anchor="end"))
    for h, f1, _ in hand:
        b.append(rect(ax.px(h) - 4, ax.py(f1) - 4, 8, 8, C_HAND, 1))
    for h, f1, _ in gen:
        b.append(circle(ax.px(h), ax.py(f1), 4.5, C_GEN))
    for (h, f1, _), fill in ((none_best, C_NONE), (none_hand, "none")):
        x, y = ax.px(h), ax.py(f1)
        b.append(f'<polygon points="{x:.1f},{y - 7:.1f} {x + 7:.1f},{y:.1f} {x:.1f},{y + 7:.1f} {x - 7:.1f},{y:.1f}" fill="{fill}" stroke="{C_NONE}" stroke-width="1.5"/>')
    b.append(f'<circle cx="{ax.px(best[0]):.1f}" cy="{ax.py(best[1]):.1f}" r="9" fill="none" stroke="{C_INK}" stroke-width="1.5"/>')
    with open(out, "w") as f:
        f.write(svg(W, H, b))
    print(f"確認用の図: {out}\n")

    # 図の座標
    coords = lambda ps: " ".join(f"({h:.3f},{f1:.3f})" for h, f1, _ in ps)
    print("% 実人間で探索（生成15個）\n" + coords(gen))
    print("% 手設計（6個）\n" + coords(hand))
    print(f"% 人間なしの Meta Agent Search の val の最良（{none_best[2]}）\n" + coords([none_best]))
    print(f"% 人間なしの手設計の val の最良（{none_hand[2]}）\n" + coords([none_hand]))
    print(f"% 実人間で探索の val の最良（第{real_best['gen']}世代 {real_best['name']}）\n" + coords([best]))
    print(f"% 要求水準 {REQ}")


if __name__ == "__main__":
    main()
