"""実験2の図 (模倣器ごとの、探索中の score と実人間での score の散布図) の座標を、結果ファイルから出す。

使い方 (リポジトリルートから): python scripts/RQ2_figure.py [確認用の SVG の出力先]
- 確認用の SVG を書き出し、論文の図に使った座標を標準出力に出す。数分かかる。
- y = x の線に乗るほど、探索中の評価 (val) が実人間での評価 (test) と同じ値になっている (一致相関係数 CCC が高い)。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from RQ2_numbers import RUNS, ccc, entries  # noqa: E402
from svg import C_INK, C_MUTED, Axes, circle, line, rect, svg, text  # noqa: E402

C_GEN = "#2a78d6"  # 生成したエージェント
C_BASE = "#9a998f"  # 出発点（人手の設計）
LO, HI = -0.15, 1.0
TICKS = [0.0, 0.25, 0.5, 0.75, 1.0]


def panel(x, y, size, label, es):
    ax = Axes(x, y, size, size, (LO, HI), (LO, HI))
    v = [e[2] for e in es]
    t = [e[3] for e in es]
    best = max(es, key=lambda e: e[2])
    b = [text(x, y - 30, label, 13, C_INK, weight="500")]
    b.append(text(x, y - 12, f"CCC {ccc(v, t):.2f}　val の最良の test の score {best[3]:.3f}", 11, C_MUTED))
    fmt = lambda v: f"{v:g}"
    b += ax.frame(TICKS, TICKS, fmt, fmt, "val の score（探索に使った人間）", "test の score（実人間）")
    b.append(line(ax.px(LO), ax.py(LO), ax.px(HI), ax.py(HI), C_MUTED, 1.2, "4 3"))
    for e in es:
        px, py = ax.px(min(max(e[2], LO), HI)), ax.py(min(max(e[3], LO), HI))
        if e[0] == "initial":
            b.append(rect(px - 4, py - 4, 8, 8, C_BASE, 1))
        else:
            b.append(circle(px, py, 4.5, C_GEN))
    px, py = ax.px(best[2]), ax.py(best[3])
    b.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="none" stroke="{C_INK}" stroke-width="1.5"/>')
    return b


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "RQ2_scatter.svg"
    size, gap, cols = 230, 90, 3
    left, top = 80, 120
    rows = (len(RUNS) + cols - 1) // cols
    W = left + cols * size + (cols - 1) * gap + 40
    H = top + rows * (size + 110) + 20
    b = [
        text(left, 30, "模倣器の上の評価（val）と、実人間での評価（test）の score", 15, C_INK, weight="500"),
        text(left, 52, "破線 = y = x（模倣器の上の評価が、そのまま実人間での評価になる線）。点が線の下にあるほど、模倣器の上で楽観的に見えていた", 11),
        text(left, 70, "● 生成したエージェント（15個）　■ 出発点（人手の設計、6個）　○ val で最良のエージェント（選ばれたもの）", 11),
    ]
    for i, (label, name, re2000) in enumerate(RUNS):
        r, c = divmod(i, cols)
        x = left + c * (size + gap)
        y = top + r * (size + 110)
        b += panel(x, y, size, label, entries(name, re2000))
    with open(out, "w") as f:
        f.write(svg(W, H, b))
    print(f"確認用の図: {out}\n")

    # 図の座標（val, test）。val の最良は最後に別に出す
    for label, name, re2000 in RUNS:
        es = entries(name, re2000)
        best = max(es, key=lambda e: e[2])
        pts = lambda xs: " ".join(f"({e[2]:.3f},{e[3]:.3f})" for e in xs)
        print(f"% {label}  CCC {ccc([e[2] for e in es], [e[3] for e in es]):.2f}")
        print("% 生成15個\n" + pts([e for e in es if e[0] != "initial"]))
        print("% 出発点6個\n" + pts([e for e in es if e[0] == "initial"]))
        print("% val の最良\n" + pts([best]))


if __name__ == "__main__":
    main()
