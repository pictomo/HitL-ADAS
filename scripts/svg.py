"""図の確認用の SVG を書き出すための最小の部品 (RQ1_figure.py と RQ2_figure.py が使う)。"""

C_REQ = "#e34948"
C_INK = "#1a1a19"
C_MUTED = "#6b6a66"
C_GRID = "#e1e0d9"
FONT = "Helvetica Neue, Arial, Hiragino Sans, Yu Gothic, Noto Sans JP, sans-serif"


def _esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=11, fill=C_MUTED, anchor="start", weight="400") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}" font-family="{FONT}">{_esc(s)}</text>'
    )


def line(x1, y1, x2, y2, stroke, width=1, dash=None) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{d}/>'
    )


def rect(x, y, w, h, fill, rx=2) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"/>'


def circle(x, y, r, fill) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>'


class Axes:
    """データ座標 -> SVG 座標の線形変換と、軸・グリッドの描画をまとめた小さなヘルパ。"""

    def __init__(self, left, top, width, height, xlim, ylim):
        self.l, self.t, self.w, self.h = left, top, width, height
        self.x0, self.x1 = xlim
        self.y0, self.y1 = ylim

    def px(self, x) -> float:
        return self.l + (x - self.x0) / (self.x1 - self.x0) * self.w

    def py(self, y) -> float:
        return self.t + self.h - (y - self.y0) / (self.y1 - self.y0) * self.h

    def frame(self, xticks, yticks, xfmt, yfmt, xlabel, ylabel) -> list:
        out = []
        for v in yticks:
            y = self.py(v)
            out.append(line(self.l, y, self.l + self.w, y, C_GRID))
            out.append(text(self.l - 8, y + 4, yfmt(v), anchor="end"))
        for v in xticks:
            x = self.px(v)
            out.append(text(x, self.t + self.h + 18, xfmt(v), anchor="middle"))
        out.append(
            line(self.l, self.t + self.h, self.l + self.w, self.t + self.h, "#c3c2b7")
        )
        out.append(line(self.l, self.t, self.l, self.t + self.h, "#c3c2b7"))
        out.append(
            text(
                self.l + self.w / 2, self.t + self.h + 40, xlabel, 12, anchor="middle"
            )
        )
        cy = self.t + self.h / 2
        out.append(
            f'<g transform="rotate(-90 {self.l - 42:.1f} {cy:.1f})">'
            + text(self.l - 42, cy, ylabel, 12, anchor="middle")
            + "</g>"
        )
        return out


def svg(width, height, body) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        + "".join(body)
        + "</svg>"
    )
