# 画像つきの事例 (--dataset imagenet16h) を評価LLM に渡すための補助。
#
# 事例のテキスト (inputs) には画像そのものではなく、事例ごとに一意な目印 (例: "<image:0427>") だけを書く。
# 評価LLM を呼ぶとき (search.get_json_response_from_gpt) に、ユーザーメッセージ中の目印の直後へ画像を差し込む。
# こうすると、生成エージェントがどの部品に taskInfo を渡しても (別の Info に目印が書き写されても) 画像が届き、
# 1回の呼び出しの中で同じ画像を何度も送ることもない。
#
# 目印の番号は、データセットアダプタが事例に振った意味のない番号 (並びを乱数で混ぜた位置) で、
# 画像のファイル名 (クラスがわかる WordNet の ID を含む) やノイズの段階は、LLM に渡る文字列に一切入れない。

import base64
import mimetypes
import re
from functools import lru_cache

# 目印の形。番号は4桁 (データセットの1分割は1000件)
_MARKER = "<image:{:04d}>"
_MARKER_RE = re.compile(r"<image:\d+>")


def image_marker(number: int) -> str:
    """事例の番号から、テキストに書く画像の目印を返す (例: 427 -> "<image:0427>")。"""
    return _MARKER.format(number)


@lru_cache(maxsize=4096)
def _data_url(path: str) -> str:
    """画像ファイルを data URL にする (同じ画像は2回目から読み直さない)。"""
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as fh:
        return f"data:{mime};base64," + base64.b64encode(fh.read()).decode()


def make_attacher(paths: dict[str, str]):
    """目印 -> 画像ファイルのパスの対応から、メッセージに画像を差し込む関数を作る。

    返す関数は、文字列のメッセージを受け取り、既知の目印を含まなければそのまま返し、含めば
    OpenAI の chat.completions の content (テキストと画像の部品のリスト) を返す。テキストは1文字も変えず、
    各目印の最初の出現の直後にその画像を置く。対応はクロージャの中にだけ持つ (パスにはクラスがわかる
    ファイル名が入るので、生成エージェントのコードから見えるところに置かない)。

    Args:
        paths (dict[str, str]): 目印 (image_marker の戻り値) -> 画像ファイルの絶対パス。

    Returns:
        Callable[[str], str | list[dict]]: メッセージを content に変換する関数。
    """

    def attach(msg: str):
        parts: list[dict] = []
        seen: set[str] = set()
        start = 0
        for m in _MARKER_RE.finditer(msg):
            marker = m.group(0)
            if marker in seen or marker not in paths:
                continue
            seen.add(marker)
            parts.append({"type": "text", "text": msg[start : m.end()]})
            parts.append({"type": "image_url", "image_url": {"url": _data_url(paths[marker])}})
            start = m.end()
        if not parts:
            return msg
        if start < len(msg):
            parts.append({"type": "text", "text": msg[start:]})
        return parts

    return attach
