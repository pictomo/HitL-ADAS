# ノイズ画像の分類 (Noisy Image Classification) ドメインの語彙と文言。
#
# データは ImageNet-16H (--dataset imagenet16h)。ノイズで見えにくくした写真1枚を、16 クラスのどれかに分ける。
# 二値のドメイン (toxic) と違い、答えはクラス名 (LABELS のどれか) で、採点は accuracy。
# 対応するのは score_type linear (oracle・1回と、実人間・1回) と人間なし (none) だけで、
# 要求水準と F1 を前提にした文言 (step / expected / expected_joint 用) は持たない。
#
# 初期アーカイブのエージェントの説明 (thought) は、ADAS (https://github.com/ShengranHu/ADAS) の文言をもとに変更したもの

# 16 クラス (ImageNet-16H の image_category。アルファベット順)。答えはこのどれかで、それ以外は不正解として採点する
LABELS = (
    "airplane",
    "bear",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "car",
    "cat",
    "chair",
    "clock",
    "dog",
    "elephant",
    "keyboard",
    "knife",
    "oven",
    "truck",
)
_LABEL_LIST = ", ".join(LABELS)

# メタプロンプト冒頭のタスク名と一行説明。
# 「... performing well on the **{TASK_NAME}** task: {TASK_DESCRIPTION}」の形で埋め込まれる。
# ノイズの段階は伝えない (ノイズで見えにくいことがある、とだけ書く)。
TASK_NAME = "Noisy Image Classification"
TASK_DESCRIPTION = (
    "given a single photograph, which may be degraded by visual noise, decide which of 16 object categories it shows "
    f"({_LABEL_LIST})."
)

# 語彙。二値の [POS_LABEL] / [NEG_LABEL] は使わない (人間の答えの説明は [ANSWER_TYPE_DOC] が持つ)。
VOCAB = {
    # 人間の答えの型の書き方
    "[ANSWER_TYPE]": "a Python str, one of the 16 class names",
    "[ANSWER_TYPE_DOC]": "a Python str, one of the 16 class names",
    "[ANSWER_PLAIN]": "a plain Python str (one of the 16 class names)",
    "[ANSWER_NAME]": "class name",
    "[ANSWER_VALUES]": "class name",
    # 人間なし (--human_source none) の fitness の指標の呼び名
    "[METRIC]": "accuracy",
    "[ITEM]": "image",  # 1事例の呼び名 (単数)
    "[ITEMS]": "images",  # 同 (複数)
    "[TOPIC]": "classification",  # 何についての判断かを表す語
}

# 評価LLM に回答形式を指示する一文。
# search.py が LLMAgentBase の出力欄の説明に付ける実物と、snippets/imagenet/utility_code.py が
# メタLLM に見せる説明の [ANSWER_FORMAT] の両方に使う。
ANSWER_FORMAT = f"Return ONLY one of: {_LABEL_LIST}. DO NOT return anything else."

# snippets/ 配下のサブディレクトリ名。
SNIPPETS = "imagenet"

# 初期アーカイブの各 baseline の thought (メタLLM に提示される設計意図)。
# キーは adhitlas_prompt._BASELINE_SPECS と一致していること。
# HITL の4種 (always_ask / never_ask / confidence_defer / verify_defer) は、linear・oracle・1回の版をここに置く
# (このドメインの HITL は linear だけで使うため)。実人間 (間違えうる人間) の版は THOUGHTS_LINEAR_FALLIBLE が上書きする。
THOUGHTS = {
    # 人間なし (--human_source none) 専用
    "cot": (
        "By encouraging the LLM to think step by step rather than directly outputting an answer, chain-of-thought reasoning enables systematic analysis of the object's shape, parts, and context in the image. This practice improves the model's ability to recognize objects that are partly hidden by noise and provides insight into its decision-making process."
    ),
    "always_ask": (
        "Upper bound on accuracy and on human dependence: defer every image to the human expert. Accuracy is 1.0 but human_rate is 1.0, so score = 1 - ASK_COST. This anchors what is achievable and what to improve away from."
    ),
    "never_ask": (
        "Lower bound on human dependence: never consult the human expert; pure LLM chain-of-thought decides every image. human_rate is 0, so score equals the LLM's accuracy. This shows how far the LLM gets unaided."
    ),
    "confidence_defer": (
        "Selective prediction: the LLM produces a classification plus a self-reported confidence; only low-confidence images are deferred to the human expert. This spends human calls only where the LLM is likely to be wrong, instead of deferring everything."
    ),
    "verify_defer": (
        "Learning-to-defer via verification: an initial chain-of-thought answer is checked by a critic agent. Only when the critic is not confident the classification is correct do we defer that image to the human expert. Disagreement/uncertainty is used as the deferral signal rather than a self-reported confidence."
    ),
    "sc": (
        "While an LLM can arrive at the correct classification, its reasoning may vary. By repeatedly asking the same question independently, we can generate different reasoning paths. We then combine multiple answers from these Chain-of-Thought (CoT) agents to produce a more accurate final decision through majority voting."
    ),
    "reflexion": (
        "To enhance its performance, an LLM can iteratively improve its classification based on feedback. A critic agent reviews the classification and highlights potentially overlooked visual cues such as the object's outline, characteristic parts, or surrounding context. The model then refines its reasoning and provides a more accurate classification."
    ),
    "debate": (
        "By letting different LLMs with domain-specific roles debate the classification, we can leverage diverse perspectives. An object recognition specialist focuses on the object's shape and characteristic parts, an image forensics analyst on what can still be seen through the noise, and a scene context analyst on the surroundings that hint at the category."
    ),
    "qd": (
        "Similar to Quality-Diversity methods, generating multiple diverse analyses of an image can help catch different visual cues. Each iteration is prompted to approach the image differently, and a final decision agent aggregates the diverse analyses."
    ),
    "role": (
        "Similar to expert prompting, we use a routing agent to dynamically select the most appropriate specialist for the image. Different images may require different expertise, such as recognizing an object's characteristic parts, seeing through heavy noise, or reading the surrounding scene."
    ),
}

# 人間に複数回聞けるときの分。ImageNet-16H の実人間は1事例1人 (K = 1) で、oracle の linear も1回だけなので空。
THOUGHTS_MULTI: dict[str, str] = {}
THOUGHTS_MULTI_ORACLE: dict[str, str] = {}

# score_type linear・oracle・1回 で THOUGHTS を上書きする分。
# THOUGHTS の HITL の版がもともと linear・oracle 用なので、上書きするのは同じ文 (空でないことが linear 対応の印)。
THOUGHTS_LINEAR = {k: THOUGHTS[k] for k in ("always_ask", "never_ask", "confidence_defer")}

# score_type linear で間違えうる人間 (実人間1人) に1回だけ聞けるとき に THOUGHTS を上書きする分。
# 人間に聞いても当たるとは限らないことと、score の値の書き方だけを変える。
THOUGHTS_LINEAR_FALLIBLE = {
    "always_ask": (
        "Single-human reference: defer every image to the human expert and return that answer unchanged. human_rate is 1.0, so score = the human's accuracy - ASK_COST, and that accuracy is only that of one fallible human, far from 1.0. This anchors how good one human is on their own."
    ),
    "never_ask": THOUGHTS["never_ask"],
    "confidence_defer": (
        "Selective prediction: the LLM produces a classification plus a self-reported confidence; only low-confidence images are deferred to the human expert, whose answer is not always correct. This spends human calls only where the LLM is likely to be wrong, instead of deferring everything."
    ),
}
