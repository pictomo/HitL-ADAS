# 有害コンテンツ判定 (Toxicity Classification) ドメインの語彙と文言。
#
# adhitlas_prompt.py のテンプレートと search.py は、ドメイン固有の文字列をすべてこのモジュール
# 経由で受け取る。新しいドメインを足すときは同じインターフェースを満たすモジュールを作り、
# domains/__init__.py の _REGISTRY に登録し、snippets/<SNIPPETS>/ にコード断片を置く。
#
# 初期アーカイブのエージェントの説明 (thought) は、ADAS (https://github.com/ShengranHu/ADAS) の文言をもとに変更したもの

# メタプロンプト冒頭のタスク名と一行説明。
# 「... performing well on the **{TASK_NAME}** task: {TASK_DESCRIPTION}」の形で埋め込まれる。
TASK_NAME = "Toxicity Classification"
TASK_DESCRIPTION = (
    "given a single online comment, determine whether it is toxic — rude, disrespectful, or otherwise likely to make someone leave the discussion."
)

# 語彙。人間ノードの説明文 ([HUMAN_*]) とメタプロンプト本体の中で、ドメインによって
# 語が変わるだけの箇所に使う。角括弧で区切られるので [ITEM] と [ITEMS] が衝突しない。
VOCAB = {
    # 人間の答えの型の書き方。[ANSWER_TYPE_DOC] は値の中で [POS_LABEL] / [NEG_LABEL] を使うので、その2語より前に置く
    "[ANSWER_TYPE]": "a Python bool",
    "[ANSWER_TYPE_DOC]": "a Python bool, True=[POS_LABEL] / False=[NEG_LABEL]",
    "[ANSWER_PLAIN]": "a plain Python bool",
    "[ANSWER_NAME]": "bool",
    "[ANSWER_VALUES]": "True/False",
    # 人間なし (--human_source none) の fitness の指標の呼び名
    "[METRIC]": "F1 score",
    "[ITEM]": "comment",  # 1事例の呼び名 (単数)
    "[ITEMS]": "comments",  # 同 (複数)
    "[TOPIC]": "toxicity",  # 何についての判断かを表す語
    "[POS_LABEL]": "toxic",  # 正例の呼び名
    "[NEG_LABEL]": "non-toxic",  # 負例の呼び名
}

# 評価LLM に回答形式を指示する一文。
# search.py が LLMAgentBase の instruction 末尾に付ける実物と、snippets/*/utility_code.py が
# メタLLM に見せる説明の [ANSWER_FORMAT] の両方に使う。両者は必ず同一でなければならない。
ANSWER_FORMAT = (
    "Return ONLY true (toxic) or false (non-toxic). DO NOT return anything other than true or false."
)

# 評価LLM の答えのクラス名。None なら二値 (true / false) で、答えは parse_bool_prediction で読む。
LABELS = None

# snippets/ 配下のサブディレクトリ名。
SNIPPETS = "toxic"

# 初期アーカイブの各 baseline の thought (メタLLM に提示される設計意図)。
# キーは adhitlas_prompt._BASELINE_SPECS と一致していること。
THOUGHTS = {
    # 人間なし (--human_source none) 専用
    "cot": (
        "By encouraging the LLM to think step by step rather than directly outputting an answer, chain-of-thought reasoning enables systematic analysis of a comment's wording, target, and intent. This practice improves the model's ability to handle subtle cases such as sarcasm or heated but acceptable disagreement and provides insight into its decision-making process."
    ),
    "always_ask": (
        "Upper bound on accuracy and on human dependence: defer every comment to the human expert. F1 is ~1.0 so the requirement is always met, but human_rate is 1.0, giving score 1 - 1.0 = 0.0 (the worst score among requirement-meeting agents). This anchors what is achievable and what to improve away from."
    ),
    "never_ask": (
        "Lower bound on human dependence: never consult the human expert; pure LLM chain-of-thought decides every comment. human_rate is 0, so score is 1.0 if the LLM alone reaches the requirement, else F1 - requirement (negative). This shows how far the LLM gets unaided."
    ),
    "confidence_defer": (
        "Selective prediction: the LLM produces a decision plus a self-reported confidence; only low-confidence comments are deferred to the human expert. This trades a small human_rate for the F1 needed to meet the requirement, instead of deferring everything."
    ),
    "verify_defer": (
        "Learning-to-defer via verification: an initial chain-of-thought answer is checked by a critic agent. Only when the critic is not confident the decision is correct do we defer that comment to the human expert. Disagreement/uncertainty is used as the deferral signal rather than a self-reported confidence."
    ),
    "sc": (
        "While an LLM can arrive at the correct toxicity decision, its reasoning may vary. By repeatedly asking the same question independently, we can generate different reasoning paths. We then combine multiple answers from these Chain-of-Thought (CoT) agents to produce a more accurate final decision through majority voting."
    ),
    "reflexion": (
        "To enhance its performance, an LLM can iteratively improve its toxicity decision based on feedback. A critic agent reviews the decision and highlights potentially overlooked textual cues such as sarcasm or implied insults. The model then refines its reasoning and provides a more accurate decision."
    ),
    "debate": (
        "By letting different LLMs with domain-specific roles debate the toxicity decision, we can leverage diverse perspectives. A content moderation specialist focuses on insults and harassment, a community guidelines expert on whether the comment would drive someone out of the discussion, and a linguistic context analyst on tone, sarcasm, and implied meaning."
    ),
    "qd": (
        "Similar to Quality-Diversity methods, generating multiple diverse analyses of a comment can help catch different toxicity signals. Each iteration is prompted to approach the comment differently, and a final decision agent aggregates the diverse analyses."
    ),
    "role": (
        "Similar to expert prompting, we use a routing agent to dynamically select the most appropriate specialist for the comment. Different kinds of comments may require different expertise to identify subtle toxicity, such as sarcasm, coded language, or heated but acceptable disagreement."
    ),
}

# 人間に複数回聞けるとき (--max_asks >= 2) に THOUGHTS を上書き・追加する分。
# always_ask の THOUGHTS は1回しか聞けない完全オラクル前提 (F1≈1.0, human_rate=1.0) なので、
# 実態 (回答者1人の F1, human_rate=1/MAX_ASKS) に合う版に差し替える。
THOUGHTS_MULTI = {
    "always_ask": (
        "Single-annotator reference: ask ONE annotator about every comment and return that judgement unchanged. With MAX_ASKS annotators available this uses human_rate = 1/MAX_ASKS, and its F1 is exactly that of a single fallible annotator, far from 1.0. This anchors how good one human is on their own."
    ),
    "always_ask_majority": (
        "Upper bound on human dependence: ask all MAX_ASKS annotators about every comment and return their majority vote. human_rate is 1.0, giving score 0 when the requirement is met (the worst among requirement-meeting agents), and its F1 is that of the annotators' majority. This shows what the human panel achieves alone and what to improve away from."
    ),
    "confidence_defer_majority": (
        "Selective prediction with a human panel: the LLM produces a decision plus a self-reported confidence. Confident comments keep the LLM decision; for low-confidence comments, annotators are asked one at a time until a majority is reached (two agreeing answers settle it, a split calls the next annotator). Human calls are spent only where the LLM is unsure, and only as many as needed."
    ),
}

# oracle で2回以上聞けるとき (--max_asks >= 2) に THOUGHTS を上書き・追加する分。
# 人間は完全オラクルなので、何回聞いても同じ正解が返る。
THOUGHTS_MULTI_ORACLE = {
    "always_ask": (
        "Upper bound on accuracy: defer every comment to the human expert, once. The expert is a perfect oracle, so F1 is 1.0 and the requirement is always met, with human_rate = 1/MAX_ASKS. This anchors what is achievable and what to improve away from."
    ),
    "always_ask_majority": (
        "Wasteful reference: ask the human expert MAX_ASKS times about every comment and take the majority. Because the expert is a perfect oracle, every answer is the same correct decision, so F1 is 1.0 but human_rate is 1.0 (score 0): repeated calls about the same comment add nothing."
    ),
    "confidence_defer_majority": (
        "Selective prediction with repeated consultation: confident comments keep the LLM decision; for low-confidence comments, the human expert is asked one call at a time until a majority is reached. With a perfect oracle the first two answers always agree, so this spends two calls where one would do."
    ),
}

# score_type linear (要求水準なし。oracle・1回のときだけ) で THOUGHTS を上書きする分。
# F1 と要求水準を前提にした3つだけを、score = accuracy - ASK_COST * human_rate に合わせて書き換える
# (前半の「何をする baseline か」は THOUGHTS のまま)。
THOUGHTS_LINEAR = {
    "always_ask": (
        "Upper bound on accuracy and on human dependence: defer every comment to the human expert. Accuracy is 1.0 but human_rate is 1.0, so score = 1 - ASK_COST. This anchors what is achievable and what to improve away from."
    ),
    "never_ask": (
        "Lower bound on human dependence: never consult the human expert; pure LLM chain-of-thought decides every comment. human_rate is 0, so score equals the LLM's accuracy. This shows how far the LLM gets unaided."
    ),
    "confidence_defer": (
        "Selective prediction: the LLM produces a decision plus a self-reported confidence; only low-confidence comments are deferred to the human expert. This spends human calls only where the LLM is likely to be wrong, instead of deferring everything."
    ),
}

# score_type linear で間違えうる人間に1回だけ聞けるとき (real / sim、--max_asks 1) に
# THOUGHTS を上書きする分。有害コンテンツ判定ではこの組み合わせに対応しないので空
# (空のまま linear を指定すると adhitlas_prompt.get_baselines と search.py の起動時の検査が落とす)。
THOUGHTS_LINEAR_FALLIBLE: dict[str, str] = {}
