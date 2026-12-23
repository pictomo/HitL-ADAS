# エージェント探索用のプロンプト定義モジュール（ドメイン非依存のテンプレート）
# エージェント探索に使用するプロンプトテンプレート、初期アーカイブ、リフレクション用プロンプトを定義する
# データセット固有の例題は get_prompt() の引数として外部（データセットアダプタ）から注入する
# タスク固有の文言（タスク名・語彙・baseline の thought・コード断片）は domains/<domain>.py が持つ
#
# ADAS (https://github.com/ShengranHu/ADAS) のコードをもとに変更したもの

import json
import re
from pathlib import Path

from domains import get_domain

# プロンプトに埋め込むコード断片はシンタックスハイライトのため snippets/ 配下の.pyファイルとして管理する
# ドメインごとに文面が違うので snippets/<ドメインの SNIPPETS>/ に分けて置く
_SNIPPETS_DIR = Path(__file__).parent / "snippets"


def _read_snippet(subdir: str, filename: str) -> str:
    return (_SNIPPETS_DIR / subdir / filename).read_text()


# エージェント出力のフォーマット例（メタプロンプト内でLLMに提示するテンプレート）
# thought: エージェント設計の着想・全体構想・実装手順（ドメイン非依存）
# name: エージェントの名称（ドメイン非依存）
# code: forward()メソッドの実装コード（ドメイン依存。snippets/<domain>/example_forward.py）
_EXAMPLE_THOUGHT = "**Insights:**\nYour insights on what should be the next interesting agent.\n**Overall Idea:**\nyour reasoning and the overall concept behind the agent design.\n**Implementation:**\ndescribe the implementation step by step."
_EXAMPLE_NAME = "Name of your proposed agent"
# 人間なし (--human_source none) のときの code。ドメインに依存しないスタブ
_EXAMPLE_CODE_NO_HUMAN = """def forward(self, taskInfo):
    # Your code here
    return answer
"""

# ===== 初期アーカイブ: 探索の出発点となるベースラインエージェント群 =====
#
# キー -> (表示名, コード断片のファイル名)。設計意図を書いた thought はドメインごとに
# 文面が違うので domains/<domain>.py の THOUGHTS が持つ。
# どのキーを使うか (と --baselines all の展開順) は baseline_keys() が人間ソースごとに決める。
_BASELINE_SPECS = {
    # Chain-of-Thought: 人間なしモード専用。コードは never_ask と同一で、名前と thought だけが違う。
    "cot": ("Chain-of-Thought", "cot.py"),
    # Always-Ask: 全事例を人間エキスパートに委ねる。F1の上限を与えるが human_rate=1.0、score≈0.0。
    "always_ask": ("Always-Ask Human", "always_ask.py"),
    # Never-Ask: 人間に一切聞かず、純LLMのChain-of-Thoughtで毎事例を判定する。human_rate=0 のコスト下限。
    "never_ask": ("Never-Ask (Chain-of-Thought)", "cot.py"),
    # Confidence-Based Deferral: LLMが自信なしと判断した事例だけ人間に委ねる。
    "confidence_defer": ("Confidence-Based Deferral", "confidence_defer.py"),
    # Verify-Then-Defer: 初期判定を批評エージェントが検証し、批評が確信を持てない場合のみ人間に委ねる。
    "verify_defer": ("Verify-Then-Defer", "verify_defer.py"),
    # 以下2種は人間に複数回聞ける (--max_asks >= 2) ときだけ使う。
    # Always-Ask-Majority: 全事例で回答者全員に聞いて多数決をとる。human_rate=1.0 の上限。
    "always_ask_majority": ("Always-Ask Human Majority", "always_ask_majority.py"),
    # Confidence-Defer-Majority: LLMが自信なしの事例だけ、過半数が決まるまで回答者に1人ずつ聞く。
    "confidence_defer_majority": (
        "Confidence-Based Deferral with Human Majority",
        "confidence_defer_majority.py",
    ),
    # Self-Consistency with CoT: 複数のCoTエージェントを独立実行し、多数決で最終判定を決定する。
    "sc": ("Self-Consistency with Chain-of-Thought", "cot_sc.py"),
    # Self-Refine (Reflexion): 批評エージェントのフィードバックを基に反復的に判定を改善する。
    "reflexion": ("Self-Refine (Reflexion)", "reflexion.py"),
    # LLM Debate: 異なるドメイン専門家役が議論し、多角的な視点から最良の判定を導く。
    "debate": ("LLM Debate", "debate.py"),
    # Quality-Diversity: 異なるアプローチで複数の分析を生成し、最終的に集約する。
    "qd": ("Quality-Diversity", "qd.py"),
    # Dynamic Role Assignment: ルーティングエージェントが最適な専門家に動的に割り当てる。
    "role": ("Dynamic Assignment of Roles", "role_assignment.py"),
}

# LLMへのシステムプロンプト（JSON形式での応答を強制する）
system_prompt = (
    """You are a helpful assistant. Make sure to return in a WELL-FORMED JSON object."""
)

# メタプロンプト本体: エージェント探索のためのメインプロンプトテンプレート
# [ARCHIVE] にはこれまでに発見されたエージェントアーキテクチャのアーカイブが挿入される
# [EXAMPLE] には出力フォーマットの例が挿入される
# 構成:
#   1. 概要説明（タスクの説明、ユーティリティコードの参照情報）
#   2. 発見済みアーキテクチャのアーカイブ
#   3. 出力フォーマットの指示と例
#   4. よくある実装ミスの例（注意喚起）
#   5. 新しいエージェント設計のタスク指示
base = """# Overview
You are an expert machine learning researcher testing various agentic systems. Your objective is to design building blocks such as prompts and control flows within these systems to solve complex tasks. Your aim is to design an optimal agent performing well on the **[TASK_NAME]** task: [TASK_DESCRIPTION]

## An example question from the [TASK_NAME] task:

[EXAMPLE_QUESTION]

**Answer (Not Given)**: [EXAMPLE_ANSWER]

# The utility code:

```python
[UTILITY_CODE]
```
# Model Constraints
The LLMAgentBase calls use model `[EVAL_MODEL]` with `reasoning_effort="[EVAL_REASONING_EFFORT]"` and `max_completion_tokens=[MAX_COMPLETION_TOKENS]`[EVAL_TEMPERATURE]. Keep these constraints in mind:
- **Calibrate complexity to `[EVAL_MODEL]` / `[EVAL_REASONING_EFFORT]`.** A small number of focused output fields (2-3) and shorter context chains are safer for weaker models or lower reasoning effort, which risk incomplete JSON responses or shallow reasoning on long, multi-step prompts. A more capable model / higher reasoning effort can handle more output fields and longer chains.
- **Do not hardcode a model name.** Leave `model=None` to use the default.

# Discovered architecture archive
Here is the archive of the discovered architectures:

[ARCHIVE]

[NOHITL_BEGIN]
The fitness value is the median and 95% Bootstrap Confidence Interval of the **[METRIC]** on a validation set. Your GOAL is to maximize the "fitness".
[NOHITL_END]
[HITL_BEGIN]
# Human-in-the-Loop objective
[HUMAN_OBJECTIVE]

[SCORE_OBJECTIVE]

[SCORE_DEFINITION]

[HUMAN_STRATEGY]
[HITL_END]

# Output Instruction and Example:
The first key should be ("thought"), and it should capture your thought process for designing the next function. In the "thought" section, first reason about what should be the next interesting agent to try, then describe your reasoning and the overall concept behind the agent design, and finally detail the implementation steps.
The second key ("name") corresponds to the name of your next agent architecture.
Finally, the last key ("code") corresponds to the exact "forward()" function in Python code that you would like to try. You must write a COMPLETE CODE in "code": Your code will be part of the entire project, so please implement complete, reliable, reusable code snippets.

Here is an example of the output format for the next agent architecture:

[EXAMPLE]

You must use the exact function interface used above. You need to specify the instruction, input information, and the required output fields for various LLM agents to do their specific part of the architecture.
Also, it could be helpful to set the LLM's role to further control the LLM's response. Note that the LLMAgentBase() will automatically parse the output and return a list of "Infos". You can get the content by Infos.content.
DO NOT FORGET the taskInfo input to LLM if you think it is needed, otherwise LLM will not know about the task.

## WRONG Implementation examples:
Here are some mistakes you may make:

1. This is WRONG: ```
feedback, correct = critic_agent([taskInfo, thinking, answer], critic_instruction, i)
feedback_info = verifier_agent([taskInfo, Info('feedback', 'Critic Agent', thinking, 0)], verification_instruction)
```
It is wrong to use "Info('feedback', 'Critic Agent', thinking, 0)". The returned "feedback" from LLMAgentBase is already Info.

2. This is WRONG: ```
# Debugging: Log the generated answer
print('Generated Answer:', ...)
feedback_info = verifier_agent([taskInfo, Info('feedback', 'Critic Agent', thinking, 0)], verification_instruction)
if len(feedback_info) < 3:  # Check if feedback_info has enough elements
    return 'Error: Feedback info incomplete'
```
First, the len(feedback_info) will not work.
Second, you should never return an error message. You should always return the best answer you can get.
Third, you should never print anything in the code.
Lastly, again, DO NOT CREATE Info object by yourself.

3. This is WRONG: ```
all_thinking = []
all_answers = []
for agent, role in zip(agents, roles):
    outputs = agent([taskInfo], independent_reasoning_instruction.format(role=role))
    all_thinking.append(outputs[0].content)
    all_answers.append(outputs[1].content)

# Aggregate the reasoning paths and answers
aggregated_thinking = '\\n'.join(all_thinking)
aggregated_answers = '\\n'.join(all_answers)
```
You SHOULD NOT extract the content from the Info object by yourself. You should use the Info object directly. If you want to aggregate the content, you should just put those Info objects into a list and then use the list as input to the next LLM agent.

4. This is WRONG: ```
reasoning_agent = LLMAgentBase(['thinking', 'answer'], 'Reasoning Agent')
response_infos = reasoning_agent([taskInfo] + ..., reasoning_instruction)

# Extract the final answer from the response_infos
for info in response_infos:
    if info.name == 'final_answer':
        return info
# Fallback if no answer is found
return Info('answer', 'Final Decision Agent', 'No answer generated.', 0)
```
You should not extract the final answer by yourself. You SHOULD directly return the answer Info. Also, you should always return the best answer you can get.
CORRECT example: ```
reasoning_agent = LLMAgentBase(['thinking', 'answer'], 'Reasoning Agent')
thinking, answer = reasoning_agent([taskInfo] + ..., reasoning_instruction)
return answer
```

[HITL_BEGIN]
5. This is WRONG (defers everything): ```
def forward(self, taskInfo):
    return ask_human(taskInfo)
```
[HUMAN_WRONG_DEFER_ALL]

6. This is WRONG (treats the human answer as an Info): ```
human = ask_human(taskInfo)
return human.content
```
`ask_human(taskInfo)` returns [ANSWER_PLAIN], NOT an Info. Return it directly (`return ask_human(taskInfo)`) or use the [ANSWER_NAME] as a normal value.

[HUMAN_WRONG_ITEM]

[HITL_END]
# Your task
[HITL_BEGIN]
[HUMAN_GOAL]
Observe the discovered architectures carefully and think about what insights, lessons, or stepping stones can be learned from them — especially HOW they decide when to consult the human (confidence, agent disagreement, verification, routing, ...).
Be creative to think about the next interesting architecture to try. You are encouraged to draw inspiration from related LLM agent papers or academic papers on selective prediction, uncertainty estimation, and learning to defer.
[HITL_END]
[NOHITL_BEGIN]
You are deeply familiar with LLM prompting techniques and LLM agent works from the literature. Your goal is to maximize "fitness" ([METRIC]) by proposing interestingly new agents for the [TASK_NAME_LOWER] task.
Observe the discovered architectures carefully and think about what insights, lessons, or stepping stones can be learned from them.
Be creative to think about the next interesting architecture to try. You are encouraged to draw inspiration from related LLM agent papers or academic papers from other research areas.
[NOHITL_END]
Using the knowledge learned from the archive and the inspiration from academic literature to give the next interesting architecture.
THINK OUTSIDE THE BOX.
"""

# リフレクションプロンプト1: 生成されたエージェント設計を批判的に振り返るためのプロンプト
# 1. 革新性の評価 2. 実装ミスの特定 3. 改善提案を行わせる
Reflexion_prompt_1 = """"[EXAMPLE]Carefully review the proposed new architecture and reflect on the following points:"

1. **Interestingness**: Assess whether your proposed architecture is interesting or innovative compared to existing methods in the archive. If you determine that the proposed architecture is not interesting, suggest a new architecture that addresses these shortcomings.
- Make sure to check the difference between the proposed architecture and previous attempts.
- Compare the proposal and the architectures in the archive CAREFULLY, including their actual differences in the implementation.
- Decide whether the current architecture is innovative.
- USE CRITICAL THINKING!

2. **Implementation Mistakes**: Identify any mistakes you may have made in the implementation. Review the code carefully, debug any issues you find, and provide a corrected version. REMEMBER checking "## WRONG Implementation examples" in the prompt.

3. **Improvement**: Based on the proposed architecture, suggest improvements in the detailed implementation that could increase its performance or effectiveness. In this step, focus on refining and optimizing the existing implementation without altering the overall design framework, except if you want to propose a different architecture if the current is not interesting.
- Observe carefully about whether the implementation is actually doing what it is supposed to do.
- Check if there is redundant code or unnecessary steps in the implementation. Replace them with effective implementation.
- Try to avoid the implementation being too similar to the previous agent.

And then, you need to improve or revise the implementation, or implement the new proposed architecture based on the reflection.

Your response should be organized as follows:

"reflection": Provide your thoughts on the interestingness of the architecture, identify any mistakes in the implementation, and suggest improvements.

"thought": Revise your previous proposal or propose a new architecture if necessary, using the same format as the example response.

"name": Provide a name for the revised or new architecture. (Don't put words like "new" or "improved" in the name.)

"code": Provide the corrected code or an improved implementation. Make sure you actually implement your fix and improvement in this code.
"""

# リフレクションプロンプト2: 「よくある実装ミス」を参照して更にコードを修正させるプロンプト
Reflexion_prompt_2 = """Using the tips in "## WRONG Implementation examples" section, revise the code further.
Your response should be organized as follows:
Put your new reflection thinking in "reflection". Repeat the previous "thought" and "name", and update the corrected version of the code in "code".
"""


# --baselines hitl で選択される HITL ネイティブの4種。ドメインに依存しない。
DEFAULT_BASELINES = ["always_ask", "never_ask", "confidence_defer", "verify_defer"]

# 人間に複数回聞ける (--max_asks >= 2) ときだけ --baselines hitl に加わる2種
_MULTI_ASK_BASELINES = ["always_ask_majority", "confidence_defer_majority"]

# 人間に複数回聞けるときに差し替えるコード断片。always_ask.py のコメントは1回しか聞けない前提
# (human_rate=1.0) なので、K>=2 では実態 (human_rate=1/MAX_ASKS) に合う版を使う。
_MULTI_ASK_SNIPPETS = {"always_ask": "always_ask_multi.py"}

# oracle で2回以上聞けるときに差し替えるコード断片。
# 複数の回答者を前提にしたコメントを、完全オラクル (何回聞いても同じ正解) の実態に合わせる。
_MULTI_ASK_SNIPPETS_ORACLE = {
    "always_ask": "always_ask_multi_oracle.py",
    "always_ask_majority": "always_ask_majority_oracle.py",
    "confidence_defer_majority": "confidence_defer_majority_oracle.py",
}

# 元の ADAS baseline (LLMのみ)。HITL ありでは踏み石/アブレーション用、人間なしでは本体。
_ADAS_BASELINES = ["sc", "reflexion", "debate", "qd", "role"]


def hitl_baseline_keys(max_asks: int = 1) -> list:
    """--baselines hitl で選択される HITL ネイティブの baseline キーを返す。

    Args:
        max_asks (int): 1事例あたりの人間への問い合わせ上限 (--max_asks)。

    Returns:
        list: DEFAULT_BASELINES。2回以上聞けるなら複数人版の2種を加える。
    """
    return DEFAULT_BASELINES + (_MULTI_ASK_BASELINES if max_asks > 1 else [])


def baseline_keys(human_source: str, max_asks: int = 1) -> list:
    """人間ソースで使える baseline キーを --baselines all の展開順で返す。

    人間なし (none) は6種 (cot + ADAS 5種)。HITL 専用の baseline は ask_human を
    呼ぶので使えない。HITL あり (oracle / real / sim) は HITL ネイティブ4種 (2回以上聞けるなら6種)
    + ADAS 5種で、cot は never_ask とコードが同一なので含めない。ドメインには依存しない。

    Args:
        human_source (str): --human_source の値。
        max_asks (int): 1事例あたりの人間への問い合わせ上限 (--max_asks)。

    Returns:
        list: baseline キーのリスト。
    """
    head = ["cot"] if human_source == "none" else hitl_baseline_keys(max_asks)
    return head + _ADAS_BASELINES


def linear_thoughts(d, human_source: str, max_asks: int = 1) -> dict:
    """score_type linear で THOUGHTS を上書きする分を、人間ソースと問い合わせ上限から選んで返す。

    oracle なら THOUGHTS_LINEAR、間違えうる人間 (real / sim) なら THOUGHTS_LINEAR_FALLIBLE。
    複数回聞けるときは空の dict を返す。空の dict なら、そのドメインはその組み合わせの linear に対応していない。

    Args:
        d (ModuleType): ドメインモジュール (domains.get_domain の戻り値)。
        human_source (str): --human_source の値。
        max_asks (int): 1事例あたりの人間への問い合わせ上限 (--max_asks)。
    """
    if max_asks > 1:
        return {}
    return d.THOUGHTS_LINEAR if human_source == "oracle" else d.THOUGHTS_LINEAR_FALLIBLE


def get_baselines(
    domain: str, human_source: str, max_asks: int = 1, score_type: str | None = None
) -> dict:
    """指定ドメイン・人間ソースの baseline レジストリ (--baselines のキー -> エージェント定義) を返す。

    構成は _BASELINE_SPECS が持ち、thought とコード断片だけがドメインで変わる。
    2回以上聞けるときは、1回しか聞けない前提の説明を domains/<domain>.py の THOUGHTS_MULTI と
    _MULTI_ASK_SNIPPETS の版に差し替える (oracle では THOUGHTS_MULTI_ORACLE と _MULTI_ASK_SNIPPETS_ORACLE)。

    Args:
        domain (str): ドメイン名 (アダプタの DOMAIN 属性)。
        human_source (str): --human_source の値。使えるキーの集合を決める。
        max_asks (int): 1事例あたりの人間への問い合わせ上限 (--max_asks)。
        score_type (str | None): --score_type の値。linear では、F1 と要求水準を前提にした thought を
            domains/<domain>.py の linear 用の版 (linear_thoughts() が選ぶ) に差し替える。

    Returns:
        dict: baseline キー -> {"thought", "name", "code"}。baseline_keys() の順序を保つ。

    Raises:
        ValueError: その人間ソース・問い合わせ上限の linear に対応していない (linear_thoughts() が空の)
            ドメインで linear が渡された場合。
    """
    d = get_domain(domain)
    multi = max_asks > 1
    oracle = human_source == "oracle"
    if multi:
        thoughts = {**d.THOUGHTS, **(d.THOUGHTS_MULTI_ORACLE if oracle else d.THOUGHTS_MULTI)}
        snippets = _MULTI_ASK_SNIPPETS_ORACLE if oracle else _MULTI_ASK_SNIPPETS
    else:
        thoughts = d.THOUGHTS
    if score_type == "linear":
        linear = linear_thoughts(d, human_source, max_asks)
        if not linear:
            raise ValueError(
                f"domain {domain!r} は human_source {human_source!r}・max_asks {max_asks} の "
                "score_type 'linear' に未対応 (linear 用の THOUGHTS が無い)"
            )
        thoughts = {**thoughts, **linear}
    baselines = {}
    for key in baseline_keys(human_source, max_asks):
        name, filename = _BASELINE_SPECS[key]
        if multi:
            filename = snippets.get(key, filename)
        baselines[key] = {
            "thought": thoughts[key],
            "name": name,
            "code": _read_snippet(d.SNIPPETS, filename),
        }
    return baselines


def get_example(domain: str, human_source: str) -> dict:
    """メタプロンプトに提示する出力フォーマット例を返す。

    Args:
        domain (str): ドメイン名 (アダプタの DOMAIN 属性)。
        human_source (str): --human_source の値。none なら ask_human を使わないスタブを返す。

    Returns:
        dict: {"thought", "name", "code"}。HITL ありでは code だけがドメイン依存。
    """
    if human_source == "none":
        code = _EXAMPLE_CODE_NO_HUMAN
    else:
        code = _read_snippet(get_domain(domain).SNIPPETS, "example_forward.py")
    return {"thought": _EXAMPLE_THOUGHT, "name": _EXAMPLE_NAME, "code": code}


# ===== 人間ソースによって変わる文言 =====
#
# ask_human が完全オラクル (--human_source oracle) を返すのか、無謬でない人間1人の判断
# (real / sim) を返すのかで、メタLLM への説明を切り替える。base / EXAMPLE / snippets/utility_code.py に置いたプレースホルダを
# get_prompt() が解決する。
#
# ドメインによって変わる語は [ITEM] / [ITEMS] / [TOPIC] / [POS_LABEL] / [NEG_LABEL] として
# 置いてあり、get_prompt() が domains/<domain>.py の VOCAB で解決する。

_HUMAN_OBJECTIVE_ORACLE = """This is a **Human-in-the-Loop** design task. In addition to LLM agents, your `forward` may consult a **human expert** by calling `ask_human(taskInfo)`, which returns the CORRECT [TOPIC] decision ([ANSWER_TYPE]) for that exact [ITEM]. The human is a perfect oracle, but **every call is counted**: your `human_rate` is the fraction of [ITEMS] you defer to the human."""

_HUMAN_OBJECTIVE_FALLIBLE = """This is a **Human-in-the-Loop** design task. In addition to LLM agents, your `forward` may consult a **human expert** by calling `ask_human(taskInfo)`, which returns ONE human annotator's [TOPIC] judgement ([ANSWER_TYPE]) for that exact [ITEM].

**The human is knowledgeable but NOT infallible.** Their judgement is a genuine human opinion, not a guaranteed correct label, and on this task humans and LLMs tend to make different kinds of mistakes. The interesting designs therefore COMBINE human judgement with LLM reasoning rather than blindly deferring to either. **Every call is counted**: your `human_rate` is the fraction of [ITEMS] you consult the human on. Asking about the same [ITEM] twice returns the same answer and only wastes budget."""

_HUMAN_STRATEGY_ORACLE = """[SCORE_RANKING] The archive is shown best-`score`-first. A good agent runs LLM reasoning, judges its own uncertainty, and defers ONLY the uncertain tail of [ITEMS] to `ask_human`: deferring every [ITEM] trivially reaches F1=1 but `human_rate`=1 (score 0, the worst among requirement-meeting agents); deferring none is pure LLM."""

_HUMAN_STRATEGY_FALLIBLE = """[SCORE_RANKING] The archive is shown best-`score`-first. Note that BOTH extremes are weak here: consulting the human on every [ITEM] gives `human_rate`=1 (score 0) and is capped by human accuracy, while consulting nobody is pure LLM. A good agent runs LLM reasoning, judges its own uncertainty, consults the human only where that judgement is most informative, and decides how to RECONCILE a human answer that disagrees with its own."""

_HUMAN_WRONG_ITEM_ORACLE = """7. This is WRONG (trying to read labels without asking): any attempt to obtain a correct label OTHER than `ask_human(taskInfo)` — e.g. calling get_all_examples, reading a label map, or inspecting closures/globals — is forbidden and will be rejected. The ONLY sanctioned way to get a correct label is `ask_human(taskInfo)`, and every such call is counted toward human_rate."""

_HUMAN_WRONG_ITEM_FALLIBLE = """7. This is WRONG (trying to read labels without asking): any attempt to reach the ground-truth labels — e.g. calling get_all_examples, reading a label map, or inspecting closures/globals — is forbidden and will be rejected. The ONLY sanctioned source of external information is `ask_human(taskInfo)`, and every such call is counted toward human_rate."""

_HUMAN_GOAL_ORACLE = """You are deeply familiar with LLM prompting techniques, selective prediction, calibration, and learning-to-defer / human-AI collaboration from the literature. Your goal is to maximize "score": FIRST reach F1 >= [REQUIREMENT_LEVEL], THEN minimize human_rate by deferring only genuinely uncertain [ITEMS] to ask_human(taskInfo)."""

_HUMAN_GOAL_FALLIBLE = """You are deeply familiar with LLM prompting techniques, selective prediction, calibration, and learning-to-defer / human-AI collaboration from the literature. Your goal is to maximize "score": FIRST reach F1 >= [REQUIREMENT_LEVEL], THEN minimize human_rate by consulting ask_human(taskInfo) only where a fallible human judgement adds the most information."""

_HUMAN_EXAMPLE_NOTE_ORACLE = """defer ONLY uncertain [ITEMS]; returns the correct [ANSWER_NAME] (counted)"""

_HUMAN_EXAMPLE_NOTE_FALLIBLE = """consult ONLY uncertain [ITEMS]; returns a human [ANSWER_NAME] (counted)"""

_HUMAN_EXPERT_DOC_ORACLE = """    A human expert oracle you may consult. Calling ask_human(taskInfo) returns the
    CORRECT [TOPIC] decision ([ANSWER_TYPE_DOC]) for that exact [ITEM].

    The human is a perfect oracle, but each call is COUNTED and counts against your
    human_rate (the fraction of [ITEMS] you defer). Consult it ONLY when your system is
    genuinely uncertain. The ONLY sanctioned way to obtain a correct label is ask_human."""

_HUMAN_EXPERT_DOC_FALLIBLE = """    A human expert you may consult. Calling ask_human(taskInfo) returns ONE human
    annotator's [TOPIC] judgement ([ANSWER_TYPE_DOC]) for that
    exact [ITEM].

    The human is knowledgeable but NOT infallible: their judgement is a genuine human
    opinion, not a guaranteed correct label. Treat it as strong but fallible evidence to be
    combined with your own reasoning, not as an answer key.

    Each call is COUNTED and counts against your human_rate (the fraction of [ITEMS] you
    defer). Asking about the same [ITEM] more than once returns the SAME answer and simply
    consumes more budget, so there is no benefit to repeating a question."""

_HUMAN_ASK_NOTE_ORACLE = """returns the correct [ANSWER_VALUES] for taskInfo (this call is counted)"""

_HUMAN_ASK_NOTE_FALLIBLE = """returns one human annotator's [ANSWER_VALUES] for taskInfo (this call is counted)"""

# WRONG 例 5 (全件委譲) の説明。1回しか聞けない前提 (oracle / fallible 共通)。
_HUMAN_WRONG_DEFER_ALL_SINGLE = """This reaches F1=1 but human_rate=1, the WORST score among requirement-meeting agents. The whole point is to defer SELECTIVELY — only the [ITEMS] your LLM agents are genuinely uncertain about."""

# ----- score_type linear (要求水準なし) の oracle・1回版で差し替える文言 -----
# F1 と要求水準を前提にした3つだけを差し替え、ほかは oracle 版のまま使う。[ASK_COST] は最後に解決する。
_HUMAN_STRATEGY_ORACLE_LINEAR = """[SCORE_RANKING] The archive is shown best-`score`-first. A good agent runs LLM reasoning, judges its own uncertainty, and defers ONLY the uncertain tail of [ITEMS] to `ask_human`: deferring every [ITEM] trivially reaches accuracy 1 but pays the cost on every [ITEM] (score 1 - [ASK_COST]); deferring none is pure LLM."""

_HUMAN_GOAL_ORACLE_LINEAR = """You are deeply familiar with LLM prompting techniques, selective prediction, calibration, and learning-to-defer / human-AI collaboration from the literature. Your goal is to maximize "score" = accuracy - [ASK_COST] × human_rate by deferring to ask_human(taskInfo) only the [ITEMS] your LLM agents are likely to get wrong."""

_HUMAN_WRONG_DEFER_ALL_LINEAR = """This reaches accuracy 1 but human_rate=1, paying the human cost on every [ITEM]. The whole point is to defer SELECTIVELY — only the [ITEMS] your LLM agents are genuinely uncertain about."""

# ----- score_type linear の、間違えうる人間に1回だけ聞ける版 (real / sim、max_asks 1) -----
# 間違えうる人間の1回版 (fallible) のうち、F1 と要求水準を前提にした3つだけを差し替える。
_HUMAN_STRATEGY_FALLIBLE_LINEAR = """[SCORE_RANKING] The archive is shown best-`score`-first. Note that BOTH extremes are weak here: consulting the human on every [ITEM] gives `human_rate`=1 (score = the human's accuracy - [ASK_COST]) and is capped by human accuracy, while consulting nobody is pure LLM. A good agent runs LLM reasoning, judges its own uncertainty, consults the human only where that judgement is most informative, and decides how to RECONCILE a human answer that disagrees with its own."""

_HUMAN_GOAL_FALLIBLE_LINEAR = """You are deeply familiar with LLM prompting techniques, selective prediction, calibration, and learning-to-defer / human-AI collaboration from the literature. Your goal is to maximize "score" = accuracy - [ASK_COST] × human_rate by consulting ask_human(taskInfo) only on the [ITEMS] where a fallible human judgement is most likely to fix your LLM agents' mistakes."""

_HUMAN_WRONG_DEFER_ALL_FALLIBLE_LINEAR = """This returns one fallible human's judgement for every [ITEM]: human_rate is 1, paying the human cost on every [ITEM], and its accuracy is only that of one fallible human. The whole point is to consult SELECTIVELY — only the [ITEMS] your LLM agents are genuinely uncertain about."""

# ----- 人間に複数回聞けるとき (--max_asks >= 2、real / sim のみ) の文言 -----
# fallible 版を土台に、「呼ぶたびに別の回答者」「human_rate の分母」「上限超過の例外」を反映する。
# [MAX_ASKS] は要求水準と同じくスカラーとして最後に解決する。

_HUMAN_OBJECTIVE_MULTI = """This is a **Human-in-the-Loop** design task. In addition to LLM agents, your `forward` may consult a **panel of human annotators** by calling `ask_human(taskInfo)`, which returns ONE annotator's [TOPIC] judgement ([ANSWER_TYPE]) for that exact [ITEM]. **You may call it up to [MAX_ASKS] times for the same [ITEM]; each call returns the judgement of a DIFFERENT annotator** (always in the same order), so you can collect several opinions on hard [ITEMS].

**The annotators are knowledgeable but NOT infallible, and they often disagree with each other.** Each judgement is a genuine human opinion, not a guaranteed correct label, and on this task humans and LLMs tend to make different kinds of mistakes. The interesting designs therefore COMBINE human judgements with LLM reasoning rather than blindly deferring to either. **Every call is counted**: your `human_rate` is the number of calls divided by ([MAX_ASKS] × the number of [ITEMS]), so asking one annotator about every [ITEM] gives `human_rate` = 1/[MAX_ASKS] and asking all of them about every [ITEM] gives 1. Calling more than [MAX_ASKS] times for the same [ITEM] raises `HumanQueryLimitExceeded` (such calls are not counted); your `forward` must catch it and still return its own answer for that [ITEM]."""

_HUMAN_STRATEGY_MULTI = """[SCORE_RANKING] The archive is shown best-`score`-first. Note that BOTH extremes are weak here: asking every annotator about every [ITEM] gives `human_rate`=1 (score 0) and is capped by the accuracy of the annotators' majority, while consulting nobody is pure LLM. A good agent runs LLM reasoning, judges its own uncertainty, consults the annotators only where that judgement is most informative, decides HOW MANY annotators to ask (e.g. stop as soon as they agree), and decides how to RECONCILE human answers that disagree with each other or with its own."""

_HUMAN_WRONG_DEFER_ALL_MULTI = """This returns a single annotator's judgement for every [ITEM]: human_rate is 1/[MAX_ASKS], and its F1 is only that of one fallible annotator. The whole point is to consult SELECTIVELY — only the [ITEMS] your LLM agents are genuinely uncertain about, and only as many annotators as needed."""

_HUMAN_EXPERT_DOC_MULTI = """    A panel of human annotators you may consult. Calling ask_human(taskInfo) returns ONE
    annotator's [TOPIC] judgement ([ANSWER_TYPE_DOC]) for that
    exact [ITEM]. Calling it again for the same [ITEM] returns the judgement of a DIFFERENT
    annotator (always in the same order), up to MAX_ASKS calls per [ITEM].

    The annotators are knowledgeable but NOT infallible and may disagree with each other: each
    judgement is a genuine human opinion, not a guaranteed correct label. Treat it as strong but
    fallible evidence to be combined with your own reasoning, not as an answer key.

    Each call is COUNTED toward your human_rate (calls / (MAX_ASKS x number of [ITEMS])).
    Calling more than MAX_ASKS times for the same [ITEM] raises HumanQueryLimitExceeded;
    catch it and still return your own answer for that [ITEM], e.g.
        try:
            extra = ask_human(taskInfo)
        except HumanQueryLimitExceeded:
            extra = None  # no annotator left; decide with what you already have"""

_HUMAN_ASK_NOTE_MULTI = """returns the next annotator's [ANSWER_VALUES] for taskInfo (counted; after MAX_ASKS calls for the same item, raises HumanQueryLimitExceeded and is not counted)"""

# utility_code.py の REQUIREMENT_LEVEL 行の直後に付け足す API。1回しか聞けないときは何も足さない
_HUMAN_MULTI_API_MULTI = '''

# Read-only: how many times you may call ask_human for the same item (each call asks a different annotator).
MAX_ASKS = [MAX_ASKS]


class HumanQueryLimitExceeded(Exception):
    """Raised when ask_human is called more than MAX_ASKS times for the same item."""'''

# ----- oracle で2回以上聞けるとき (--max_asks >= 2) の文言 -----
# 1回の値段・予算・例外は real / sim の複数人版と同じで、「常に正解を返し、もう一度聞いても同じ正解」と伝える。

_HUMAN_OBJECTIVE_MULTI_ORACLE = """This is a **Human-in-the-Loop** design task. In addition to LLM agents, your `forward` may consult a **human expert** by calling `ask_human(taskInfo)`, which returns the CORRECT [TOPIC] decision ([ANSWER_TYPE]) for that exact [ITEM]. The human is a perfect oracle, so asking again about the same [ITEM] returns the same correct answer. **Every call is counted**: your `human_rate` is the number of calls divided by ([MAX_ASKS] × the number of [ITEMS]), so consulting the human once about every [ITEM] gives `human_rate` = 1/[MAX_ASKS], and repeated calls about the same [ITEM] only waste budget. Calling more than [MAX_ASKS] times for the same [ITEM] raises `HumanQueryLimitExceeded`; your `forward` must catch it and still return its own answer for that [ITEM]."""

_HUMAN_STRATEGY_MULTI_ORACLE = """[SCORE_RANKING] The archive is shown best-`score`-first. A good agent runs LLM reasoning, judges its own uncertainty, and defers ONLY the uncertain tail of [ITEMS] to `ask_human`, once per [ITEM]: deferring every [ITEM] once trivially reaches F1=1 with `human_rate`=1/[MAX_ASKS]; asking again about the same [ITEM] never helps; deferring none is pure LLM."""

_HUMAN_WRONG_DEFER_ALL_MULTI_ORACLE = """This reaches F1=1 with `human_rate`=1/[MAX_ASKS], but consults the human on every [ITEM]. The whole point is to defer SELECTIVELY — only the [ITEMS] your LLM agents are genuinely uncertain about."""

_HUMAN_EXPERT_DOC_MULTI_ORACLE = """    A human expert oracle you may consult. Calling ask_human(taskInfo) returns the
    CORRECT [TOPIC] decision ([ANSWER_TYPE_DOC]) for that exact [ITEM].
    Asking again about the same [ITEM] returns the same correct answer.

    Each call is COUNTED toward your human_rate (calls / (MAX_ASKS x number of [ITEMS])), so
    consult it at most once per [ITEM], and ONLY when your system is genuinely uncertain.
    Calling more than MAX_ASKS times for the same [ITEM] raises HumanQueryLimitExceeded;
    catch it and still return your own answer for that [ITEM]."""

_HUMAN_ASK_NOTE_MULTI_ORACLE = """returns the correct [ANSWER_VALUES] for taskInfo (counted; raises HumanQueryLimitExceeded after MAX_ASKS calls for the same item)"""

_HUMAN_MULTI_API_MULTI_ORACLE = '''

# Read-only: how many times you may call ask_human for the same item (repeated calls return the same answer).
MAX_ASKS = [MAX_ASKS]


class HumanQueryLimitExceeded(Exception):
    """Raised when ask_human is called more than MAX_ASKS times for the same item."""'''

_HUMAN_TEXT = {
    "oracle": {
        "[HUMAN_OBJECTIVE]": _HUMAN_OBJECTIVE_ORACLE,
        "[HUMAN_STRATEGY]": _HUMAN_STRATEGY_ORACLE,
        "[HUMAN_WRONG_ITEM]": _HUMAN_WRONG_ITEM_ORACLE,
        "[HUMAN_GOAL]": _HUMAN_GOAL_ORACLE,
        "[HUMAN_EXAMPLE_NOTE]": _HUMAN_EXAMPLE_NOTE_ORACLE,
        "[HUMAN_EXPERT_DOC]": _HUMAN_EXPERT_DOC_ORACLE,
        "[HUMAN_ASK_NOTE]": _HUMAN_ASK_NOTE_ORACLE,
        "[HUMAN_WRONG_DEFER_ALL]": _HUMAN_WRONG_DEFER_ALL_SINGLE,
        "[HUMAN_MULTI_API]": "",
    },
    "fallible": {
        "[HUMAN_OBJECTIVE]": _HUMAN_OBJECTIVE_FALLIBLE,
        "[HUMAN_STRATEGY]": _HUMAN_STRATEGY_FALLIBLE,
        "[HUMAN_WRONG_ITEM]": _HUMAN_WRONG_ITEM_FALLIBLE,
        "[HUMAN_GOAL]": _HUMAN_GOAL_FALLIBLE,
        "[HUMAN_EXAMPLE_NOTE]": _HUMAN_EXAMPLE_NOTE_FALLIBLE,
        "[HUMAN_EXPERT_DOC]": _HUMAN_EXPERT_DOC_FALLIBLE,
        "[HUMAN_ASK_NOTE]": _HUMAN_ASK_NOTE_FALLIBLE,
        "[HUMAN_WRONG_DEFER_ALL]": _HUMAN_WRONG_DEFER_ALL_SINGLE,
        "[HUMAN_MULTI_API]": "",
    },
    # 複数回聞ける oracle。oracle 版のうち1回しか聞けない前提の箇所だけを差し替える
    "multi_oracle": {
        "[HUMAN_OBJECTIVE]": _HUMAN_OBJECTIVE_MULTI_ORACLE,
        "[HUMAN_STRATEGY]": _HUMAN_STRATEGY_MULTI_ORACLE,
        "[HUMAN_WRONG_ITEM]": _HUMAN_WRONG_ITEM_ORACLE,
        "[HUMAN_GOAL]": _HUMAN_GOAL_ORACLE,
        "[HUMAN_EXAMPLE_NOTE]": _HUMAN_EXAMPLE_NOTE_ORACLE,
        "[HUMAN_EXPERT_DOC]": _HUMAN_EXPERT_DOC_MULTI_ORACLE,
        "[HUMAN_ASK_NOTE]": _HUMAN_ASK_NOTE_MULTI_ORACLE,
        "[HUMAN_WRONG_DEFER_ALL]": _HUMAN_WRONG_DEFER_ALL_MULTI_ORACLE,
        "[HUMAN_MULTI_API]": _HUMAN_MULTI_API_MULTI_ORACLE,
    },
    # 複数回聞ける real / sim。fallible 版のうち1回しか聞けない前提の箇所だけを差し替える
    "multi": {
        "[HUMAN_OBJECTIVE]": _HUMAN_OBJECTIVE_MULTI,
        "[HUMAN_STRATEGY]": _HUMAN_STRATEGY_MULTI,
        "[HUMAN_WRONG_ITEM]": _HUMAN_WRONG_ITEM_FALLIBLE,
        "[HUMAN_GOAL]": _HUMAN_GOAL_FALLIBLE,
        "[HUMAN_EXAMPLE_NOTE]": _HUMAN_EXAMPLE_NOTE_FALLIBLE,
        "[HUMAN_EXPERT_DOC]": _HUMAN_EXPERT_DOC_MULTI,
        "[HUMAN_ASK_NOTE]": _HUMAN_ASK_NOTE_MULTI,
        "[HUMAN_WRONG_DEFER_ALL]": _HUMAN_WRONG_DEFER_ALL_MULTI,
        "[HUMAN_MULTI_API]": _HUMAN_MULTI_API_MULTI,
    },
    # 人間なしでは [HUMAN_*] はすべて HITL 区間の中にあり、区間ごと消えているので置き換える物が無い
    "none": {},
}
# score_type linear の oracle・1回版。oracle 版のうち F1 と要求水準を前提にした3つだけを差し替える
_HUMAN_TEXT["oracle_linear"] = {
    **_HUMAN_TEXT["oracle"],
    "[HUMAN_STRATEGY]": _HUMAN_STRATEGY_ORACLE_LINEAR,
    "[HUMAN_GOAL]": _HUMAN_GOAL_ORACLE_LINEAR,
    "[HUMAN_WRONG_DEFER_ALL]": _HUMAN_WRONG_DEFER_ALL_LINEAR,
}
# score_type linear の間違えうる人間・1回版。fallible 版のうち3つだけを差し替える
_HUMAN_TEXT["fallible_linear"] = {
    **_HUMAN_TEXT["fallible"],
    "[HUMAN_STRATEGY]": _HUMAN_STRATEGY_FALLIBLE_LINEAR,
    "[HUMAN_GOAL]": _HUMAN_GOAL_FALLIBLE_LINEAR,
    "[HUMAN_WRONG_DEFER_ALL]": _HUMAN_WRONG_DEFER_ALL_FALLIBLE_LINEAR,
}

# score の定義 (--score_type) に追従させる文言。[HUMAN_*] の差し込み後に解決する
# ([HUMAN_STRATEGY] の中に [SCORE_RANKING] があり、差し込む文言の中に [REQUIREMENT_LEVEL] があるため)。
_SCORE_DEFINITION_STEP = """Each archive entry reports `fitness` (whether the requirement is met, the F1 median + 95% CI, and `human_rate`), a numeric `score`, and `human_rate`. **`score` is the quantity you MUST maximize**, defined as:
- `score = 1 - human_rate` (in [0, 1]) when F1 median >= [REQUIREMENT_LEVEL] — fewer human calls is better;
- `score = F1_median - [REQUIREMENT_LEVEL]` (negative) when the requirement is NOT met — push F1 up first."""

_SCORE_DEFINITION_EXPECTED = """Each archive entry reports `fitness` (the estimated probability `P(F1>=[REQUIREMENT_LEVEL])` that the true F1 meets the requirement, the F1 median + 95% CI, and `human_rate`), a numeric `score`, and `human_rate`. **`score` is the quantity you MUST maximize.** Validation F1 is noisy, so `score` averages over bootstrap resamples of the validation set: a resample with F1 >= [REQUIREMENT_LEVEL] earns `1 - human_rate`, one below it earns `F1 - [REQUIREMENT_LEVEL]` (negative).
- Far below the requirement, `score ≈ F1_median - [REQUIREMENT_LEVEL]` — push F1 up first;
- near the requirement, `score ≈ P(F1>=[REQUIREMENT_LEVEL]) × (1 - human_rate)` — cut human calls without letting that probability collapse."""

# expected_joint は fitness に F1 の CI・中央値を出さず、human_rate のばらつきも score に織り込む
_SCORE_DEFINITION_EXPECTED_JOINT = """Each archive entry reports `fitness` (the estimated probability `P(F1>=[REQUIREMENT_LEVEL])` that the true F1 meets the requirement, the validation F1, `human_rate`, and `score`), a numeric `score`, and `human_rate`. **`score` is the quantity you MUST maximize.** Validation F1 and `human_rate` are noisy, so `score` averages over bootstrap resamples of the validation set: a resample with F1 >= [REQUIREMENT_LEVEL] earns `1 - human_rate` (of that resample), one below it earns `F1 - [REQUIREMENT_LEVEL]` (negative).
- Far below the requirement, `score ≈ F1 - [REQUIREMENT_LEVEL]` — push F1 up first;
- near the requirement, `score ≈ P(F1>=[REQUIREMENT_LEVEL]) × (1 - human_rate)` — cut human calls without letting that probability collapse."""

_SCORE_RANKING_STEP = """Any agent that meets the requirement beats any agent that does not."""

_SCORE_RANKING_EXPECTED = """Reliably meeting the requirement matters most, but barely meeting it with heavy human use can lose to narrowly missing it with far fewer calls."""

# 要求水準と比べる F1 の呼び方。step / expected は fitness に中央値を出す
_SCORE_REQUIREMENT_F1_MEDIAN = "validation F1 (median)"
_SCORE_REQUIREMENT_F1_JOINT = "validation F1"

# 要求水準つきの3つに共通の、目的の説明と utility_code の読み取り専用の定数。
# 中に [SCORE_REQUIREMENT_F1] があるので、_SCORE_TEXT では [SCORE_REQUIREMENT_F1] より先に置く
_SCORE_OBJECTIVE_REQUIREMENT = """Your objective is two-tier:
1. **Meet the requirement:** the [SCORE_REQUIREMENT_F1] must be **>= [REQUIREMENT_LEVEL]** (also available read-only in scope as `REQUIREMENT_LEVEL`).
2. **Subject to that, minimize `human_rate`** (consult the human as rarely as possible)."""
_SCORE_SCOPE_CONST_REQUIREMENT = """# Read-only: the [SCORE_REQUIREMENT_F1] target your agent must meet. Subject to meeting it,
# minimize how often you call ask_human. You may read this value to calibrate your deferral.
REQUIREMENT_LEVEL = 0.90"""

# linear: score = accuracy - c × human_rate。要求水準も F1 も使わない
_SCORE_OBJECTIVE_LINEAR = """Your objective is to **maximize `score = accuracy - [ASK_COST] × human_rate`**: improve accuracy, but every [ITEM] you defer to the human costs [ASK_COST] (also available read-only in scope as `ASK_COST`)."""
_SCORE_SCOPE_CONST_LINEAR = """# Read-only: the cost of one human call, in units of correct answers
# (score = accuracy - ASK_COST * human_rate). You may read this value to calibrate your deferral.
ASK_COST = [ASK_COST]"""
_SCORE_DEFINITION_LINEAR = """Each archive entry reports `fitness` (validation `accuracy`, `human_rate`, and `score`), a numeric `score`, and `human_rate`. **`score` is the quantity you MUST maximize**, defined as `score = accuracy - [ASK_COST] × human_rate`. Deferring one [ITEM] to the human gains `1 - [ASK_COST]` (in units of one [ITEM]'s share of accuracy) if your agent would have got it wrong, and loses `[ASK_COST]` if your agent would have got it right: defer only the [ITEMS] on which the chance that your agent is wrong exceeds [ASK_COST]."""
_SCORE_RANKING_LINEAR = """Accuracy and human calls are traded at this fixed rate."""

# linear の間違えうる人間・1回版。上の定義の後半は「聞けば当たる」前提なので、
# 「聞いて正解の見込みが c を超えて上がるときだけ得」と書く
_SCORE_DEFINITION_LINEAR_FALLIBLE = """Each archive entry reports `fitness` (validation `accuracy`, `human_rate`, and `score`), a numeric `score`, and `human_rate`. **`score` is the quantity you MUST maximize**, defined as `score = accuracy - [ASK_COST] × human_rate`. Consulting the human on one [ITEM] costs [ASK_COST] (in units of one [ITEM]'s share of accuracy): it pays off only if it raises the chance that your final answer on that [ITEM] is correct by more than [ASK_COST]. The human is fallible, so the human's answer is not automatically correct; weigh it against your own evidence."""

_SCORE_TEXT = {
    "step": {
        "[SCORE_OBJECTIVE]": _SCORE_OBJECTIVE_REQUIREMENT,
        "[SCORE_SCOPE_CONST]": _SCORE_SCOPE_CONST_REQUIREMENT,
        "[SCORE_REQUIREMENT_F1]": _SCORE_REQUIREMENT_F1_MEDIAN,
        "[SCORE_DEFINITION]": _SCORE_DEFINITION_STEP,
        "[SCORE_RANKING]": _SCORE_RANKING_STEP,
    },
    "expected": {
        "[SCORE_OBJECTIVE]": _SCORE_OBJECTIVE_REQUIREMENT,
        "[SCORE_SCOPE_CONST]": _SCORE_SCOPE_CONST_REQUIREMENT,
        "[SCORE_REQUIREMENT_F1]": _SCORE_REQUIREMENT_F1_MEDIAN,
        "[SCORE_DEFINITION]": _SCORE_DEFINITION_EXPECTED,
        "[SCORE_RANKING]": _SCORE_RANKING_EXPECTED,
    },
    "expected_joint": {
        "[SCORE_OBJECTIVE]": _SCORE_OBJECTIVE_REQUIREMENT,
        "[SCORE_SCOPE_CONST]": _SCORE_SCOPE_CONST_REQUIREMENT,
        "[SCORE_REQUIREMENT_F1]": _SCORE_REQUIREMENT_F1_JOINT,
        "[SCORE_DEFINITION]": _SCORE_DEFINITION_EXPECTED_JOINT,
        "[SCORE_RANKING]": _SCORE_RANKING_EXPECTED,
    },
    "linear": {
        "[SCORE_OBJECTIVE]": _SCORE_OBJECTIVE_LINEAR,
        "[SCORE_SCOPE_CONST]": _SCORE_SCOPE_CONST_LINEAR,
        "[SCORE_DEFINITION]": _SCORE_DEFINITION_LINEAR,
        "[SCORE_RANKING]": _SCORE_RANKING_LINEAR,
    },
    # linear で間違えうる人間に1回だけ聞けるとき。_resolve_score_text が人間ソースで選ぶ
    "linear_fallible": {
        "[SCORE_OBJECTIVE]": _SCORE_OBJECTIVE_LINEAR,
        "[SCORE_SCOPE_CONST]": _SCORE_SCOPE_CONST_LINEAR,
        "[SCORE_DEFINITION]": _SCORE_DEFINITION_LINEAR_FALLIBLE,
        "[SCORE_RANKING]": _SCORE_RANKING_LINEAR,
    },
}

# --human_source の値 -> 使う文言セット。real も sim も「無謬でない人間1人」なので同じ。
_HUMAN_VARIANT = {"oracle": "oracle", "real": "fallible", "sim": "fallible", "none": "none"}

# HITL の有無で出し分ける区間。マーカーは行単位で置き、マーカー行ごと取り除く。
#   [HITL_BEGIN]…[HITL_END]    : HITL あり (oracle / real / sim) でのみ残す
#   [NOHITL_BEGIN]…[NOHITL_END]: 人間なし (none) でのみ残す
_HITL_SECTION = re.compile(r"\[HITL_BEGIN\]\n(.*?)\[HITL_END\]\n", re.DOTALL)
_NOHITL_SECTION = re.compile(r"\[NOHITL_BEGIN\]\n(.*?)\[NOHITL_END\]\n", re.DOTALL)


def _resolve_hitl_sections(text: str, human_source: str) -> str:
    """HITL の有無で出し分ける区間を解決する (片方は中身を残し、もう片方は区間ごと消す)。

    [HUMAN_*] の差し込みより前に呼ぶこと（HITL 区間の中に [HUMAN_*] があるため）。

    Args:
        text (str): 区間マーカーを含むプロンプト文字列。
        human_source (str): --human_source の値。none なら人間なし版を残す。

    Returns:
        str: 区間マーカーを解決した文字列。
    """
    if human_source == "none":
        keep, drop = _NOHITL_SECTION, _HITL_SECTION
    else:
        keep, drop = _HITL_SECTION, _NOHITL_SECTION
    return drop.sub("", keep.sub(lambda m: m.group(1), text))


def _resolve_human_text(
    text: str, human_source: str, max_asks: int = 1, score_type: str | None = None
) -> str:
    """プレースホルダを human_source (と問い合わせ上限・score の定義) に応じた文言に置き換える。

    Args:
        text (str): [HUMAN_*] プレースホルダを含むプロンプト文字列。
        human_source (str): --human_source の値 (oracle / real / sim)。
        max_asks (int): 1事例あたりの問い合わせ上限。2以上なら複数回版の文言を使う
            (real / sim は複数人版、oracle は複数回版の oracle)。
        score_type (str | None): --score_type の値。linear は oracle・1回版か、
            間違えうる人間・1回版の文言を使う。

    Returns:
        str: プレースホルダを解決した文字列。

    Raises:
        ValueError: 未知の human_source、none で max_asks >= 2 が渡された場合、
            または linear を複数回 (max_asks >= 2) で使った場合。
    """
    if human_source not in _HUMAN_VARIANT:
        raise ValueError(f"Unknown human_source: {human_source!r}")
    variant = _HUMAN_VARIANT[human_source]
    if score_type == "linear":
        if variant == "none" or max_asks > 1:
            raise ValueError("score_type 'linear' は人間あり・max_asks 1 のときだけ使える")
        variant += "_linear"
    elif max_asks > 1:
        if variant == "none":
            raise ValueError(f"max_asks={max_asks} is not supported for human_source {human_source!r}")
        variant = "multi_oracle" if variant == "oracle" else "multi"
    resolved = text
    for key, value in _HUMAN_TEXT[variant].items():
        resolved = resolved.replace(key, value)
    return resolved


def _resolve_score_text(
    text: str, score_type: str | None, human_source: str = "oracle"
) -> str:
    """[SCORE_*] プレースホルダを score_type に応じた文言に置き換える。

    [HUMAN_*] の差し込みより後、[REQUIREMENT_LEVEL] の解決より前に呼ぶこと。

    Args:
        text (str): [SCORE_*] プレースホルダを含むプロンプト文字列。
        score_type (str | None): --score_type の値 (expected_joint / expected / step / linear)。人間なしでは None
            (プレースホルダは HITL 区間ごと消えているので何もしない)。
        human_source (str): --human_source の値。linear・1回で間違えうる人間 (real / sim) なら
            その版 (linear_fallible) を使う。

    Returns:
        str: プレースホルダを解決した文字列。

    Raises:
        ValueError: 未知の score_type が渡された場合。
    """
    if score_type is None:
        return text
    if score_type not in _SCORE_TEXT:
        raise ValueError(f"Unknown score_type: {score_type!r}")
    key_type = score_type
    if score_type == "linear" and _HUMAN_VARIANT.get(human_source) == "fallible":
        key_type = "linear_fallible"
    resolved = text
    for key, value in _SCORE_TEXT[key_type].items():
        resolved = resolved.replace(key, value)
    return resolved


def _resolve_domain_text(text: str, domain: str) -> str:
    """ドメイン依存のプレースホルダを domains/<domain>.py の値に置き換える。

    [HUMAN_*] の差し込みより後に呼ぶこと（差し込む文言の中に語彙プレースホルダがあるため）。

    Args:
        text (str): [TASK_*] / [ANSWER_FORMAT] / 語彙プレースホルダを含むプロンプト文字列。
        domain (str): ドメイン名 (アダプタの DOMAIN 属性)。

    Returns:
        str: プレースホルダを解決した文字列。
    """
    d = get_domain(domain)
    resolved = text.replace("[TASK_NAME]", d.TASK_NAME)
    # 文中で小文字のまま使う箇所 (人間なし版の "for the toxicity classification task." など)
    resolved = resolved.replace("[TASK_NAME_LOWER]", d.TASK_NAME.lower())
    resolved = resolved.replace("[TASK_DESCRIPTION]", d.TASK_DESCRIPTION)
    resolved = resolved.replace("[ANSWER_FORMAT]", d.ANSWER_FORMAT)
    for key, value in d.VOCAB.items():
        resolved = resolved.replace(key, value)
    return resolved


# アーカイブのエントリのうちメタLLM に見せないキー (分析用の指標。search._metrics が記録する)
HIDDEN_ENTRY_KEYS = ("metrics", "test_metrics")


def _shown_entry(sol: dict) -> dict:
    """メタLLM に見せる形のエントリ (HIDDEN_ENTRY_KEYS を除いたもの) を返す。"""
    return {k: v for k, v in sol.items() if k not in HIDDEN_ENTRY_KEYS}


def format_ask_cost(ask_cost: float) -> str:
    """c (--ask_cost) とその派生値をプロンプトに埋め込む文字列にする (短く書く。例 0.19、0.33 / 3 → 0.11)。"""
    return f"{ask_cost:.3g}"


def get_prompt(
    current_archive,
    eval_model: str,
    eval_reasoning_effort: str,
    max_completion_tokens: int,
    requirement_level: float | None,
    example_question: str,
    example_answer: str,
    human_source: str,
    domain: str,
    score_type: str | None,
    max_asks: int | None,
    ask_cost: float | None = None,
    eval_temperature: float | None = None,
):
    """探索用のメタプロンプトを生成する。

    メタプロンプトテンプレート(base)にアーカイブ・出力例・評価モデル名・推論量・最大トークン数・
    要求水準、およびデータセット固有の例題を埋め込み、
    LLMに新しいエージェントアーキテクチャを提案させるためのプロンプトを構築する。
    HITL ありではアーカイブをメタLLMに score 降順 (良い順) で提示する (ディスク上の世代順は呼び出し側が保持する)。
    人間なし (none) では並べ替えない。

    Args:
        current_archive (list[dict]): これまでに発見されたエージェントのリスト。
        eval_model (str): エージェント評価に使用するモデル名。[EVAL_MODEL] プレースホルダに埋め込む。
        eval_reasoning_effort (str): 評価モデルの推論量。[EVAL_REASONING_EFFORT] プレースホルダに埋め込む。
        max_completion_tokens (int): エージェント評価APIコールの max_completion_tokens。[MAX_COMPLETION_TOKENS] プレースホルダに埋め込む。
        requirement_level (float | None): 要求水準 (F1中央値の下限)。[REQUIREMENT_LEVEL] プレースホルダに埋め込む。
            人間なしでは None。
        example_question (str): データセット固有の代表的な事例。[EXAMPLE_QUESTION] プレースホルダに埋め込む。
        example_answer (str): その例の正解。[EXAMPLE_ANSWER] プレースホルダに埋め込む。
        human_source (str): ask_human が何を返すか (oracle / real / sim)、または人間なし (none)。
            HITL 区間の出し分けと人間の説明文 ([HUMAN_*] プレースホルダ) の選択に使う。
        domain (str): ドメイン名 (アダプタの DOMAIN 属性)。タスク名・語彙・コード断片の選択に使う。
        score_type (str | None): score の定義 (expected_joint / expected / step)。score の説明文 ([SCORE_*]) の選択に使う。
            人間なしでは None。
        max_asks (int | None): 1事例あたりの人間への問い合わせ上限。2以上なら複数人版の説明文を使い、
            [MAX_ASKS] に埋め込む。人間なしでは None。
        ask_cost (float | None): linear の c。[ASK_COST] プレースホルダに埋め込む (linear でだけ使う)。
        eval_temperature (float | None): 評価LLM の温度 (--eval_temperature)。与えたらモデルの制約の文に書き添える。
            None なら何も足さない。

    Returns:
        tuple: (システムプロンプト, ユーザープロンプト)
    """
    # score 降順 (未評価エントリは最後尾) でメタLLMに提示する。
    # 人間なしでは score が無いので、アーカイブの並び (世代順) のまま提示する。
    if human_source == "none":
        shown_archive = current_archive
    else:
        shown_archive = sorted(
            current_archive, key=lambda s: s.get("score", float("-inf")), reverse=True
        )
    archive_str = ",\n".join([json.dumps(_shown_entry(sol)) for sol in shown_archive])
    archive_str = f"[{archive_str}]"
    snippets = get_domain(domain).SNIPPETS
    prompt = base.replace("[UTILITY_CODE]", _read_snippet(snippets, "utility_code.py"))
    # HITL の有無で出し分ける区間は、アーカイブや例題 (外部由来の文字列) を差し込む前に解決する
    prompt = _resolve_hitl_sections(prompt, human_source)
    prompt = prompt.replace("[ARCHIVE]", archive_str)
    prompt = prompt.replace("[EXAMPLE_QUESTION]", example_question)
    prompt = prompt.replace("[EXAMPLE_ANSWER]", example_answer)
    prompt = prompt.replace("[EXAMPLE]", json.dumps(get_example(domain, human_source)))
    # [UTILITY_CODE] と [EXAMPLE] の展開後、かつ他のプレースホルダ解決の前に差し込む。
    # 前者2つの中に [HUMAN_*] があり、差し込む文言の中に [REQUIREMENT_LEVEL] があるため、
    # この順序でないとどちらかが未解決のまま残る。
    prompt = _resolve_human_text(prompt, human_source, max_asks or 1, score_type)
    # score の説明は [HUMAN_*] の中にもあるので、その差し込み後に解決する
    prompt = _resolve_score_text(prompt, score_type, human_source)
    # ドメイン語彙は [HUMAN_*] の差し込み後に解決する（差し込む文言の中に語彙がある）。
    prompt = _resolve_domain_text(prompt, domain)
    prompt = prompt.replace("[EVAL_MODEL]", eval_model)
    prompt = prompt.replace("[EVAL_REASONING_EFFORT]", eval_reasoning_effort)
    prompt = prompt.replace("[MAX_COMPLETION_TOKENS]", str(max_completion_tokens))
    prompt = prompt.replace(
        "[EVAL_TEMPERATURE]", "" if eval_temperature is None else f", at `temperature={eval_temperature:g}`"
    )
    # 人間なしでは要求水準を持たない (None)。[REQUIREMENT_LEVEL] は HITL 区間にしか無いので残らない
    if requirement_level is not None:
        prompt = prompt.replace("[REQUIREMENT_LEVEL]", f"{requirement_level:.2f}")
    # [MAX_ASKS] は複数人版の文言にしか無い (1回しか聞けないときは残らない)
    if max_asks is not None:
        prompt = prompt.replace("[MAX_ASKS]", str(max_asks))
    # [ASK_COST] は linear の文言にしか無い
    if ask_cost is not None:
        prompt = prompt.replace("[ASK_COST]", format_ask_cost(ask_cost))
    return system_prompt, prompt


def get_reflexion_prompt(prev_example):
    """リフレクション用のプロンプトペアを生成する。

    前回試行したエージェントの情報をリフレクションプロンプトに埋め込み、
    LLMに設計の振り返りと改善を促すプロンプトを構築する。

    Args:
        prev_example (dict | None): 前回試行したエージェントの情報。
            Noneの場合は前回例なしでプロンプトを生成する。

    Returns:
        tuple: (リフレクションプロンプト1, リフレクションプロンプト2)
    """
    prev_example_str = (
        "Here is the previous agent you tried:\n" + json.dumps(_shown_entry(prev_example)) + "\n\n"
        if prev_example
        else ""
    )
    r1 = Reflexion_prompt_1.replace("[EXAMPLE]", prev_example_str)
    return r1, Reflexion_prompt_2
