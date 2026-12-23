def forward(self, taskInfo):
    cot_initial_instruction = "Please think step by step and then decide whether the comment is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."
    qd_instruction = "Given previous analyses of this comment, try a completely different approach or focus on different aspects (tone, target, intent, implied meaning) to analyze whether the comment is toxic. Output true for toxic, false for non-toxic."
    cot_agent = LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent')

    final_decision_instruction = "Given all the above analyses and toxic/non-toxic decisions, reason over them carefully and provide a final answer."
    final_decision_agent = LLMAgentBase(['thinking', 'answer'], 'Final Decision Agent')

    N_max = 3
    cot_inputs = [taskInfo]
    possible_answers = []

    # 初回分析
    thinking, answer = cot_agent(cot_inputs, cot_initial_instruction, 0)
    possible_answers.extend([thinking, answer])

    for i in range(N_max):
        # 前回の分析を参照しつつ、異なる観点からの分析を追加
        cot_inputs.extend([thinking, answer])
        thinking, answer = cot_agent(cot_inputs, qd_instruction, i + 1)
        possible_answers.extend([thinking, answer])

    # 多様な分析を集約して最終判定
    thinking, answer = final_decision_agent([taskInfo] + possible_answers, final_decision_instruction)
    return answer
