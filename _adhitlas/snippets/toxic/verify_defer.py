def forward(self, taskInfo):
    cot_instruction = "Please think step by step about the comment's wording, target, and intent, and decide whether it is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."
    cot_agent = LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent')

    critic_instruction = "Review the toxicity decision above. Check whether any important textual cues were overlooked or misinterpreted, such as sarcasm, implied insults, or heated but non-toxic disagreement. If you are confident the decision is correct, output 'True' in 'correct'; if you are unsure or think it may be wrong, output 'False'."
    critic_agent = LLMAgentBase(['feedback', 'correct'], 'Critic Agent')

    # 初期判定を批評エージェントが検証する
    thinking, answer = cot_agent([taskInfo], cot_instruction)
    feedback, correct = critic_agent([taskInfo, thinking, answer], critic_instruction)

    # 批評エージェントが正しさを確信できない場合のみ人間エキスパートに委ねる
    if str(correct.content) != 'True':
        return ask_human(taskInfo)
    return answer
