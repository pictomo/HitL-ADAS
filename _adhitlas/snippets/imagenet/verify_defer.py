def forward(self, taskInfo):
    cot_instruction = "Please think step by step about the object's shape, parts, and context in the image, and then decide which of the 16 categories it belongs to."
    cot_agent = LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent')

    critic_instruction = "Review the classification above. Check whether any important visual cues were overlooked or misinterpreted, such as the object's outline, characteristic parts, or surrounding context, which may be partly hidden by noise. If you are confident the classification is correct, output 'True' in 'correct'; if you are unsure or think it may be wrong, output 'False'."
    critic_agent = LLMAgentBase(['feedback', 'correct'], 'Critic Agent')

    # 初期判定を批評エージェントが検証する
    thinking, answer = cot_agent([taskInfo], cot_instruction)
    feedback, correct = critic_agent([taskInfo, thinking, answer], critic_instruction)

    # 批評エージェントが正しさを確信できない場合のみ人間エキスパートに委ねる
    if str(correct.content) != 'True':
        return ask_human(taskInfo)
    return answer
