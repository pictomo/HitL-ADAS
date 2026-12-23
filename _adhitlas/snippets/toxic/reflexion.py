def forward(self, taskInfo):
    cot_initial_instruction = "Please think step by step about the comment's wording, target, and intent, and decide whether it is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."
    cot_reflect_instruction = "Given previous attempts and feedback, carefully reconsider your toxicity decision. Pay close attention to any textual cues you may have overlooked, such as sarcasm, implied insults, or heated but non-toxic disagreement. Try to make a better-reasoned decision."
    cot_agent = LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent')

    critic_instruction = "Please review the toxicity decision above and criticize where it might be wrong. Check if any important textual cues were overlooked or misinterpreted. If you are absolutely sure the decision is correct, output 'True' in 'correct'."
    critic_agent = LLMAgentBase(['feedback', 'correct'], 'Critic Agent')

    N_max = 5

    # 初期判定
    cot_inputs = [taskInfo]
    thinking, answer = cot_agent(cot_inputs, cot_initial_instruction, 0)

    for i in range(N_max):
        # 批評エージェントによるフィードバックと正誤確認
        feedback, correct = critic_agent([taskInfo, thinking, answer], critic_instruction, i)
        if correct.content == 'True':
            break

        # フィードバックを入力に追加して次の反復へ
        cot_inputs.extend([thinking, answer, feedback])
        thinking, answer = cot_agent(cot_inputs, cot_reflect_instruction, i + 1)
    return answer
