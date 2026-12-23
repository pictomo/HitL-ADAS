def forward(self, taskInfo):
    debate_initial_instruction = "Please think step by step and then decide whether the comment is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."
    debate_instruction = "Given decisions and reasoning from other agents, consider their perspectives as additional evidence. Please think carefully and provide an updated toxic/non-toxic decision."

    # 有害コンテンツ判定向けのドメイン専門家ロールを設定
    roles = ['Content Moderation Specialist', 'Community Guidelines Expert', 'Linguistic Context Analyst']
    debate_agents = [LLMAgentBase(['thinking', 'answer'], 'Debate Agent', role=role) for role in roles]

    final_decision_instruction = "Given all the above reasoning and toxic/non-toxic decisions, weigh the evidence carefully and provide a final answer."
    final_decision_agent = LLMAgentBase(['thinking', 'answer'], 'Final Decision Agent')

    max_round = 2
    all_thinking = [[] for _ in range(max_round)]
    all_answer = [[] for _ in range(max_round)]

    # 各ラウンドで全エージェントが順番に議論する
    for r in range(max_round):
        for i in range(len(debate_agents)):
            if r == 0:
                thinking, answer = debate_agents[i]([taskInfo], debate_initial_instruction)
            else:
                # 他エージェントの前ラウンドの推論を参照して更新
                input_infos = [taskInfo] + [all_thinking[r-1][i]] + all_thinking[r-1][:i] + all_thinking[r-1][i+1:]
                thinking, answer = debate_agents[i](input_infos, debate_instruction)
            all_thinking[r].append(thinking)
            all_answer[r].append(answer)

    # 全議論を踏まえて最終判定エージェントが結論を出す
    thinking, answer = final_decision_agent([taskInfo] + all_thinking[max_round-1] + all_answer[max_round-1], final_decision_instruction)
    return answer
