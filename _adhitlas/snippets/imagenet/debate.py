def forward(self, taskInfo):
    debate_initial_instruction = "Please think step by step about the object's shape, parts, and context in the image, and then decide which of the 16 categories it belongs to."
    debate_instruction = "Given classifications and reasoning from other agents, consider their perspectives as additional evidence. Please think carefully and provide an updated classification."

    # ノイズ画像の分類向けのドメイン専門家ロールを設定
    roles = ['Object Recognition Specialist', 'Image Forensics Analyst', 'Scene Context Analyst']
    debate_agents = [LLMAgentBase(['thinking', 'answer'], 'Debate Agent', role=role) for role in roles]

    final_decision_instruction = "Given all the above reasoning and classifications, weigh the evidence carefully and provide a final answer."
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
