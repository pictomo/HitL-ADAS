def forward(self, taskInfo):
    cot_instruction = "Please think step by step about the comment's wording, target, and intent, and decide whether it is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."

    roles = ['Content Moderation Specialist', 'Linguistic Context Analyst', 'Community Guidelines Expert', 'Helpful Assistant']
    expert_agents = [LLMAgentBase(['thinking', 'answer'], 'Expert Agent', role=role) for role in roles]

    # タスクに最適な専門家を選択するルーティングエージェント
    routing_instruction = "Given the comment above, which specialist would be best suited to determine whether it is toxic? Choose from: Content Moderation Specialist, Linguistic Context Analyst, Community Guidelines Expert."
    routing_agent = LLMAgentBase(['choice'], 'Routing Agent')

    choice = routing_agent([taskInfo], routing_instruction)[0]

    if 'moderation' in choice.content.lower():
        expert_id = 0
    elif 'linguistic' in choice.content.lower() or 'context' in choice.content.lower():
        expert_id = 1
    elif 'guidelines' in choice.content.lower() or 'community' in choice.content.lower():
        expert_id = 2
    else:
        expert_id = 3  # デフォルトはHelpful Assistant

    thinking, answer = expert_agents[expert_id]([taskInfo], cot_instruction)
    return answer
