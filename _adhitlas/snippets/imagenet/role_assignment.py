def forward(self, taskInfo):
    cot_instruction = "Please think step by step about the object's shape, parts, and context in the image, and decide which of the 16 categories it belongs to."

    roles = ['Object Recognition Specialist', 'Image Forensics Analyst', 'Scene Context Analyst', 'Helpful Assistant']
    expert_agents = [LLMAgentBase(['thinking', 'answer'], 'Expert Agent', role=role) for role in roles]

    # タスクに最適な専門家を選択するルーティングエージェント
    routing_instruction = "Given the image above, which specialist would be best suited to identify its category? Choose from: Object Recognition Specialist, Image Forensics Analyst, Scene Context Analyst."
    routing_agent = LLMAgentBase(['choice'], 'Routing Agent')

    choice = routing_agent([taskInfo], routing_instruction)[0]

    if 'recognition' in choice.content.lower() or 'object' in choice.content.lower():
        expert_id = 0
    elif 'forensics' in choice.content.lower() or 'noise' in choice.content.lower():
        expert_id = 1
    elif 'scene' in choice.content.lower() or 'context' in choice.content.lower():
        expert_id = 2
    else:
        expert_id = 3  # デフォルトはHelpful Assistant

    thinking, answer = expert_agents[expert_id]([taskInfo], cot_instruction)
    return answer
