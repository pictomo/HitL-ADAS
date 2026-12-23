def forward(self, taskInfo):
    cot_instruction = "Please think step by step and then decide whether the comment is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."
    N = 5

    # 独立した複数エージェントで多様な推論経路を生成
    cot_agents = [LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent') for _ in range(N)]

    from collections import Counter
    def majority_voting(answers):
        return Counter(answers).most_common(1)[0][0]

    possible_answers = []
    for i in range(N):
        thinking, answer = cot_agents[i]([taskInfo], cot_instruction)
        possible_answers.append(answer.content)

    # 複数エージェントの回答を多数決で集約
    answer = majority_voting(possible_answers)
    return answer
