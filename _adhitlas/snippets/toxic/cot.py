def forward(self, taskInfo):
    cot_instruction = "Please think step by step about the comment's wording, target, and intent, and then decide whether it is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion). Output true for toxic, false for non-toxic."
    cot_agent = LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent')
    thinking, answer = cot_agent([taskInfo], cot_instruction)
    return answer
