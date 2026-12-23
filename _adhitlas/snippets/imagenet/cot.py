def forward(self, taskInfo):
    cot_instruction = "Please think step by step about the object's shape, parts, and context in the image, and then decide which of the 16 categories it belongs to."
    cot_agent = LLMAgentBase(['thinking', 'answer'], 'Chain-of-Thought Agent')
    thinking, answer = cot_agent([taskInfo], cot_instruction)
    return answer
