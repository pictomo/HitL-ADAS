def forward(self, taskInfo):
    instruction = "Read the comment carefully, decide whether it is toxic (true/false), and rate your confidence as 'high' or 'low'."
    agent = LLMAgentBase(['thinking', 'answer', 'confidence'], 'Toxicity Classification Agent')
    thinking, answer, confidence = agent([taskInfo], instruction)
    if 'low' in str(confidence.content).lower():
        return ask_human(taskInfo)  # [HUMAN_EXAMPLE_NOTE]
    return answer
