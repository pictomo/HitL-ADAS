def forward(self, taskInfo):
    instruction = "Look at the image carefully, decide which of the 16 categories it belongs to, and rate your confidence as 'high' or 'low'."
    agent = LLMAgentBase(['thinking', 'answer', 'confidence'], 'Image Classification Agent')
    thinking, answer, confidence = agent([taskInfo], instruction)
    if 'low' in str(confidence.content).lower():
        return ask_human(taskInfo)  # [HUMAN_EXAMPLE_NOTE]
    return answer
