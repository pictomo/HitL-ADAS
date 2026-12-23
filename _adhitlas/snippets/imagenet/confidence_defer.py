def forward(self, taskInfo):
    instruction = "Look at the image carefully, decide which of the 16 categories it belongs to, and rate your confidence in that decision as 'high' or 'low'."
    agent = LLMAgentBase(['thinking', 'answer', 'confidence'], 'Image Classification Agent')
    thinking, answer, confidence = agent([taskInfo], instruction)
    # LLMが自信なしと判断した画像だけ人間エキスパートに委ねる
    if 'low' in str(confidence.content).lower():
        return ask_human(taskInfo)
    return answer
