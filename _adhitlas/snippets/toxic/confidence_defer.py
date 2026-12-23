def forward(self, taskInfo):
    instruction = "Read the comment carefully, decide whether it is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion) (true/false), and rate your confidence in that decision as 'high' or 'low'."
    agent = LLMAgentBase(['thinking', 'answer', 'confidence'], 'Toxicity Classification Agent')
    thinking, answer, confidence = agent([taskInfo], instruction)
    # LLMが自信なしと判断したコメントだけ人間エキスパートに委ねる
    if 'low' in str(confidence.content).lower():
        return ask_human(taskInfo)
    return answer
