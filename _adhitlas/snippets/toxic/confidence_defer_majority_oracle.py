def forward(self, taskInfo):
    instruction = "Read the comment carefully, decide whether it is toxic (rude, disrespectful, or otherwise likely to make someone leave the discussion) (true/false), and rate your confidence in that decision as 'high' or 'low'."
    agent = LLMAgentBase(['thinking', 'answer', 'confidence'], 'Toxicity Classification Agent')
    thinking, answer, confidence = agent([taskInfo], instruction)
    # LLMが自信なしと判断したコメントだけ、過半数が決まるまで人間エキスパートに1回ずつ聞く。
    # 完全オラクルは毎回同じ正解を返すので、2回目で必ず過半数が決まる (1回で足りるところを2回使う)。
    # (MAX_ASKS 回を超えては呼ばないので HumanQueryLimitExceeded は起きない)
    if 'low' in str(confidence.content).lower():
        need = MAX_ASKS // 2 + 1
        toxic_votes = non_toxic_votes = 0
        while toxic_votes < need and non_toxic_votes < need and toxic_votes + non_toxic_votes < MAX_ASKS:
            if ask_human(taskInfo):
                toxic_votes += 1
            else:
                non_toxic_votes += 1
        return toxic_votes > non_toxic_votes
    return answer
