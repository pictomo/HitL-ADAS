def forward(self, taskInfo):
    # 回答者全員 (MAX_ASKS 人) に聞いて多数決をとる。human_rate=1.0 (score≈0.0)。同数なら non-toxic。
    votes = [ask_human(taskInfo) for _ in range(MAX_ASKS)]
    return sum(votes) * 2 > len(votes)
