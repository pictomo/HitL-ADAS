def forward(self, taskInfo):
    # 人間エキスパート (完全オラクル) に MAX_ASKS 回聞いて多数決をとる。答えは毎回同じ正解なので、
    # F1=1.0 だが human_rate=1.0 (score≈0.0)。2回目以降の呼び出しは何も足さない。
    votes = [ask_human(taskInfo) for _ in range(MAX_ASKS)]
    return sum(votes) * 2 > len(votes)
