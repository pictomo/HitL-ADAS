def forward(self, taskInfo):
    # 常に人間エキスパートに委ねる。F1の上限 (≈1.0) を与えるが human_rate=1.0 (score≈0.0)。
    return ask_human(taskInfo)
