def forward(self, taskInfo):
    # 常に人間に委ねる。human_rate=1.0 で、accuracy は人間の accuracy (oracle なら 1.0)。
    return ask_human(taskInfo)
