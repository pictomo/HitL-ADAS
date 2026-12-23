def forward(self, taskInfo):
    # 常に回答者1人 (1人目) に委ねる。F1 は回答者1人の F1 で、human_rate=1/MAX_ASKS。
    return ask_human(taskInfo)
