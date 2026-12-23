# 模倣器の生成方式。各方式は NAME / DEFAULT_TEMPERATURE / example_prompt / generate を持つ。
#   generate(eval_df, pool, k, cfg) -> common.Generated（事例ごとの K 票、失敗した呼び出しの件数、補足、明細）
#   example_prompt(eval_df, pool, k, cfg) -> (system, user)  ... 最初の事例のプロンプト (--show_prompt 用)

from methods import g3p, personas
from methods.g12 import g1, g2

METHODS = {m.NAME: m for m in (g1, g2, g3p, personas)}
