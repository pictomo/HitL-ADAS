# 論文の実験

論文の実験を、実行コマンドと結果ファイルの組で示します。データは先に [DATA.md](DATA.md) の手順で用意してください。

- コマンドは、結果ファイルに記録されているものをもとにしています。保存先だけを `outputs/` に変えてあります。同梱の結果ファイルと同じ場所・同じ名前で実行すると、その続きとして扱われ、新しい探索が始まらないためです。
- LLM の答えは揺れるので、同じコマンドでも、同じエージェントや同じ数値になるとは限りません。
- 1回の探索に数十ドルから100ドル前後の API の費用がかかります。`--max_workers`（並列数）は、API の利用上限に合わせて下げてください。
- 「A → B」は、探索中の人間ソースが A、テストの人間ソースが B であることを表します。

## 数値と図を出す（API・データセットなし）

論文の数値は、同梱の結果ファイルだけから出せます。

| スクリプト | 出るもの | 時間 |
| --- | --- | --- |
| `scripts/RQ1_numbers.py` | 表4.3・表4.4（実験1）、表5.1（伸びの切り分け）と、本文の差の区間 | 約1分 |
| `scripts/RQ1_figure.py` | 図4.1（人間の使用率と F1）の座標 | 約1分 |
| `scripts/RQ2_numbers.py` | 表4.5（実験2）、表5.2（模倣器が探索に効く2つの道）と、本文の差の区間 | 約3分 |
| `scripts/RQ2_figure.py` | 図4.2（探索中の評価と実人間での評価の score）の座標 | 約2分 |

```bash
python scripts/RQ1_numbers.py
```

```bash
python scripts/RQ1_figure.py
```

```bash
python scripts/RQ2_numbers.py
```

```bash
python scripts/RQ2_figure.py
```

図のスクリプトは、確認用の SVG も書き出します（出力先は引数で変えられます）。

## 図 A.1 のエージェント

付録の図 A.1 に抜粋した Dual-Threshold Disagreement Adjudicator は、有害コメント判定 4000件・実人間の探索（08-1）の第2世代です。コードの全文は次のコマンドで取り出せます。

```bash
python export_forwards.py _adhitlas/results/toxic/08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54.json --agents 2
```

結果ファイルと同じ場所に、拡張子が `.py` のファイルができます。`--agents` を省くと、全部のエージェントを取り出します。

## 実験1: 手設計および人間を使わない Meta Agent Search との比較

### 有害コメント判定（1000件）

#### 人間なし

結果ファイル: [`_adhitlas/results/toxic/06-1_l3o_none_gpt5.5_gpt5.4nano_pw.json`](_adhitlas/results/toxic/06-1_l3o_none_gpt5.5_gpt5.4nano_pw.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o --human_source none --n_generation 15 --max_workers 16 --save_dir outputs/ --expr_name 06-1_l3o_none_gpt5.5_gpt5.4nano_pw --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines all --val_size 1000 --test_size 1000
```

#### オラクル → 実人間

表に載せたのは、次の「オラクル → オラクル」の測り直しです。この実行からは、探索で見つかったエージェントと検証用データでの score を使っています。

結果ファイル: [`_adhitlas/results/toxic/07-2_l3o_oracle2real_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/07-2_l3o_oracle2real_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o --human_source oracle --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 16 --save_dir outputs/ --expr_name 07-2_l3o_oracle2real_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 1000 --test_size 1000
```

#### オラクル → オラクル

上のエージェントを、テストもオラクルで測り直した結果です。論文では探索をやり直さず、テストだけを測りました。次のコマンドは探索から行うので、これ1回で探索とテストの両方がそろいます。

結果ファイル: [`_adhitlas/results/toxic/07-3_l3o_oracle2oracle_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/07-3_l3o_oracle2oracle_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o --human_source oracle --test_human_source oracle --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 32 --save_dir outputs/ --expr_name 07-3_l3o_oracle2oracle_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 1000 --test_size 1000
```

#### 実人間 → 実人間

結果ファイル: [`_adhitlas/results/toxic/07-1_l3o_real_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/07-1_l3o_real_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o --human_source real --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 16 --save_dir outputs/ --expr_name 07-1_l3o_real_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 1000 --test_size 1000
```

### 有害コメント判定（4000件）

#### 人間なし

このコマンドはテストを行いません（`--no_test_eval`）。論文では探索のあと、検証用データで最良のエージェントと、手設計で最良のエージェントの2つだけをテストで測りました。`--no_test_eval` を外すと全部のエージェントをテストで測りますが、その分の費用が増えます。

結果ファイル: [`_adhitlas/results/toxic/08-2_l3o4k_none_gpt5.5_gpt5.4nano.json`](_adhitlas/results/toxic/08-2_l3o4k_none_gpt5.5_gpt5.4nano.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o-4k --human_source none --n_generation 15 --max_workers 128 --save_dir outputs/ --expr_name 08-2_l3o4k_none_gpt5.5_gpt5.4nano --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines all --val_size 4000 --test_size 4000 --no_test_eval
```

#### 実人間 → 実人間

実験2の参照（実人間で探索した場合）も兼ねています。

結果ファイル: [`_adhitlas/results/toxic/08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o-4k --human_source real --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 32 --save_dir outputs/ --expr_name 08-1_l3o4k_real_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 4000 --test_size 4000
```

### ImageNet-16H

#### 人間なし

結果ファイル: [`_adhitlas/results/imagenet/16-1_imagenet16h_none_gpt6.1sol_gpt6luna.json`](_adhitlas/results/imagenet/16-1_imagenet16h_none_gpt6.1sol_gpt6luna.json)

```bash
python _adhitlas/search.py --dataset imagenet16h --n_generation 15 --model gpt-6.1-sol --meta_reasoning_effort low --eval_model gpt-6-luna --eval_reasoning_effort none --eval_temperature 0 --max_workers 64 --human_source none --save_dir outputs/ --expr_name 16-1_imagenet16h_none_gpt6.1sol_gpt6luna
```

#### オラクル → オラクル

結果ファイル: [`_adhitlas/results/imagenet/16-2_imagenet16h_oracle_c55_gpt6.1sol_gpt6luna.json`](_adhitlas/results/imagenet/16-2_imagenet16h_oracle_c55_gpt6.1sol_gpt6luna.json)

```bash
python _adhitlas/search.py --dataset imagenet16h --n_generation 15 --model gpt-6.1-sol --meta_reasoning_effort low --eval_model gpt-6-luna --eval_reasoning_effort none --eval_temperature 0 --max_workers 64 --human_source oracle --score_type linear --ask_cost 0.55 --save_dir outputs/ --expr_name 16-2_imagenet16h_oracle_c55_gpt6.1sol_gpt6luna
```

#### 実人間 → 実人間

結果ファイル: [`_adhitlas/results/imagenet/16-3_imagenet16h_real_c24_gpt6.1sol_gpt6luna.json`](_adhitlas/results/imagenet/16-3_imagenet16h_real_c24_gpt6.1sol_gpt6luna.json)

```bash
python _adhitlas/search.py --dataset imagenet16h --n_generation 15 --model gpt-6.1-sol --meta_reasoning_effort low --eval_model gpt-6-luna --eval_reasoning_effort none --eval_temperature 0 --max_workers 64 --human_source real --score_type linear --ask_cost 0.24 --save_dir outputs/ --expr_name 16-3_imagenet16h_real_c24_gpt6.1sol_gpt6luna
```

## 実験2: 模倣器で探索した場合

先に [DATA.md](DATA.md) の「模倣器の答えの表」で、4つの表を作ってください。

### Label-Conditioned Sampling → 実人間

結果ファイル: [`_adhitlas/results/toxic/10-1_l3o4k_sim2real_g1_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/10-1_l3o4k_sim2real_g1_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o-4k --human_source sim --sim_table g1 --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 32 --save_dir outputs/ --expr_name 10-1_l3o4k_sim2real_g1_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 2000 --test_size 2000
```

### Label-and-Error-Conditioned Sampling → 実人間

結果ファイル: [`_adhitlas/results/toxic/10-2_l3o4k_sim2real_g2_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/10-2_l3o4k_sim2real_g2_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o-4k --human_source sim --sim_table g2 --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 32 --save_dir outputs/ --expr_name 10-2_l3o4k_sim2real_g2_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 2000 --test_size 2000
```

### Calibrated LLM Estimation → 実人間

結果ファイル: [`_adhitlas/results/toxic/10-3_l3o4k_sim2real_g3p_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/10-3_l3o4k_sim2real_g3p_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o-4k --human_source sim --sim_table g3p --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 32 --save_dir outputs/ --expr_name 10-3_l3o4k_sim2real_g3p_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 2000 --test_size 2000
```

### Persona Role-Play → 実人間

結果ファイル: [`_adhitlas/results/toxic/10-4_l3o4k_sim2real_persona_nogold_k3_gpt5.5_gpt5.4nano_req54.json`](_adhitlas/results/toxic/10-4_l3o4k_sim2real_persona_nogold_k3_gpt5.5_gpt5.4nano_req54.json)

```bash
python _adhitlas/search.py --dataset jigsaw-l3o-4k --human_source sim --sim_table persona_nogold --test_human_source real --max_asks 3 --requirement_level 0.54 --n_generation 15 --max_workers 32 --save_dir outputs/ --expr_name 10-4_l3o4k_sim2real_persona_nogold_k3_gpt5.5_gpt5.4nano_req54 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines hitl --val_size 2000 --test_size 2000
```
