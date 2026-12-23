# 模倣器

人間の答えを模倣するシミュレータです。探索の前に、事例ごとの答えの表を作っておき、探索（`_adhitlas/search.py --human_source sim --sim_table <名前>`）はその表を引きます。

## 論文の4種

| `--method` | 論文での呼び名 | 作り方 | gold | 実人間の票 | LLM |
| --- | --- | --- | --- | --- | --- |
| `g1` | Label-Conditioned Sampling | gold ごとに「3人中何人が有害と答えたか」の分布を数え、その分布から票を引く | 使う | 300件 | 使わない |
| `g2` | Label-and-Error-Conditioned Sampling | `g1` の区分を、LLM がその事例を正しく分類できたかどうかでさらに分ける | 使う | 300件 | 使う |
| `g3p` | Calibrated LLM Estimation | 「無作為に選んだ1人が有害と答える確率」を LLM に答えさせ、300件の票で gold ごとに補正してから、票を独立に引く | 使う | 300件 | 使う |
| `persona_nogold` | Persona Role-Play | 属性を無作為に決めた人物を LLM に演じさせ、票を答えさせる | 使わない | 使わない | 使う |

LLM は `gpt-5.4-mini` です。評価 LLM（探索の `--eval_model`）とは別のモデルにしてください。

論文の表を作るコマンドは [DATA.md](../DATA.md) の「模倣器の答えの表」にあります。

## ファイル

| ファイル | 役割 |
| --- | --- |
| `build.py` | 表を作り、実人間と並べた忠実度を表示する |
| `fidelity.py` | 作ってある表の忠実度を測る（API を使わない） |
| `common.py` | データの読み込み、LLM の呼び出し、表の保存 |
| `methods/` | 模倣器の実装 |

`build.py` は、`dataset/<データセット>/` に次のファイルを作ります。

- `sim_<split>_data_<名前>.csv`: 答えの表
- 同じ名前の `.json`: 作り方の記録（方式、モデル、温度、乱数の種、実行したコマンドなど）
- 同じ名前に `_detail` を付けた `.csv`: 明細（`g3p` は LLM の答えた確率、`persona_nogold` は人物の属性と票）

## 使い方

コマンドはリポジトリの一番上のディレクトリで実行します。

LLM に渡すプロンプトだけを見る（LLM を呼ばない）:

```bash
python simulators/build.py --dataset jigsaw-l3o-4k --method g3p --show_prompt
```

100件だけ試す（LLM を呼ぶ。表は保存しない）:

```bash
python simulators/build.py --dataset jigsaw-l3o-4k --method g3p --limit 100
```

作ってある表を並べて比べる（API を使わない）:

```bash
python simulators/fidelity.py --dataset jigsaw-l3o-4k --tables g1 g2 g3p persona_nogold --size 2000
```

## 忠実度の指標

実人間（予約した回答者の票）と各表を並べて出します。

- 1票の正解率、TPR / TNR、有害と答える割合、F1
- 多数決の F1、全員一致率、票数の分布
- 実人間で票が割れた事例のうち、模倣器でも割れた割合と、票数の相関
- 評価 LLM と1票が一致する割合と、評価 LLM が間違えた事例を多数決が正す割合。評価 LLM の予測には、同梱の結果ファイルの Never-Ask を使う
