# Human-in-the-Loop Agentic AI システムの自動構築

論文「Human-in-the-Loop Agentic AI システムの自動構築に関する研究」（A Study on Automated Design of Human-in-the-Loop Agentic AI Systems）の実装です。

人間と AI の両方を処理の中に組み込んだシステムの設計を、LLM に自動で探索させます。[ADAS](https://github.com/ShengranHu/ADAS) の Meta Agent Search をもとに、人間への問い合わせを、エージェントのコードから呼び出せる道具 `ask_human` として組み込みました。メタ LLM が新しいエージェントのコードを書き、評価 LLM と人間ソースを使って検証用データで採点し、その結果をアーカイブに加えて次の世代へ進みます。

人間ソースは次の4つから選べます（`--human_source`）。

| 値 | 中身 |
| --- | --- |
| `none` | 人間を使わない（元の Meta Agent Search にあたる） |
| `oracle` | 常に正解を返す |
| `real` | データセットにある実際の人間の答えを返す |
| `sim` | 模倣器が作った答えを返す。詳しくは [simulators/README.md](simulators/README.md) |

## 文書

- [DATA.md](DATA.md): データの入手と作り方。**データセットはこのリポジトリに含まれていません。**
- [EXPERIMENTS.md](EXPERIMENTS.md): 論文の実験ごとの実行コマンドと結果ファイル、表と図の数値の出し方
- [simulators/README.md](simulators/README.md): 論文で使った4種の模倣器

## 実行の前に

- **LLM が書いたコードを、隔離せずに実行します。** 探索（`_adhitlas/search.py`）は、メタ LLM が生成したコードをそのまま `exec` で動かします。壊れてもよい環境や、コンテナの中で動かすことを勧めます。
- **API の費用がかかります。** 論文の設定では、1回の探索に数十ドルから100ドル前後かかります。はじめは下の小さい例で確かめてください。
- 論文の表と図の数値は、API もデータセットもなしで、同梱の結果ファイルから出せます。手順は [EXPERIMENTS.md](EXPERIMENTS.md) にあります。

## 環境

[pyenv](https://github.com/pyenv/pyenv) で `.python-version` の Python（3.14.3）を入れ、venv を作ります。コマンドはすべてリポジトリの一番上のディレクトリで実行します。

```bash
pyenv install
```

```bash
python -m venv venv
```

```bash
source venv/bin/activate
```

```bash
pip install -r requirements-lock.txt
```

探索と、LLM を使う模倣器の作成には OpenAI の API キーが要ります。`.env.example` を `.env` に写して、`OPENAI_API_KEY` を書いてください。

```bash
cp .env.example .env
```

## 小さい例

[DATA.md](DATA.md) の手順で `jigsaw-l3o` を用意したあと、20件・2世代だけで探索を動かします（API を使います）。

```bash
python _adhitlas/search.py --dataset jigsaw-l3o --human_source real --max_asks 3 --requirement_level 0.54 --n_generation 2 --val_size 20 --test_size 20 --model gpt-5.5 --meta_reasoning_effort none --eval_model gpt-5.4-nano --eval_reasoning_effort none --baselines never_ask,confidence_defer --save_dir outputs/ --expr_name small
```

オプションの一覧は `python _adhitlas/search.py --help` で見られます。

## 結果の見方

結果は `<--save_dir>/<--expr_name>.json` に保存されます（`--save_dir` を省くと `_adhitlas/results/<ドメイン>/`）。先頭の要素が実行したコマンドと設定、2番目以降がエージェントです。

| キー | 中身 |
| --- | --- |
| `name`・`thought`・`code` | エージェントの名前、設計の意図、`forward` 関数のコード |
| `generation` | 世代。初期アーカイブのエージェントは `"initial"` |
| `score`・`human_rate`・`fitness` | 検証用データでの score、人間の使用率、評価の要約の文 |
| `test_score`・`test_human_rate`・`test_fitness` | テストデータでの同じ値 |
| `metrics`・`test_metrics` | 詳しい指標と、事例ごとの正解・予測・人間に聞いた回数 |

同じ `--expr_name` と `--save_dir` でもう一度実行すると、保存された結果の続きから再開します。

エージェントのコードは、`export_forwards.py` で読みやすい `.py` に取り出せます。例は [EXPERIMENTS.md](EXPERIMENTS.md) にあります。

## 構成

| パス | 中身 |
| --- | --- |
| `_adhitlas/search.py` | 探索の本体 |
| `_adhitlas/adhitlas_prompt.py` | メタプロンプトと、初期アーカイブの組み立て |
| `_adhitlas/snippets/` | メタプロンプトに埋め込むコード（初期アーカイブのエージェントなど） |
| `_adhitlas/domains/` | ドメイン（有害コメント判定・ノイズ画像の分類）ごとの文言 |
| `_adhitlas/datasets/` | データセットの読み込み |
| `_adhitlas/utils.py`・`images.py` | 採点と、画像の受け渡し |
| `_adhitlas/results/` | 論文の実験の結果ファイル |
| `simulators/` | 模倣器 |
| `dataset/` | 検証用・テスト用データを作るスクリプト |
| `scripts/` | 論文の表と図の数値を出すスクリプト |

## 引用

論文が公開され次第、引用情報を追加します。

## 謝辞とライセンス

このリポジトリは、Shengran Hu 氏らの [ADAS](https://github.com/ShengranHu/ADAS) のコードをもとにしています。論文は Automated Design of Agentic Systems, ICLR 2025, [arXiv:2408.08435](https://arxiv.org/abs/2408.08435) です。ライセンスは元と同じ Apache License 2.0 で、全文は [LICENSE](LICENSE) にあります。

元のコードから変更したファイルは次のとおりです。人間への問い合わせ、score の定義、ドメインの切り替えなどを加えました。

- `_adhitlas/search.py`
- `_adhitlas/adhitlas_prompt.py`
- `_adhitlas/utils.py`
- `_adhitlas/domains/toxic.py`・`_adhitlas/domains/imagenet.py`（初期アーカイブのエージェントの説明文）
- `_adhitlas/snippets/` の、Meta Agent Search の初期アーカイブのエージェント（`cot.py`・`cot_sc.py`・`reflexion.py`・`debate.py`・`qd.py`・`role_assignment.py`）と、出力例・補助コード（`example_forward.py`・`utility_code.py`）
