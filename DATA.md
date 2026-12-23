# データの用意

論文の実験では2つのデータセットを使います。どちらも第三者の著作物なので、原データも、そこから作ったファイルも、このリポジトリには含めていません。下の手順で入手して作ってください。利用条件はそれぞれの配布元で確かめてください。

コマンドはすべてリポジトリの一番上のディレクトリで実行します。模倣器の一部を除いて API は使いません。乱数の種は固定なので、何度作っても同じファイルになります。

## 有害コメント判定（Jigsaw Unintended Bias in Toxicity Classification）

### 入手

1. [Kaggle のコンペティションのページ](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification)で規約に同意し、Data タブから zip をダウンロードします。
2. `dataset/jigsaw-unintended-bias-in-toxicity-classification/` を作り、その中に展開します。

使うのは次の2つです。

```
dataset/jigsaw-unintended-bias-in-toxicity-classification/
├── all_data.csv
└── toxicity_individual_annotations.csv
```

### 作成

1000件の実験で使う `jigsaw-l3o`（検証用・テスト用 各1000件）:

```bash
python dataset/jigsaw-loo/data_select.py --n_reserved 3
```

4000件の実験と、模倣器の実験で使う `jigsaw-l3o-4k`（各4000件）:

```bash
python dataset/jigsaw-loo/data_select.py --n_reserved 3 --out_dir dataset/jigsaw-l3o-4k --val_per_class 2000 --test_per_class 2000
```

事例ごとに回答者を3人予約し、残りの回答者の多数決を正解とします。予約した3人の答えが、実人間（`--human_source real`）の答えになります。

| ファイル | 中身 |
| --- | --- |
| `sampled_l3o_val_data.csv` | 検証用（探索中の評価） |
| `sampled_l3o_test_data.csv` | テスト用 |
| `fewshot_pool.csv` | 模倣器を作るための実人間の答え。検証用・テスト用とは重ならない |

## ノイズ画像の分類（ImageNet-16H）

### 入手

[OSF のページ](https://osf.io/2ntrf/)から、人間の回答の CSV と、ノイズ110・125 の画像をダウンロードし、次のように置きます。

```
dataset/ImageNet-16H/
├── human_only_classification_6per_img_export.csv
└── images/
    ├── phase_noise_110/
    └── phase_noise_125/
```

### 作成

```bash
python dataset/imagenet16h/data_select.py
```

`dataset/imagenet16h/` に、検証用とテスト用（各1000件 = 画像500枚 × ノイズ2段階）ができます。残りの画像の `sim_pool.csv` もできますが、論文の実験では使いません。

## 模倣器の答えの表

実験2（模倣器で探索する実験）だけで使います。`jigsaw-l3o-4k` を作ったあとに実行します。模倣器の説明は [simulators/README.md](simulators/README.md) にあります。

Label-Conditioned Sampling（API を使わない。いつも同じ表になる）:

```bash
python simulators/build.py --dataset jigsaw-l3o-4k --method g1 --name g1 --size 2000
```

残りの3つは LLM（`gpt-5.4-mini`）を呼びます。**API の費用がかかり、論文の実験で使った表とまったく同じにはならないことがあります。**

Label-and-Error-Conditioned Sampling:

```bash
python simulators/build.py --dataset jigsaw-l3o-4k --method g2 --name g2 --size 2000 --max_workers 32
```

Calibrated LLM Estimation:

```bash
python simulators/build.py --dataset jigsaw-l3o-4k --method g3p --name g3p --size 2000 --max_workers 32
```

Persona Role-Play:

```bash
python simulators/build.py --dataset jigsaw-l3o-4k --method persona_nogold --name persona_nogold --size 2000 --max_workers 48
```

## 実験と同じデータかを確かめる

論文の実験で使ったファイルの SHA-256 です。

```
930b02aaffad3c26c9249f5b0e4a97b9af2073fbcc0ea31bd5e5cc5f80b94748  dataset/jigsaw-l3o/sampled_l3o_val_data.csv
3ffb5f89b12dfc9e5e57a555e0ee423f63951e776949fefe1f4883e934f7e5ad  dataset/jigsaw-l3o/sampled_l3o_test_data.csv
e80b272cd7bea2121dc1f427a5a9d932beb5a4ab4128cfec612ae20e7539cdad  dataset/jigsaw-l3o/fewshot_pool.csv
7194ebbcd2dfed5437bf51ed39cf5d371a8e87242a535e548117f737a0d2b69d  dataset/jigsaw-l3o-4k/sampled_l3o_val_data.csv
da7bae50e3600a24189659112720eb7f8ac91d370b2ba72e45461fe74b587dd0  dataset/jigsaw-l3o-4k/sampled_l3o_test_data.csv
b09d48270b4142f06cfdbe4d254efa2028199100f0238d51a7bf87f6d8d4a9b9  dataset/jigsaw-l3o-4k/fewshot_pool.csv
14790b2a9d0729bb26e5e22b55e82831edbd5597820f92d206e7a42cf3766343  dataset/imagenet16h/sampled_val_data.csv
2b807183ec3e1539e3e9ef310a88f5ea16e4cc13ce4a5dc65a6d9fba11fcc109  dataset/imagenet16h/sampled_test_data.csv
bb0d990080246a19b816aebf8193761216b76be6bc0928c46c2cd709b7b69ca4  dataset/imagenet16h/sim_pool.csv
3ccaaec4df8702c66a1fc087599e4215883498f8fb676374b136f90b6ed769eb  dataset/jigsaw-l3o-4k/sim_val_data_g1.csv
```

手元のファイルの値は次のコマンドで出せます。

```bash
shasum -a 256 dataset/jigsaw-l3o/*.csv dataset/jigsaw-l3o-4k/*.csv dataset/imagenet16h/*.csv
```

## 出典

- D. Borkan, L. Dixon, J. Sorensen, N. Thain, and L. Vasserman. Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification. Companion Proc. of the 2019 World Wide Web Conference, pp. 491–500, 2019.
- M. Steyvers, H. Tejeda, G. Kerrigan, and P. Smyth. Bayesian Modeling of Human–AI Complementarity. Proceedings of the National Academy of Sciences, 119(11), e2111547119, 2022. https://doi.org/10.1073/pnas.2111547119

メタプロンプトに載せる有害コメント判定の例（`_adhitlas/datasets/jigsaw_l3o.py` の `EXAMPLE_QUESTION`）は、上の Jigsaw のデータにあるコメント1件（id 6294752）です。
