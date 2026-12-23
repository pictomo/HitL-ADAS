"""ImageNet-16H から、val / test / 残り（sim_pool。論文の実験では使わない）を作る。

- ノイズ110 と 125 だけを使う。
- 画像 1,200 枚（16 クラス × 75 枚）を、クラスごとに同じ比率で 500 / 500 / 200 枚に分ける。
  75 × 500/1200 = 31.25 なので、クラスごとの枚数は (val, test, sim) =
  (32, 31, 12) が4クラス・(31, 32, 12) が4クラス・(31, 31, 13) が8クラス。どのクラスがどれになるかは seed で決める。
- 各画像のノイズ110版と125版は、必ず同じ側に入れる（事例は 1000 / 1000 / 400 件）。
- 実人間: 事例ごとに、その事例の回答者（約6人）から1人を完全にランダムに選び、その答えを resp_1 にする。

    python -I dataset/imagenet16h/data_select.py
"""

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "ImageNet-16H")
NOISES = (110, 125)
SEED = 0
# クラスごとの (val, test, sim) の枚数と、その組を割り当てるクラス数
PATTERNS = [((32, 31, 12), 4), ((31, 32, 12), 4), ((31, 31, 13), 8)]
SPLITS = ("val", "test", "sim")


def main():
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(os.path.join(RAW, "human_only_classification_6per_img_export.csv"))
    d = d[d.noise_level.isin(NOISES)]

    # 画像を分ける
    images = d.groupby("image_name").image_category.first().reset_index().sort_values("image_name")
    classes = sorted(images.image_category.unique())
    assert len(classes) == 16 and (images.image_category.value_counts() == 75).all()
    patterns = [p for p, n in PATTERNS for _ in range(n)]
    order = rng.permutation(len(classes))
    split_of = {}
    for ci, cat in enumerate(classes):
        counts = patterns[order[ci]]
        names = images[images.image_category == cat].image_name.to_numpy()
        names = names[rng.permutation(len(names))]
        start = 0
        for split, k in zip(SPLITS, counts):
            for n in names[start:start + k]:
                split_of[n] = split
            start += k

    # 事例（画像 × ノイズ）ごとに、実人間を1人選ぶ
    d = d.sort_values(["image_name", "noise_level", "participant_id"])
    rows = []
    for (name, noise), g in d.groupby(["image_name", "noise_level"], sort=True):
        pick = g.iloc[rng.integers(len(g))]
        rows.append({
            "id": f"{name}_n{noise}",
            "image_name": name,
            "noise_level": noise,
            "image_path": f"ImageNet-16H/images/phase_noise_{noise:03d}/{name}.png",
            "gold": g.image_category.iloc[0],
            "resp_1": pick.participant_classification,
            "resp_1_participant": pick.participant_id,
            "n_respondents": len(g),
            "split": split_of[name],
        })
    out = pd.DataFrame(rows)

    for split, fname in zip(SPLITS, ("sampled_val_data.csv", "sampled_test_data.csv", "sim_pool.csv")):
        part = out[out.split == split].drop(columns="split")
        part.to_csv(os.path.join(HERE, fname), index=False)
        print(f"{fname}: {len(part)} 件（画像 {part.image_name.nunique()} 枚）、"
              f"実人間1人の正解率 {(part.resp_1 == part.gold).mean():.3f}")


if __name__ == "__main__":
    main()
