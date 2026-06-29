# ROGII - Wellbore Geology Prediction

Kaggleコンペティション「ROGII - Wellbore Geology Prediction」のコードを書くエージェント向け設定。

---

## タスク概要

- **目的**: 水平井に沿った地質（TVT: True Vertical Thickness）を予測する
- **評価指標**: RMSE（Root Mean Squared Error）— 小さいほど良い
- **提出形式**: `id,tvt` のCSV（idは `{WELLNAME}_{row_index}` 形式）

---

## ディレクトリ構成

```
ROGII---Wellbore-Geology-Prediction/
├── CLAUDE.md              # このファイル
├── data/
│   ├── train/             # 学習データ（各井戸: *__horizontal_well.csv, *__typewell.csv, *.png）
│   ├── test/              # テストデータ（各井戸: *__horizontal_well.csv, *__typewell.csv）
│   └── sample_submission.csv
├── docs/
│   ├── OVERVIEW.md        # コンペ概要
│   ├── DATASET.md         # データ仕様詳細
│   └── TIPS.md            # 攻略Tips
├── exp/                   # 実験スクリプト（実験ごとにサブフォルダ管理）
│   └── exp001_baseline/
│       ├── train.py
│       └── README.md      # 実験メモ（設定・結果・考察）
└── Outputs/               # モデル・予測・ログの出力先
    └── exp001_baseline/
        ├── model.pkl
        ├── oof_predictions.csv
        ├── submission.csv
        └── cv_score.txt
```

---

## データ仕様

### `*__horizontal_well.csv`（水平井データ）

| カラム | 説明 | train/test |
|--------|------|------------|
| `MD` | Measured Depth (ft) | 両方 |
| `X`, `Y`, `Z` | 座標（Z=True Vertical Depth） | 両方 |
| `GR` | Gamma Ray (API)：岩石の自然放射能 | 両方 |
| `TVT_input` | 入力用TVT（評価区間はNaN） | 両方 |
| `TVT` | **予測ターゲット**（手動解釈値） | trainのみ |
| `ANCC`,`ASTNU`,`ASTNL`,`EGFDU`,`EGFDL`,`BUDA` | 地層深度推定値 | **trainのみ（使用禁止）** |

### `*__typewell.csv`（垂直参照井データ）

| カラム | 説明 |
|--------|------|
| `TVT` | 垂直方向の基準深度 |
| `GR` | Gamma Rayログ |
| `Geology` | 地層ラベル |

---

## 重要ルール（コード作成時の必須チェック）

### リーク禁止
- `TVT`（正解ラベル）は特徴量に使わない
- `TVT_input` は評価区間でNaNなので直接使わない（既知区間の末尾値 `last_known_tvt` として加工して使う）
- `ANCC`〜`BUDA` はtrainにしか存在しない → 使用禁止
- **testに存在しないカラムは一切特徴量にしない**

### CVは必ず井戸単位
```python
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)
for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=well_id)):
    ...
```
- 行単位の `train_test_split` は同一井戸内リークが発生するため禁止

---

## 推奨アプローチ（TIPS.mdより）

### 基本戦略：残差予測
```python
# ターゲットを残差に変換
target = TVT - last_known_TVT_input

# 予測を復元
final_prediction = last_known_TVT_input + predicted_residual
```

### 推奨特徴量

**Prefix特徴（最重要）**
```python
last_known_tvt     # 既知区間の最後のTVT値
known_len          # 既知区間の長さ
hidden_len         # 評価区間の長さ
prefix_tvt_slope   # 既知区間のTVT傾き
tvt_vs_md_slope    # TVT vs MD の傾き
tvt_vs_z_slope     # TVT vs Z の傾き
```

**GR特徴**
```python
GR_rolling_mean    # ローリング平均
GR_rolling_std     # ローリング標準偏差
GR_diff            # 差分
GR_gradient        # 勾配
GR - typewell_GR   # Typewellとの差（地層一致度）
```

**Typewellアラインメント特徴**
```python
# 水平井GR → Typewellのどの深度に対応するか推定
# shiftを推定してアラインし、Typewell特徴を付与
```

### 推奨モデル
- **LightGBM**（第一選択）
- CatBoost, XGBoost
- アンサンブル + hill climbing

### Post-processing
- smoothing（物理的に自然な曲線に）
- jump抑制
- anchor補正

---

## 実験管理ルール

### 実験フォルダ命名
```
exp/
├── exp001_persistence_baseline/  # シンプルなbaseline
├── exp002_residual_lgbm/         # 残差LightGBM
├── exp003_typewell_alignment/    # Typewellアラインメント追加
└── ...
```

### 各実験フォルダに必須
- `train.py`（または `notebook.ipynb`）: 実験コード
- `README.md`: 設定・OOF CV score・考察を記録

### 出力先
```
Outputs/
└── exp001_persistence_baseline/
    ├── submission.csv      # 提出ファイル
    ├── oof_predictions.csv # OOF予測
    └── cv_score.txt        # CV scoreのログ
```

---

## 実装優先順位

1. **Persistence baseline** — `prediction = last_known_TVT_input`
2. **Residual LightGBM** — prefix特徴のみで残差予測
3. **GR rolling特徴** — ローリング統計量追加
4. **Typewell差分特徴** — GR - typewell_GR
5. **Typewellアラインメント** — shift推定・DTW
6. **アンサンブル**
7. **Post-processing**

---

## Baseline実装テンプレ

```python
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_DIR = Path("Outputs/exp001_baseline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- データ読み込み ---
def load_well(well_id, split="train"):
    hw = pd.read_csv(DATA_DIR / split / f"{well_id}__horizontal_well.csv")
    tw = pd.read_csv(DATA_DIR / split / f"{well_id}__typewell.csv")
    return hw, tw

# --- Prefix特徴エンジニアリング ---
def make_prefix_features(hw: pd.DataFrame) -> pd.DataFrame:
    known = hw[hw["TVT_input"].notna()].copy()
    last_known_tvt = known["TVT_input"].iloc[-1]
    last_known_md  = known["MD"].iloc[-1]
    known_len      = len(known)

    hidden = hw[hw["TVT_input"].isna()].copy()
    hidden_len = len(hidden)

    slope = 0.0
    if known_len >= 2:
        slope = (known["TVT_input"].iloc[-1] - known["TVT_input"].iloc[0]) / (known_len - 1)

    hidden["last_known_tvt"] = last_known_tvt
    hidden["known_len"]      = known_len
    hidden["hidden_len"]     = hidden_len
    hidden["prefix_tvt_slope"] = slope
    hidden["steps_from_known"] = range(1, len(hidden) + 1)
    return hidden

# --- CVはGroupKFold ---
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

def train_cv(features_df, target_col="residual", group_col="well_id", n_splits=5):
    X = features_df.drop(columns=[target_col, group_col])
    y = features_df[target_col]
    groups = features_df[group_col]

    oof = np.zeros(len(features_df))
    models = []
    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits).split(X, y, groups)):
        model = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05, random_state=42)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx],
                  eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
        oof[va_idx] = model.predict(X.iloc[va_idx])
        models.append(model)
    rmse = np.sqrt(((y - oof) ** 2).mean())
    print(f"OOF RMSE: {rmse:.4f}")
    return models, oof, rmse
```

---

## 注意事項

- Public LBはtestの一部のみ → OOF scoreと井戸単位の予測曲線を重視する
- TVTは滑らかな系列 → jumpや急激な変化は物理的に不自然（post-processingで修正）
- GRは絶対値でなくTypewellとの相対的な一致度が重要
