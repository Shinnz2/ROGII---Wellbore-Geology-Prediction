# ✅ ROGII Wellbore Geology Prediction — 完全攻略Tipsまとめ

---

# 🎯 1. 残差（Residual）で予測する（最重要）

## 基本戦略
```text
target = TVT - last_known_TVT_input
prediction = last_known_TVT_input + predicted_residual
```

## なぜ有効か
- TVTは滑らか → 絶対値予測は難しい
- 変化量だけなら安定
- leakageも防げる

---

# 🧱 2. Persistence baselineが非常に強い

## baseline
```text
prediction = last_known_TVT_input
```

## 特徴
- TVTは非常に滑らか（強い自己相関）
- 単純コピーでも強い

## 戦略
👉 モデルは「補正だけ」学習する

---

# 🔀 3. CVは井戸単位（GroupKFold）

## NG
```python
train_test_split(row単位)
```

## OK
```python
GroupKFold(groups=well_id)
```

## 理由
- 同一井戸内でリーク発生
- testは未知井戸

---

# 🚫 4. リーク対策（必須）

## 使ってはいけないカラム
- TVT（正解）
- TVT_input（評価区間ではNaN）
- ANCC ~ BUDA（trainのみ）

✅ 原則
👉 testに無いものは使わない

---

# 📊 5. 既知区間（prefix）が最重要特徴

## 代表特徴
```text
last_known_tvt
known_len
hidden_len
prefix TVT slope
TVT vs MD slope
TVT vs Z slope
```

## 直感
👉 「直前の状態から未来を予測」

---

# 🌍 6. GRはそのまま使わない

## NG
```text
GRだけ
```

## OK
```text
GR - typewell_GR
alignment shift
correlation
bias
```

👉 地層の一致度を表現する

---

# 🔍 7. Typewellアラインメント（超重要）

## 手法
- shift推定
- nearest matching
- beam search
- DTW（上級）

## 意味
```text
horizontal GR → typewellのどのTVTか？
```

---

# 📈 8. Rolling特徴は必須

## 例
```python
GR_rolling_mean
GR_rolling_std
GR_diff
GR_gradient
```

## 効果
- 地層境界検出
- ノイズ削減

---

# 🤖 9. GBDT系（LightGBM）が強い

## 推奨
```text
LightGBM
CatBoost
XGBoost
```

## 発展
```text
ensemble + hill climbing
```

---

# 🧪 10. モデル構成テンプレ

```text
Input:
  trajectory
  GR
  typewell features
  prefix features

Target:
  residual

Model:
  LightGBM

CV:
  GroupKFold
```

---

# 🔧 11. Post-processing

## 例
```text
・smoothing
・jump抑制
・anchor補正
```

👉 予測を物理的に自然にする

---

# 🧠 12. Deep Learning（上級）

## 発想
```text
GR × GR → 画像
→ CNN
```

## タスク
- SDF予測
- 位置推定

---

# ⚠️ 13. Public LBは信用しすぎない

## 問題
- testの一部のみ

## 重視
```text
OOF
井戸単位評価
予測曲線
```

---

# ✅ 最短勝ち筋ロードマップ

## Step1
- residual LightGBM
- prefix特徴

## Step2
- GR rolling

## Step3
- Typewell alignment

## Step4
- ensemble

## Step5
- postprocessing

---

# ✅ 最重要まとめ

```text
TVT_inputをアンカーにし、
GRとTypewellで地層を合わせ、
そのズレを予測する
```

---

# ✅ 実装優先順位

1. Persistence baseline
2. residual LightGBM
3. Prefix features
4. GR rolling
5. Typewell diff
6. alignment
7. ensemble

