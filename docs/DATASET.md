## Dataset Description

本コンペティションのデータは、水平井の軌跡データと、地質予測のための基準となる垂直井ログ（Typewell）で構成されています。  
目的は、各水平井の評価区間における `TVT`（True Vertical Thickness）を予測することです。

データは `train/` と `test/` ディレクトリに分かれており、各井戸は一意の8文字ハッシュ（例: `015fe0d2`）で識別されます。

---

## 📁 ファイル構成と項目説明

### ■ train/
学習データを格納。各井戸に対して3つのファイルがあります。

---

### 1. `{WELLNAME}__horizontal_well.csv`
水平井の軌跡・地質・ログデータ

| カラム名 | 説明 |
|----------|------|
| `WELLNAME` | 井戸の一意ID |
| `MD` | Measured Depth (ft)：坑井の全長 |
| `X` | 東方向座標 |
| `Y` | 北方向座標 |
| `Z` | True Vertical Depth (ft)：海面からの垂直深度 |
| `ANCC`, `ASTNU`, `ASTNL`, `EGFDU`, `EGFDL`, `BUDA` | 各地層の推定深度（※学習データのみ） |
| `TVT` | True Vertical Thickness (ft)：ターゲット変数（手動解釈） |
| `GR` | Gamma Ray (API)：岩石の自然放射能ログ |
| `TVT_input` | 入力用TVT（特徴量）。評価区間では `NaN` |

---

### 2. `{WELLNAME}__typewell.csv`
地層相関に使用される垂直参照ログ

| カラム名 | 説明 |
|----------|------|
| `TVT` | 垂直方向の基準深度（horizontal wellのTVTに対応） |
| `GR` | Gamma Rayログ |
| `Geology` | 地層ラベル（例: `EGFDL`, `BUDA`） |

---

### 3. `{WELLNAME}.png`
井戸軌跡および地質断面の可視化画像

---

## ■ test/
評価用データ（約200井戸）

各井戸に対して以下の2ファイルが提供されます：

### 1. `{WELLNAME}__horizontal_well.csv`
- 軌跡・ログデータ
- 評価区間の `TVT` は **非公開（NaN）**

### 2. `{WELLNAME}__typewell.csv`
- 対応する垂直参照ログ

---

⚠️ 注意:
公開されている `test/` フォルダは一部のサンプルのみであり、  
提出時には実際の非公開データに置き換えられます。

---

## 📄 提出ファイル

### ■ `sample_submission.csv`

| カラム名 | 説明 |
|----------|------|
| `id` | `{WELLNAME}_{row_index}` 形式のユニークID（例: `015fe0d2_1654`） |
| `tvt` | 予測されたTVT値 |

---

## ✅ まとめ（重要ポイント）

- 予測対象は **水平井のTVT（評価区間）**
- Typewellは **地層ラベル付きの教師データ**
- GR + 深度 → 地層 → TVT の関係を学習するのが鍵

---
