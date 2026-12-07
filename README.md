# PAM PRC: Ridge回帰を用いた空気圧ゴム人工筋（PAM）の曲げ角度・先端力推定

複動湾曲型空気圧ゴム人工筋（PAM: Pneumatic Artificial Muscle）の駆動圧力・受動圧力・バルブ指令電圧の時系列データから、物理リザバー計算（PRC）の枠組みにおけるRidge回帰を用いて、**非接触時の曲げ角度**および**接触時の先端力**を推定するプログラム群です。

## 概要・主な特徴

* **接触状態に応じたモデル分離**
  * **Bend model（曲げ角度推定）**: 受動圧力および力センサの測定値から判定した「非接触区間」のデータのみで学習し、推定時も非接触区間の曲げ角度を推定します。接触区間の曲げ角度は前後の非接触区間の推定値から線形補間されます。
  * **Force model（先端力推定）**: 「接触区間」のデータのみで学習し、非接触時は `0 N` として扱います。
* **先端力補正（幾何学的角度補正）**
  * 1軸力センサ（FGP-2）の測定軸が接触面の法線方向と一致すると仮定し、実測曲げ角度 $\theta$ を用いてセンサ測定値 $F_{\text{sensor}}$ をPAM先端力 $F_{\text{tip}} = F_{\text{sensor}} / \cos\theta$ へ変換した値を教師データおよび評価用参照値として使用しています。
* **異常ピーク補正（遷移区間補正）**
  * 駆動圧力やバルブ指令電圧の急激な変化（過渡状態）に伴う推定値のスパイクを抑制するため、急変検出後に次の定常状態が確認されるまで待機し、前後の定常状態の推定値を線形補間します。

---

## ディレクトリ構成

```text
.
├── train_pam_ridge.py      # 学習用スクリプト（Bend / Force モデルの構築・保存）
├── predict_pam_ridge.py    # 推定用スクリプト（推定・各種補正・精度評価・グラフ描画）
├── DATA/                   # 実験データ（CSV）
│   ├── Training/           # 学習用データ（距離別 Sine/Constant データ、非接触 Bend データ）
│   └── Estimation/         # 推定・評価用データ（30mm〜70mm、Grabbing など）
├── MODELS/                 # 学習済みモデルおよびハイパーパラメータ設定ファイル
│   └── E_4_tip_force/
│       ├── bend_model.joblib
│       ├── data.txt
│       ├── force_model.joblib
│       └── model_config.json
├── RESULTS/                # 推定結果の出力先（CSVデータおよび各種プロット画像）
├── .gitignore
├── requirements.txt
└── README.md

```
---

## 動作環境・環境構築

### 動作環境
* **Python**: 3.8 以上を推奨
* **外部ライブラリ**（別途インストールが必要）:
  * `numpy`
  * `scikit-learn`
  * `matplotlib`
  * `pandas`
  * `joblib`
* **標準ライブラリ**（Pythonに標準搭載されているため追加インストール不要）:
  * `json`, `pathlib`, `datetime`

### セットアップ手順

プロジェクトのルートディレクトリ（`train_pam_ridge.py` がある階層）でターミナルを開き、以下の手順で環境を構築します。

#### 1. 仮想環境の作成と有効化（推奨）
```bash
# 仮想環境の作成
python3 -m venv .venv

# 仮想環境の有効化（Windowsの場合）
.venv\Scripts\activate

# 仮想環境の有効化（macOS / Linuxの場合）
source .venv/bin/activate
```

#### 2. 必要ライブラリのインストール
```bash
pip install -r requirements.txt
```

---

## 使い方（学習から推定までの一連の流れ）

※ すでに `MODELS/E_4_tip_force/` に学習済みモデルが格納されているため、すぐに推定を試したい場合は **Step 2** から実行できます。

### Step 1: モデルの学習 (`train_pam_ridge.py`)

`DATA/Training/` 内のCSVファイルを読み込み、`GroupKFold` による交差検証で最適な正則化パラメータ $\alpha$ を探索してモデルを学習します。

```bash
python3 train_pam_ridge.py
```

実行が完了すると、`MODELS/E_4_tip_force/` に以下の3ファイルが生成・更新されます。
* `bend_model.joblib`: 曲げ角度推定用 Ridge 回帰パイプライン
* `force_model.joblib`: 先端力推定用 Ridge 回帰パイプライン
* `model_config.json`: 履歴点数（`n_lags`）、接触判定閾値、異常ピーク補正パラメータなどの学習時設定

### Step 2: 推定対象データの選択（任意）

デフォルトでは `DATA/Estimation/45mm/pam_data_20261203_144134.csv` が推定対象に設定されています。別のデータで推定を行う場合は、`predict_pam_ridge.py` 内の `prediction_csv_file` のコメントアウトを切り替えて保存してください。

```python
prediction_csv_file = (
    # DATA_DIR / "30mm/pam_data_20261119_140322.csv"
    # DATA_DIR / "40mm_Reference/pam_data_20261124_114522.csv"
    DATA_DIR / "45mm/pam_data_20261203_144134.csv"
    # ...
)
```

### Step 3: 推定と精度評価の実行 (`predict_pam_ridge.py`)

保存済みモデルと `model_config.json` を読み込み、曲げ角度・先端力の推定、各種補正、精度評価（MAE, RMSE, $R^2$）、および結果の出力を行います。

```bash
python3 predict_pam_ridge.py
```

実行するとコンソールに評価指標（MAE, RMSE, $R^2$）が表示され、`RESULTS/` フォルダ内に推定結果のCSVと各種グラフ画像が自動保存されます。

---

## 入出力データ仕様

### 入力CSVの必須カラム
学習用・推定用CSVには以下の列が含まれている必要があります。

| カラム名 | 単位 | 説明 |
| :--- | :---: | :--- |
| `elapsed_time_s` | s | 経過時間（タイムスタンプ） |
| `pam_pressure_kPa` | kPa | PAM駆動圧力（モデル入力） |
| `passive_pam_pressure_kPa` | kPa | PAM受動圧力（モデル入力・接触判定に使用） |
| `valve_voltage_V` | V | バルブ指令電圧（モデル入力） |
| `bend_angle_deg` | deg | 鉛直基準の実測曲げ角度（学習教師データ・参照値作成用） |
| `force_N` | N | センサ軸方向の実測力（学習教師データ・参照値作成用） |

### 出力ファイル（`RESULTS/` フォルダ）
`predict_pam_ridge.py` を実行すると、対象ファイル名（`<stem>`）を接頭辞として以下の7ファイルが `RESULTS/` に出力されます。

1. `<stem>_transition_corrected.csv`: 時系列ごとの実測値、補正前後の推定値、接触状態フラグ、各種補正フラグをまとめたCSV
2. `<stem>_bend_transition_records.csv`: Bend model における異常ピーク補正の検出区間・補間値の記録
3. `<stem>_force_transition_records.csv`: Force model における異常ピーク補正の検出区間・補間値の記録
4. `<stem>_input.png`: 入力信号（駆動圧力・受動圧力・バルブ電圧）の時系列グラフ
5. `<stem>_bend_corrected.png`: 曲げ角度の推定結果グラフ（非接触区間の背景色表示・補間区間区別付き）
6. `<stem>_force_corrected.png`: 先端力の推定結果グラフ（接触区間の背景色表示・補正前後比較付き）
7. `<stem>_contact_state.png`: 受動圧力に基づく接触／非接触の判定結果グラフ