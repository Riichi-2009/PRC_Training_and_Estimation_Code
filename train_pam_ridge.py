"""
PAM PRC：
Ridge回帰 + 力補正 + 異常ピーク補正 + 先端力補正

入力：
- PAM pressure
- PAM passive pressure
- Valve voltage

接触状態の判定（力補正）：
- Force measured (training)
- PAM passive pressure (training / estimation)

Bend model：
- 非接触データのみで学習
- 推定時は非接触区間で推定

Force model：
- 接触データのみで学習
- FGP-2の実測力を、実測曲げ角度で補正したPAM先端力を教師データに使用
- 非接触時は0 N
- 負の推定値は0 Nに切り上げ（推定コード側の処理）

異常ピーク補正：
1. 駆動圧力・バルブ電圧の急激な変化を検出
2. 変化直前の推定値を保持
3. 新しい定常状態が確認されるまで待機
4. 前後の定常状態の推定値を線形補間

先端力補正：
- FGP-2の測定軸は接触面の法線方向（水平方向）と一致すると仮定
- FGP-2の測定値 = PAM先端力 × cos(曲げ角度)
- PAM先端力 = FGP-2の測定値 / cos(曲げ角度)
- 曲げ角度は鉛直方向を基準とする実測 bend_angle_deg を使用

重要：
- 学習データの元データは変更しない
- Bend modelとForce modelで学習対象を分離
"""

import numpy as np
import pandas as pd
import joblib
import json

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from datetime import datetime
from pathlib import Path


# ============================================================
# 1. 設定
# ============================================================

# ------------------------------------------------------------
# 学習用CSV
# ------------------------------------------------------------

DATA_DIR = Path("DATA/Training")

training_csv_files = [

    # 正弦波データ・力センサとの距離 35mm
    DATA_DIR / "35mm/Sine/pam_data_20261203_150600.csv",
    DATA_DIR / "35mm/Sine/pam_data_20261203_161101.csv",
    DATA_DIR / "35mm/Sine/pam_data_20261203_161529.csv",

    # 正弦波データ・力センサとの距離 40mm
    DATA_DIR / "40mm/Sine/pam_data_20261124_113610.csv",
    DATA_DIR / "40mm/Sine/pam_data_20261124_114039.csv",
    DATA_DIR / "40mm/Sine/pam_data_20261124_115419.csv",

    # 正弦波データ・力センサとの距離 50mm
    DATA_DIR / "50mm/Sine/pam_data_20261119_133123.csv",
    DATA_DIR / "50mm/Sine/pam_data_20261119_133602.csv",
    DATA_DIR / "50mm/Sine/pam_data_20261119_134036.csv",

    # 正弦波データ・力センサとの距離 60mm
    DATA_DIR / "60mm/Sine/pam_data_20261203_134556.csv",
    DATA_DIR / "60mm/Sine/pam_data_20261203_135032.csv",
    DATA_DIR / "60mm/Sine/pam_data_20261203_135454.csv",

    # 正弦波データ・力センサとの距離 65mm
    DATA_DIR / "65mm/Sine/pam_data_20261111_104454.csv",
    DATA_DIR / "65mm/Sine/pam_data_20261111_104932.csv",
    DATA_DIR / "65mm/Sine/pam_data_20261111_110301.csv",

    # 以下は力推定用

    # 400 kPa（力センサとは35mmの箇所で接触）
    DATA_DIR / "35mm/Constant/pam_data_20261126_145940.csv",
    DATA_DIR / "35mm/Constant/pam_data_20261126_150755.csv",
    DATA_DIR / "35mm/Constant/pam_data_20261126_151225.csv",

    # 400 kPa（力センサとは40mmの箇所で接触）
    DATA_DIR / "40mm/Constant/pam_data_20261203_144851.csv",
    DATA_DIR / "40mm/Constant/pam_data_20261203_145447.csv",
    DATA_DIR / "40mm/Constant/pam_data_20261203_145902.csv",

    # 400 kPa（力センサとは50mmの箇所で接触）
    DATA_DIR / "50mm/Constant/pam_data_20261203_142554.csv",
    DATA_DIR / "50mm/Constant/pam_data_20261203_143030.csv",
    DATA_DIR / "50mm/Constant/pam_data_20261203_143452.csv",

    # 400 kPa（力センサとは60mmの箇所で接触）
    DATA_DIR / "60mm/Constant/pam_data_20261203_140001.csv",
    DATA_DIR / "60mm/Constant/pam_data_20261203_140455.csv",
    DATA_DIR / "60mm/Constant/pam_data_20261203_140912.csv",

    # 400 kPa（力センサとは65mmの箇所で接触）
    DATA_DIR / "65mm/Constant/pam_data_20261113_130826.csv",
    DATA_DIR / "65mm/Constant/pam_data_20261116_114422.csv",
    DATA_DIR / "65mm/Constant/pam_data_20261124_104310.csv",

    # 以下は曲げ角度推定用

    # 0 kPa（力センサとは非接触）
    DATA_DIR / "Bend/0kPa/pam_data_20261113_130244.csv",
    DATA_DIR / "Bend/0kPa/pam_data_20261116_111218.csv",
    DATA_DIR / "Bend/0kPa/pam_data_20261116_111634.csv",

    # 150 kPa（力センサとは非接触）
    DATA_DIR / "Bend/150kPa/pam_data_20261203_155553.csv",
    DATA_DIR / "Bend/150kPa/pam_data_20261203_160000.csv",
    DATA_DIR / "Bend/150kPa/pam_data_20261203_160407.csv",

    # 200 kPa（力センサとは非接触）
    DATA_DIR / "Bend/200kPa/pam_data_20261203_154338.csv",
    DATA_DIR / "Bend/200kPa/pam_data_20261203_154746.csv",
    DATA_DIR / "Bend/200kPa/pam_data_20261203_155154.csv",

    # 300 kPa（力センサとは非接触）
    DATA_DIR / "Bend/300kPa/pam_data_20261203_153055.csv",
    DATA_DIR / "Bend/300kPa/pam_data_20261203_153503.csv",
    DATA_DIR / "Bend/300kPa/pam_data_20261203_153928.csv",

    # 400 kPa（力センサとは非接触）
    DATA_DIR / "Bend/400kPa/pam_data_20261203_151831.csv",
    DATA_DIR / "Bend/400kPa/pam_data_20261203_152238.csv",
    DATA_DIR / "Bend/400kPa/pam_data_20261203_152649.csv",
]


# ------------------------------------------------------------
# 時系列データ・入出力設定
# ------------------------------------------------------------

# 履歴点数
n_lags = 20 # points

# 測定データの時間列の名称
time_col = "elapsed_time_s"

# 測定データのモデル入力列の名称
input_cols = [
    "pam_pressure_kPa",
    "passive_pam_pressure_kPa",
    "valve_voltage_V",
]

# 測定データのモデル出力（参照値）列の名称
bend_target = "bend_angle_deg"
force_target = "force_N"

# Ridge回帰の正則化係数の探索範囲（学習時のみ使用）
# 曲げ角度モデル
alphas_bend = np.logspace(-6, 6, 25)
# 力モデル
alphas_force = np.logspace(-6, 6, 25)

# 欠損値除外後に先頭から除外する点数（観測初期の測定値の揺れによる影響を抑制するため）
discard_initial_points = 5 # points

# ------------------------------------------------------------
# モデル出力設定
# ------------------------------------------------------------

model_dir = Path("MODELS/E_4_tip_force")


# ============================================================
# 2. 接触判定の設定
# ============================================================

# ------------------------------------------------------------
# 受動圧力による接触判定（推定時も同様）
# ------------------------------------------------------------

# 受動圧力の基準となる初期値
passive_pressure_initial = 100.0  # kPa
# 初期状態とみなす受動圧力の許容幅
# 初期値 ± 10 kPa
passive_pressure_initial_tolerance = 10.0  # kPa
# 接触状態の安定判定に必要な連続サンプル数
# 100 Hzの場合、50 samples = 約0.5秒
contact_stable_samples = 10 # points
# 接触状態の受動圧力の帯域幅
# 判定区間内の最大値 - 最小値がこの値以下
passive_pressure_contact_band_width = 2.5  # kPa


# ------------------------------------------------------------
# 力の実測値による非接触判定（学習時のみ）
# ------------------------------------------------------------

# 力の実測値について、非接触判定をする下限値
force_non_contact_min = -1.0  # N
# 力の実測値について、非接触判定をする上限値
force_non_contact_max = 0.1  # N
# 判定対象となる時間窓の長さ
force_non_contact_stable_samples = 50 # points


# ------------------------------------------------------------
# FGP-2実測力からPAM先端力への角度補正
# ------------------------------------------------------------

# bend_angle_deg は鉛直方向を基準とした角度 [deg] とする
# FGP-2の測定軸が接触面の法線方向と一致することを前提とする
# F_tip = F_sensor / cos(theta)

# cos(theta) がこの値以下の場合は補正倍率が大きくなり、
# ノイズ・角度誤差が過度に増幅されるため学習を停止する
force_angle_correction_min_cos = 0.2


# ------------------------------------------------------------
# 接触・非接触判定
# ------------------------------------------------------------

# 受動圧力による接触判定（推定時も共通）
def is_non_contact(
    passive_pressure,
    initial_pressure=100.0,
    initial_tolerance=10.0,
    band_width=2.5,
    stable_samples=10
):
    """
    受動圧力を使用して接触・非接触を判定する。

    非接触条件：
    初期値付近にある場合

    接触条件：
    初期値から許容幅以上離れ、
    受動圧力の変動幅がband_width以下の状態が
    stable_samples連続した場合
    """

    # 受動圧力のデータ取得
    passive_pressure = np.asarray(passive_pressure)

    # 接触フラグの作成・初期化
    contact_mask = np.zeros(
        len(passive_pressure),
        dtype=bool
    )

    # stable_samples点ごとに接触・非接触を判定
    for i in range(
        len(passive_pressure) - stable_samples + 1
    ):
        # 判定対象となる時間窓を作成
        window = passive_pressure[
            i:i + stable_samples
        ]
        # 受動圧力が初期値付近外に存在するか判定
        is_outside_initial = np.all(
            np.abs(
                window - initial_pressure
            ) > initial_tolerance
        )
        # 受動圧力が定常状態となっているか判定
        is_stable = (
            np.max(window) - np.min(window)
            <= band_width
        )
        # 受動圧力が初期値付近外にありなおかつ、定常状態となっている場合
        if is_outside_initial and is_stable:
            # 接触判定
            contact_mask[
                i:i + stable_samples
            ] = True

    # 非接触フラグを返す
    return ~contact_mask

# 力の実測値による非接触判定（学習時のみ）
def detect_force_non_contact(
    force,
    min_force=-1.0,
    max_force=0.1,
    stable_samples=50
):
    """
    力の実測値を使用して接触・非接触を判定する。

    非接触条件：
    力の実測値が指定した範囲内に存在する場合

    接触条件：
    力の実測値が指定した範囲内に存在しない場合
    """
    # 各力の実測値が指定範囲内に存在するかどうかに関するフラグ
    force_in_range = (
        (force >= min_force)
        &
        (force <= max_force)
    )
    # 非接触フラグの作成・初期化
    force_non_contact = np.zeros(
        len(force),
        dtype=bool
    )

    # stable_samples点ごとに接触・非接触を判定
    for i in range(
        len(force) - stable_samples + 1
    ):
        # 窓内の全ての点について、力の実測値が指定範囲内に存在する場合
        if np.all(
            force_in_range[i:i + stable_samples]
        ):
            # 非接触判定
            force_non_contact[
                i:i + stable_samples
            ] = True

    # 非接触フラグを返す
    return force_non_contact


# ============================================================
# 3. 推定結果補正の設定
# ============================================================

# ------------------------------------------------------------
# 急激な変化の検出
# ------------------------------------------------------------

# 駆動圧力の1サンプルあたりの変化量
pressure_change_threshold = 25.0  # kPa/sample
# バルブ電圧の1サンプルあたりの変化量
valve_change_threshold = 0.35  # V/sample


# ------------------------------------------------------------
# 定常状態の判定
# ------------------------------------------------------------

# 定常状態の判定に使用するサンプル数
stable_samples = 50 # samples
# 定常状態と判定する駆動圧力の最大変動幅
pressure_stable_range = 5.0  # kPa
# 定常状態と判定するバルブ電圧の最大変動幅
valve_stable_range = 0.10  # V


# ------------------------------------------------------------
# 遷移区間の設定
# ------------------------------------------------------------

# 急激な変化の後、最低限待機するサンプル数
# stable_samplesより小さい値を設定する
min_transition_samples = 10 # samples
# 観測開始直後の異常ピーク補正の待機期間
min_start_transition_samples = 50 # samples


# ============================================================
# 4. Ridge回帰用時系列データ作成
# ============================================================

def create_time_series_data(data, n_lags, input_cols):

    # リッジ回帰モデルの入力
    X_raw = data[input_cols].to_numpy()

    # 履歴点数ごとに入力情報を分割格納するための配列
    X = []

    # 履歴点数ごとに分割格納
    for i in range(len(data) - n_lags + 1):

        X.append(
            X_raw[i:i + n_lags].flatten()
        )
    X = np.asarray(X)

    # 冒頭から(履歴点数-1)分だけ除外
    endpoint_data = (
        data.iloc[n_lags - 1:]
        .reset_index(drop=True)
    )
    # PRC出力
    # 学習用曲げ角度データ
    bend_Y = endpoint_data[bend_target].to_numpy()
    # 学習用力データ
    force_Y = endpoint_data[force_target].to_numpy()
    # PRC入力
    # 学習用駆動圧力データ
    pam_pressure = endpoint_data["pam_pressure_kPa"].to_numpy()
    # 学習用受動圧力データ
    passive_pressure = endpoint_data["passive_pam_pressure_kPa"].to_numpy()
    # 学習用バルブ指令電圧データ
    valve_voltage = endpoint_data["valve_voltage_V"].to_numpy()

    return (
        X,
        bend_Y,
        force_Y,
        pam_pressure,
        passive_pressure,
        valve_voltage
    )


# ============================================================
# 5. Ridge回帰モデル
# ============================================================

def create_ridge_model(n_groups, alpha_values):

    n_splits = min(5, n_groups)

    if n_splits < 2:
        raise ValueError(
            "交差検証に使用できるグループ数が不足しています。"
        )

    # 入力データの正規化 + Ridge回帰
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge())
    ])

    # 教師データの正規化 + 逆正規化
    model = TransformedTargetRegressor(
        regressor=pipeline,
        transformer=StandardScaler()
    )

    # MSE最小化則に則り、正則化パラメータαを探索
    search = GridSearchCV(
        estimator=model,
        param_grid={
            "regressor__ridge__alpha": alpha_values
        },
        scoring="neg_mean_squared_error",
        cv=GroupKFold(n_splits=n_splits),
        n_jobs=-1,
        return_train_score=True
    )

    return search


# ============================================================
# 6. 学習用データの読み込み
# ============================================================

# 履歴点数ごとのPRC入力データ
X_train_list = []
# 曲げ角度の学習用データ
bend_train_list = []
# 非接触判定配列
bend_train_mask_list = []
# 力の学習用データ
force_train_list = []
# 接触判定配列
force_train_mask_list = []
# 学習用データとして読み込むデータ数
groups_list = []

print("\n===================================")
print("学習用データの読み込み")
print("===================================")

for experiment_id, csv_file in enumerate(training_csv_files):

    path = Path(csv_file)

    data = pd.read_csv(path)

    required_cols = (
        [time_col]
        + input_cols
        + [
            bend_target,
            force_target,
        ]
    )

    # 時刻順に並べ替え
    data = data.sort_values(time_col).reset_index(drop=True)

    # 必要な列を抽出して欠損値を除外
    data = data[required_cols].dropna().reset_index(drop=True)

    # 欠損値除外後、先頭から指定点数を除外
    data = data.iloc[discard_initial_points:].reset_index(drop=True)

    if len(data) < n_lags:
        print(
            f"警告：{path.name} は有効データ数が不足しています。"
        )
        continue
    
    (
        X_file,
        bend_file,
        force_file,
        pam_pressure_file,
        passive_pressure_file,
        valve_voltage_file
    ) = create_time_series_data(
        data,
        n_lags,
        input_cols
    )

    # ========================================================
    # 接触判定
    # ========================================================

    # 受動圧力による非接触判定
    pressure_non_contact = is_non_contact(
        passive_pressure_file,
        passive_pressure_initial,
        passive_pressure_initial_tolerance,
        passive_pressure_contact_band_width,
        contact_stable_samples
    )

    # 力の実測値による非接触判定
    force_non_contact = detect_force_non_contact(
        force_file,
        force_non_contact_min,
        force_non_contact_max,
        force_non_contact_stable_samples
    )

    # いずれかを満たせば非接触
    non_contact_sample = (
        pressure_non_contact
        |
        force_non_contact
    )
    # それ以外の区間は接触判定
    contact_sample = ~non_contact_sample

    # 時系列データの終点に対応する非接触判定（曲げ角度モデル用）
    bend_train_mask_file = non_contact_sample.copy()
    # 時系列データの終点に対応する接触判定（力モデル用）
    force_train_mask_file = contact_sample.copy()

    # ========================================================
    # FGP-2実測力をPAM先端力へ変換
    # ========================================================
    # FGP-2は接触面に垂直な力成分を測定していると仮定する。
    # 図の幾何学的関係：F_sensor = F_tip * cos(theta)
    # よって教師データは F_tip = F_sensor / cos(theta) とする。
    # thetaには時系列データの終点に対応する実測曲げ角度を使用する。
    # 接触判定そのものには変換前のforce_Nを使用する。

    # 曲げ角度の実測値
    theta_rad_file = np.deg2rad(bend_file)
    # 各時刻における、cos(theta)の値
    cos_theta_file = np.cos(theta_rad_file)

    # 先端力用の配列の作成
    force_tip_file = force_file.copy()

    # 力モデル学習用データ（＝接触データ）でありなおかつ、
    # その時点におけるcos(theta)の値が有限値でないもしくは、 force_angle_correction_min_cos 以下であった場合
    # 先端力補正の対象として扱わない
    invalid_angle_mask = (
        force_train_mask_file
        & (
            ~np.isfinite(cos_theta_file)
            | (cos_theta_file <= force_angle_correction_min_cos)
        )
    )

    # 先端力補正の対象とならない値が存在した場合
    if np.any(invalid_angle_mask):
        invalid_angles = bend_file[invalid_angle_mask]
        raise ValueError(
            f"{path.name}: PAM先端力への角度補正が不安定な角度を検出しました。"
            f" cos(theta) <= {force_angle_correction_min_cos} または角度が非有限です。"
            f" 該当角度範囲: {np.nanmin(invalid_angles):.3f}～"
            f"{np.nanmax(invalid_angles):.3f} deg"
        )

    # 先端力補正（/cos(theta))を実施
    force_tip_file[force_train_mask_file] = (
        force_file[force_train_mask_file]
        / cos_theta_file[force_train_mask_file]
    )


    # ------------------------------------------------------------
    # 学習用データの更新・保存
    # ------------------------------------------------------------
    X_train_list.append(X_file)
    bend_train_list.append(bend_file)
    force_train_list.append(force_tip_file) # Force modelの教師データは、角度補正後のPAM先端力
    bend_train_mask_list.append(bend_train_mask_file)
    force_train_mask_list.append(force_train_mask_file)
    groups_list.append(
        np.full(
            len(X_file),
            experiment_id
        )
    )

    print(f"\n学習データ: {path.name}")
    print(f"  元データ数: {len(data)}")
    print(f"  時系列データ数: {len(X_file)}")
    print(f"  接触データ数: {np.sum(contact_sample)}")
    print(f"  非接触データ数: {np.sum(non_contact_sample)}")


# ============================================================
# 7. 学習データの結合
# ============================================================

X_train = np.concatenate(
    X_train_list,
    axis=0
)
bend_train = np.concatenate(
    bend_train_list,
    axis=0
)
force_train = np.concatenate(
    force_train_list,
    axis=0
)
bend_train_mask = np.concatenate(
    bend_train_mask_list,
    axis=0
)
force_train_mask = np.concatenate(
    force_train_mask_list,
    axis=0
)
groups = np.concatenate(
    groups_list,
    axis=0
)

print("\n===================================")
print("学習データ全体")
print("===================================")

print(f"全学習データ数: {len(X_train)}")
print(f"Bend model（学習対象・非接触履歴）: {np.sum(bend_train_mask)}")
print(f"Bend model（除外対象）: {np.sum(~bend_train_mask)}")
print(f"Force model（接触・角度補正後のPAM先端力）: {np.sum(force_train_mask)}")
print(f"Force model（除外・非接触）: {np.sum(~force_train_mask)}")
print(f"学習データのグループ数: {len(np.unique(groups))}")


# ============================================================
# 8. Bend model の学習
# ============================================================

print("\n===================================")
print("Bend model の学習")
print("===================================")

# ============================================================
# Bend model：非接触データのみ
# ============================================================

# PRC入力データのうち、非接触データを抽出
X_bend_train = X_train[bend_train_mask]
# 曲げ角度データのうち、非接触データを抽出
bend_train_non_contact = bend_train[bend_train_mask]
# 学習用データのうち、非接触データを含むデータを抽出
groups_bend_train = groups[bend_train_mask]
# 重複データ分を削除
unique_bend_groups = np.unique(groups_bend_train)

print(f"非接触データ数: {len(X_bend_train)}")
print(f"使用するCSV数: {len(unique_bend_groups)}")

# ------------------------------------------------------------
# 学習データの確認
# ------------------------------------------------------------

if len(X_bend_train) < 3:

    raise ValueError(
        "非接触状態の学習データが不足しています。"
    )

if len(unique_bend_groups) < 2:

    raise ValueError(
        "非接触状態のデータが含まれるCSVが2つ未満です。"
    )

# ------------------------------------------------------------
# Ridge回帰モデルの作成
# ------------------------------------------------------------

bend_model = create_ridge_model(
    n_groups=len(unique_bend_groups),
    alpha_values=alphas_bend
)

bend_model.fit(
    X_bend_train,
    bend_train_non_contact,
    groups=groups_bend_train
)

print("Bend model: 学習完了")

print(
    f"Bend best alpha: "
    f"{bend_model.best_params_['regressor__ridge__alpha']:.3e}"
)

print(
    "出力層の重みの形状:",
    bend_model.best_estimator_
    .regressor_
    .named_steps["ridge"]
    .coef_.shape
)

print(
    f"Best alpha: "
    f"{bend_model.best_params_}"
)

print(
    f"Best CV MSE: "
    f"{-bend_model.best_score_}"
)


# ============================================================
# 9. Force model の学習
# ============================================================

print("\n===================================")
print("Force model の学習")
print("===================================")

# ============================================================
# Force model：接触データのみ
# ============================================================

# PRC入力データのうち、接触データを抽出
X_force_train = X_train[force_train_mask]
# 力データのうち、接触データを抽出
force_train_contact = force_train[force_train_mask]
# 学習用データのうち、接触データを含むデータを抽出
groups_force_train = groups[force_train_mask]
# 重複データ分を削除
unique_force_groups = np.unique(groups_force_train)

print(f"接触データ数: {len(X_force_train)}")
print(f"使用するCSV数: {len(unique_force_groups)}")

# ------------------------------------------------------------
# 学習データの確認
# ------------------------------------------------------------

if len(X_force_train) < 3:

    raise ValueError(
        "接触状態の学習データが不足しています。"
    )

if len(unique_force_groups) < 2:

    raise ValueError(
        "接触状態のデータが含まれるCSVが2つ未満です。"
    )

# ------------------------------------------------------------
# Ridge回帰モデルの作成
# ------------------------------------------------------------

force_model = create_ridge_model(
    n_groups=len(unique_force_groups),
    alpha_values=alphas_force
)

force_model.fit(
    X_force_train,
    force_train_contact,
    groups=groups_force_train
)

print("Force model 学習完了")

print(
    f"Force best alpha: "
    f"{force_model.best_params_['regressor__ridge__alpha']:.3e}"
)

print(
    "出力層の重みの形状:",
    force_model.best_estimator_
    .regressor_
    .named_steps["ridge"]
    .coef_.shape
)

print(
    f"Best alpha: "
    f"{force_model.best_params_}"
)

print(
    f"Best CV MSE: "
    f"{-force_model.best_score_}"
)


# ============================================================
# 10. 学習済みモデルの保存
# ============================================================

model_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Bend model
# ------------------------------------------------------------

joblib.dump(
    bend_model.best_estimator_,
    model_dir / "bend_model.joblib"
)


# ------------------------------------------------------------
# Force model
# ------------------------------------------------------------

joblib.dump(
    force_model.best_estimator_,
    model_dir / "force_model.joblib"
)

# モデルの設定の保存
model_config = {
    "n_lags": int(n_lags),
    "time_col": time_col,
    "input_cols": input_cols,
    "bend_target": bend_target,
    "force_target": force_target,
    "passive_pressure_initial": float(passive_pressure_initial),
    "passive_pressure_initial_tolerance": float(passive_pressure_initial_tolerance),
    "passive_pressure_contact_band_width": float(passive_pressure_contact_band_width),
    "contact_stable_samples": int(contact_stable_samples),
    "pressure_change_threshold": float(pressure_change_threshold),
    "valve_change_threshold": float(valve_change_threshold),
    "stable_samples": int(stable_samples),
    "pressure_stable_range": float(pressure_stable_range),
    "valve_stable_range": float(valve_stable_range),
    "min_transition_samples": int(min_transition_samples),
    "min_start_transition_samples": int(min_start_transition_samples),
    "bend_best_alpha": float(bend_model.best_params_["regressor__ridge__alpha"]),
    "force_best_alpha": float(force_model.best_params_["regressor__ridge__alpha"]),
    "bend_training_condition": "non_contact_only",
    "force_training_condition": "contact_only",
    "force_target_definition": "PAM_tip_force_magnitude_approximated_from_single_axis_sensor",
    "force_angle_correction_formula": "force_N / cos(deg2rad(bend_angle_deg))",
    "force_angle_reference": "vertical",
    "force_angle_correction_min_cos": float(force_angle_correction_min_cos),
    "bend_training_samples": int(np.sum(bend_train_mask)),
    "force_training_samples": int(np.sum(force_train_mask)),
    "force_non_contact_min": float(force_non_contact_min),
    "force_non_contact_max": float(force_non_contact_max),
    "force_non_contact_stable_samples": int(force_non_contact_stable_samples),
    "discard_initial_points": int(discard_initial_points),
    "training_csv_files": [str(path) for path in training_csv_files],
    "saved_at": datetime.now().isoformat(timespec="seconds"),
}

with open(model_dir / "model_config.json", "w", encoding="utf-8") as f:
    json.dump(model_config, f, ensure_ascii=False, indent=2)

print("\n===================================")
print("学習済みモデルの保存完了")
print("===================================")
print(f"保存先: {model_dir.resolve()}")
print(" - bend_model.joblib")
print(" - force_model.joblib")
print(" - model_config.json")
print("Force model target: angle-corrected PAM tip force [N]")
