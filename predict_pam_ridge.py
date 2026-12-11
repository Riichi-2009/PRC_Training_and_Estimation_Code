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
- 推定精度比較用の参照値についても、先端力への変換を適用
- 過去方向の入力情報のみで変化・定常状態を判定する
- オフライン解析では確認後に過去区間を補間する
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. 描画設定
# ============================================================

# グラフ等推定結果の保存先
output_dir = Path("RESULTS")

# グラフの一部分のみを表示させたい場合は、Trueとする
CUT_FIGURE = False
# 描画する時間範囲
FIGURE_START_TIME = 100.0 # s
FIGURE_END_TIME = 200.0 # s

# 凡例を表示させたい場合は、Trueとする
LEGEND_SHOW = True
# 凡例をグラフ外に表示さあせたい場合は、Trueとする
LEGEND_OUTSIDE = False
# 凡例を配置する位置
LEGEND_LOCATION = "upper left"
# グラフ右側に凡例を配置する場合の余白
LEGEND_RIGHT_MARGIN = 0.78

# グラフのタイトル位置に関する変数
TITLE_BEND_FORCE = -0.32
TITLE_CONSTANT = -0.6
TITLE_INPUT = 0.01

# グラフのフォントサイズ
plt.rcParams["font.size"] = 16

# PAM駆動圧力の配色
PAM_PRESSURE_CLR = "#1565C0"
# PAM受動圧力の配色
PAM_PASSIVE_CLR = "#2E7D32"
# バルブ指令電圧の配色
VALVE_VOLTAGE_CLR = "#EF6C00"

# 非接触区間の配色
NON_CONTACT_CLR = "#90CAF9"
# 接触区間の配色
CONTACT_CLR = "#FFCC80"

# 実測値の配色
MEASURED_CLR = "#2E7D32"
# 推定結果の配色
ESTIMATION_CLR = "#7B1FA2"
# 補正前の推定結果の配色
RAW_ESTIMATION_CLR = "#808080"
# 先端力参照値用の配色
REFERENCE_CLR = "#D84315"

# 接触・非接触状態判定の配色
DETECTION_CLR = "#FF7272"

# ============================================================
# 2. 推定用CSV
# ============================================================

DATA_DIR = Path("DATA/Estimation")

prediction_csv_file = (
    # DATA_DIR / "30mm/pam_data_20261119_140322.csv"
    # DATA_DIR / "40mm_Reference/pam_data_20261124_114522.csv"
    DATA_DIR / "45mm/pam_data_20261203_144134.csv"
    # DATA_DIR / "50mm_Reference/pam_data_20261119_134533.csv"
    # DATA_DIR / "55mm/pam_data_20261203_141623.csv"
    # DATA_DIR / "65mm_Reference/pam_data_20261111_113025.csv"
    # DATA_DIR / "70mm/pam_data_20261119_144248.csv"
    # DATA_DIR / "Grabbing/pam_data_20261125_171445.csv"
)

# ============================================================
# 3. 推定に使用するモデルの選択
# ============================================================

model_dir = Path("MODELS/E_4_tip_force")

# ============================================================
# 4. 各種設定（学習時にモデルで設定済み）
# ============================================================

# ------------------------------------------------------------
# 時系列データ・入出力設定
# ------------------------------------------------------------

n_lags = 20 # points
time_col = "elapsed_time_s"
input_cols = [
    "pam_pressure_kPa",
    "passive_pam_pressure_kPa",
    "valve_voltage_V",
]
bend_target = "bend_angle_deg"
force_target = "force_N"
discard_initial_points = 5 # points

# ------------------------------------------------------------
# 接触判定の設定
# ------------------------------------------------------------

passive_pressure_initial = 100.0 # kPa
passive_pressure_initial_tolerance = 10.0 # kPa
contact_stable_samples = 10 # points
passive_pressure_contact_band_width = 2.5 # kPa
force_non_contact_min = -1.0 # N
force_non_contact_max = 0.1 # N
force_non_contact_stable_samples = 50 # points

# ------------------------------------------------------------
# 推定結果補正の設定
# ------------------------------------------------------------

pressure_change_threshold = 25.0  # kPa/sample
valve_change_threshold = 0.35  # V/sample
stable_samples = 50 # points
pressure_stable_range = 5.0  # kPa
valve_stable_range = 0.10  # V
min_transition_samples = 10 # points
min_start_transition_samples = 50 # samples
force_angle_correction_min_cos = 0.2


# ============================================================
# 5. Ridge回帰用時系列データ作成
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
    # 参照値用曲げ角度データ
    bend_Y = endpoint_data[bend_target].to_numpy()
    # 参照値用力データ
    force_Y = endpoint_data[force_target].to_numpy()
    # PRC入力
    # 推定用駆動圧力データ
    pam_pressure = endpoint_data["pam_pressure_kPa"].to_numpy()
    # 推定用受動圧力データ
    passive_pressure = endpoint_data["passive_pam_pressure_kPa"].to_numpy()
    # 推定用バルブ指令電圧データ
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
# 6. 推定結果補正関数（異常ピーク補正）
# ============================================================

# 異常ピーク補正
def detect_and_correct_transitions(
    time,
    pressure,
    valve,
    prediction,
    pressure_threshold,
    valve_threshold,
    stable_samples,
    pressure_stable_range,
    valve_stable_range,
    min_transition_samples=10,
    min_start_transition_samples=50
):
    """
    急激な入力変化を検出し、推定結果を線形補間する。

    predictionにはNaNを許容する。

    処理の流れ：
    1. 駆動圧力・バルブ指令電圧の急変を検出
    2. 遷移開始直前の最後の有効な推定値を取得
    3. 新しい定常状態を検出
    4. 定常状態における有効な推定値の平均を取得
    5. 前後の推定値を線形補間

    新しい定常状態が確認できない場合：
    遷移開始直前の推定値を最後まで保持する。

    注意：
    定常状態の検出には現在までの入力情報のみを使用する。
    オフライン処理では、検出後に遷移区間を補間する。
    """

    # タイムスタンプ
    time = np.asarray(time, dtype=float)
    # 駆動圧力データ
    pressure = np.asarray(pressure, dtype=float)
    # バルブ指令電圧データ
    valve = np.asarray(valve, dtype=float)
    # 曲げ角度・力の推定結果
    prediction = np.asarray(prediction, dtype=float)

    n = len(prediction)

    # --------------------------------------------------------
    # 入力検証
    # --------------------------------------------------------

    if not (
        len(time) == len(pressure) == len(valve) == n
    ):
        raise ValueError(
            "各データの長さが一致していません。"
        )

    if stable_samples < 2:
        raise ValueError(
            "stable_samplesは2以上にしてください。"
        )

    if min_transition_samples < 1:
        raise ValueError(
            "min_transition_samplesは1以上にしてください。"
        )

    if min_transition_samples >= stable_samples:
        raise ValueError(
            "min_transition_samplesはstable_samplesより小さくしてください。"
        )

    if min_start_transition_samples < 0:
        raise ValueError(
            "min_start_transition_samplesは0以上にしてください。"
        )

    if not (
        np.all(np.isfinite(time))
        and np.all(np.isfinite(pressure))
        and np.all(np.isfinite(valve))
    ):
        raise ValueError(
            "時間・圧力・バルブ電圧にNaNまたはinfが含まれています。"
        )

    if np.any(np.isinf(prediction)):
        raise ValueError(
            "推定値にinfが含まれています。"
        )

    # --------------------------------------------------------
    # 補正用配列
    # --------------------------------------------------------

    # 補正結果格納用配列
    corrected = prediction.copy()
    # 急激な入力変化の開始フラグ
    transition_start_flag = np.zeros(
        n, dtype=bool
    )
    # 急激な入力変化のフラグ
    transition_flag = np.zeros(
        n, dtype=bool
    )
    # 補正完了を伝えるフラグ
    steady_confirmed_flag = np.zeros(
        n, dtype=bool
    )
    # 測定開始直後の補正スキップに関するフラグ
    initial_correction_skipped_flag = np.zeros(
        n, dtype=bool
    )

    # 補正の適用記録格納用配列
    transition_records = []

    # --------------------------------------------------------
    # 急激な変化の検出
    # --------------------------------------------------------

    # 先頭が0から始まる、PAM駆動圧力に関する差分配列
    pressure_diff = np.abs(
        np.diff(pressure, prepend=pressure[0])
    )
    # 先頭が0から始まる、バルブ指令電圧に関する差分配列
    valve_diff = np.abs(
        np.diff(valve, prepend=valve[0])
    )
    # 1サンプルあたりのPAM駆動圧力・バルブ指令電圧の値の変化量が、
    # それぞれpressure_threshold, valve_threshold以上であった場合、
    # PAMの姿勢の急激な変化として検出する
    # PAM姿勢の急激な変化に関するフラグ
    trigger = (
        (pressure_diff >= pressure_threshold)
        |
        (valve_diff >= valve_threshold)
    )
    trigger[0] = False

    # --------------------------------------------------------
    # 定常状態の判定
    # --------------------------------------------------------

    def is_steady_state(start, end):

        # 判定区間内のPAM駆動圧力
        p = pressure[start:end + 1]
        # 判定区間内のバルブ指令電圧
        v = valve[start:end + 1]

        # 各データの最大値 - 最小値の算出
        pressure_range = np.max(p) - np.min(p)
        valve_range = np.max(v) - np.min(v)

        # 各データの最大値 - 最小値が、
        # それぞれpressure_stable_range, valve_stable_range以下であれば、
        # 定常状態と判定（Trueを返す）
        return (
            pressure_range <= pressure_stable_range
            and
            valve_range <= valve_stable_range
        )

    # --------------------------------------------------------
    # 初期区間の補正スキップ
    # --------------------------------------------------------

    skip_end = min(min_start_transition_samples, n)
    # 測定開始直後の補正スキップに関するフラグの更新
    initial_correction_skipped_flag[:skip_end] = True
    # PAM姿勢の急激な変化に関するフラグの更新
    trigger[:skip_end] = False
    # 異常ピーク補正はskip_endサンプル以降で実施
    i = skip_end

    # --------------------------------------------------------
    # 通常の遷移区間処理
    # --------------------------------------------------------

    while i < n:

        # PAM姿勢の急激な変化が見られない箇所についてはスキップ
        if not trigger[i]:
            i += 1
            continue

        # PAM姿勢の急激な変化が検知された点におけるインデックス
        transition_start = i
        # 急激な入力変化の開始フラグの更新
        transition_start_flag[transition_start] = True

        # ----------------------------------------------------
        # 遷移開始直前の最後の有効な推定値を取得
        # ----------------------------------------------------

        # ゼロでない、遷移開始前の推定結果インデックスを取得
        previous_candidates = np.flatnonzero(
            np.isfinite(
                corrected[:transition_start]
            )
        )

        # 遷移開始以前に有効な推定値が存在しない場合についても、処理をスキップ
        if len(previous_candidates) == 0:

            # デバッグ用
            transition_records.append({
                "transition_start_index": transition_start,
                "transition_end_index": transition_start,

                "transition_start_time": time[transition_start],
                "transition_end_time": time[transition_start],

                "old_prediction": np.nan,
                "new_prediction": np.nan,

                "status": "previous_prediction_not_available",
            })

            i += 1
            continue

        # 遷移開始直前の最後の有効な推定値のインデックスを取得
        previous_index = previous_candidates[-1]
        # 遷移開始直前の最後の有効な推定値を取得
        old_prediction = corrected[previous_index]

        # ----------------------------------------------------
        # 次の定常状態を探索
        # ----------------------------------------------------

        # 次の定常状態探索は、
        # 遷移開始後、min_transition_samplesだけ待機後に開始する
        # 探索の際の時間窓の長さは、stable_samples
        search_start = (
            transition_start
            + min_transition_samples
            + stable_samples
            - 1
        )

        # 次の定常状態が検出された点におけるインデックス
        steady_end = None
        # 次の定常状態における有効な推定値の平均値
        new_prediction = np.nan

        for j in range(search_start, n):

            # 探索用時間窓の設定（過去の記録を遡る形で参照）
            window_start = j - stable_samples + 1

            # 入力が定常状態か確認（定常状態であればTrueを返す）
            # 定常状態でなければ、処理をスキップ
            if not is_steady_state(window_start, j):
                continue

            # 定常状態における推定値を取得
            steady_prediction = prediction[window_start:j + 1]
            # 定常状態における有効な推定値のみを抽出
            steady_prediction = steady_prediction[np.isfinite(steady_prediction)]

            # 推定値がすべてNaNの場合、処理をスキップ
            if len(steady_prediction) == 0:
                continue

            # 次の定常状態が検出された点におけるインデックスの更新
            steady_end = j
            # 次の定常状態における有効な推定値の平均値を算出
            new_prediction = np.mean(steady_prediction)
            # 次の定常状態探索処理を抜ける
            break

        # ----------------------------------------------------
        # 新しい定常状態が最後まで確認されなかった場合
        # ----------------------------------------------------

        if steady_end is None:

            # 遷移開始直前の推定値を最後まで保持する
            corrected[transition_start:] = old_prediction
            # 急激な入力変化のフラグの更新
            transition_flag[transition_start:] = True

            # デバッグ用
            transition_records.append({
                "transition_start_index": transition_start,
                "transition_end_index": n - 1,

                "transition_start_time": time[transition_start],
                "transition_end_time": time[-1],

                "old_prediction": old_prediction,
                "new_prediction": np.nan,

                "status": "steady_state_not_detected",
            })

            break

        # ----------------------------------------------------
        # 線形補間（急激な入力の変化直前 - 次の定常状態）
        # ----------------------------------------------------

        # 遷移開始直前の最後の有効な推定値を観測した時間
        t_start = time[previous_index]
        # 次の定常状態が検出された点を観測した時間
        t_end = time[steady_end]

        if t_end <= t_start:
            raise ValueError(
                "時間データが正しくありません。"
            )

        # 線形補間の対象となる時間配列を取得
        interpolation_time = time[previous_index:steady_end + 1]

        # 線形補間の実行
        ratio = (
            (interpolation_time - t_start)
            /
            (t_end - t_start)
        )

        interpolated = (
            old_prediction
            +
            ratio * (new_prediction - old_prediction)
        )

        # 推定結果の更新
        corrected[previous_index:steady_end + 1] = interpolated

        # ----------------------------------------------------
        # フラグ
        # ----------------------------------------------------

        # 急激な入力変化のフラグの更新
        transition_flag[transition_start:steady_end + 1] = True
        # 補正完了を伝えるフラグの更新
        steady_confirmed_flag[steady_end] = True

        # ----------------------------------------------------
        # 遷移記録
        # ----------------------------------------------------

        transition_records.append({
            "transition_start_index": transition_start,
            "transition_end_index": steady_end,

            "transition_start_time": time[transition_start],
            "transition_end_time": time[steady_end],

            "old_prediction": old_prediction,
            "new_prediction": new_prediction,

            "status": "completed",
        })

        # ----------------------------------------------------
        # 次のPAM姿勢の急激な変化を探索
        # ----------------------------------------------------

        i = steady_end + 1

    return (
        corrected,
        transition_start_flag,
        transition_flag,
        steady_confirmed_flag,
        initial_correction_skipped_flag,
        transition_records,
    )


# ============================================================
# 7. 保存済みモデル・設定の読み込み
# ============================================================

with open(model_dir / "model_config.json", "r", encoding="utf-8") as f:
    model_config = json.load(f)

# 学習時の設定を読み込み、学習時と推定時の条件を一致させる
n_lags = int(model_config["n_lags"])
time_col = model_config["time_col"]
input_cols = model_config["input_cols"]
bend_target = model_config["bend_target"]
force_target = model_config["force_target"]
discard_initial_points = int(model_config["discard_initial_points"])
# 受動圧力による非接触判定
passive_pressure_initial = float(model_config["passive_pressure_initial"])
passive_pressure_initial_tolerance = float(model_config["passive_pressure_initial_tolerance"])
contact_stable_samples = int(model_config["contact_stable_samples"])
passive_pressure_contact_band_width = float(model_config["passive_pressure_contact_band_width"])
# 力センサによる非接触判定
force_non_contact_min = float(model_config["force_non_contact_min"])
force_non_contact_max = float(model_config["force_non_contact_max"])
force_non_contact_stable_samples = int(model_config["force_non_contact_stable_samples"])
# 異常ピーク補正に関する設定
pressure_change_threshold = float(model_config["pressure_change_threshold"])
valve_change_threshold = float(model_config["valve_change_threshold"])
stable_samples = int(model_config["stable_samples"])
pressure_stable_range = float(model_config["pressure_stable_range"])
valve_stable_range = float(model_config["valve_stable_range"])
min_transition_samples = int(model_config["min_transition_samples"])
min_start_transition_samples = int(model_config["min_start_transition_samples"])
# 先端力変換に関する設定
force_angle_correction_min_cos = float(model_config["force_angle_correction_min_cos"])
# 曲げ角度モデルの読み込み
bend_model_path = model_dir / "bend_model.joblib"
print("Loading Bend model:", bend_model_path.resolve())
bend_model = joblib.load(bend_model_path)
print("Loaded model type:", type(bend_model))
# 力モデルの読み込み
force_model_path = model_dir / "force_model.joblib"
print("Loading Force model:", force_model_path.resolve())
force_model = joblib.load(force_model_path)
print("Loaded model type:", type(force_model))

print("\n===================================")
print("保存済みモデルの読み込み完了")
print("===================================")
print(f"Bend alpha : {model_config['bend_best_alpha']}")
print(f"Force alpha: {model_config['force_best_alpha']}")
print(f"モデル保存日時: {model_config['saved_at']}")

# ============================================================
# 8. 推定用CSVの読み込み（学習用コード「6. 学習用データの読み込み」と同様）
# ============================================================

prediction_path = Path(prediction_csv_file)
prediction_data = pd.read_csv(prediction_path)

required_cols = (
    [time_col]
    + input_cols
    + [
        bend_target,
        force_target,
    ]
)

# 時刻順に並べ替え
prediction_data = prediction_data.sort_values(time_col).reset_index(drop=True)

# 必要な列を抽出して欠損値を除外
prediction_data = prediction_data[required_cols].dropna().reset_index(drop=True)

# 欠損値除外後、先頭から指定点数を除外
prediction_data = prediction_data.iloc[discard_initial_points:].reset_index(drop=True)

if len(prediction_data) < n_lags:

    raise ValueError(
        f"推定用データが不足しています。"
        f"必要サンプル数: {n_lags}, "
        f"実際のサンプル数: {len(prediction_data)}"
    )

# サンプリング間隔の確認
dt = np.diff(prediction_data[time_col].to_numpy())
print(f"サンプリング間隔の最大値: {np.max(dt):.4f} s")
if np.any(dt <= 0):

    raise ValueError(
        "時刻データに重複または不正な並びがあります。"
    )

print("\n===================================")
print("推定用データ")
print("===================================")

print(f"ファイル: {prediction_path.name}")
print(f"有効データ数: {len(prediction_data)}")
print(
    f"欠損値除外後の先頭除外点数: "
    f"{discard_initial_points} points"
)

(
    X_prediction,
    Y_bend_measured,
    Y_force_measured,
    pam_pressure_prediction,
    passive_pressure_prediction,
    valve_prediction
) = create_time_series_data(
    prediction_data,
    n_lags,
    input_cols
)


# ============================================================
# 9. 接触状態の判定（推定時は、受動圧力のみによる判定）
# ============================================================

# 受動圧力による接触判定（学習時も共通）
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


# ------------------------------------------------------------
# 受動圧力による非接触判定
# ------------------------------------------------------------

pressure_non_contact = (
    is_non_contact(
        passive_pressure_prediction,
        passive_pressure_initial,
        passive_pressure_initial_tolerance,
        passive_pressure_contact_band_width,
        contact_stable_samples
    )
)

# 受動圧力値のみで非接触判定
non_contact_prediction = pressure_non_contact
# それ以外の区間は接触判定
contact_prediction = ~non_contact_prediction

# 時系列データの終点に対応する非接触判定（曲げ角度モデル用）
bend_prediction_mask_file = non_contact_prediction.copy()
# 時系列データの終点に対応する接触判定（力モデル用）
force_prediction_mask_file = contact_prediction.copy()

print(f"\n元データ数: {len(prediction_data)}")
print(f"  時系列データ数: {len(X_prediction)}")
print(f"  接触データ数: {np.sum(contact_prediction)}")
print(f"  非接触データ数: {np.sum(non_contact_prediction)}")

# ============================================================
# 10. Bend model: 曲げ角度推定
# ============================================================

print("\n===================================")
print("Bend model による推定")
print("===================================")

# 推定結果格納用配列の初期化（NaN）
Y_bend_raw = np.full(len(X_prediction), np.nan)
# 非接触データのみを用いてRidge推定
Y_bend_raw[bend_prediction_mask_file] = bend_model.predict(X_prediction[bend_prediction_mask_file])

print("Bend model: 推定完了")

print(
    f"推定対象（非接触）: "
    f"{np.sum(bend_prediction_mask_file)} samples"
)

print(
    f"推定対象外（接触）: "
    f"{np.sum(~bend_prediction_mask_file)} samples"
)


# ============================================================
# 11. Force model: 力推定
# ============================================================

print("\n===================================")
print("Force model による推定")
print("===================================")

# 推定結果格納用配列の初期化（zero）
Y_force_raw = np.zeros(len(X_prediction))
# 接触データのみを用いてRidge推定
if np.any(force_prediction_mask_file):
    Y_force_raw[force_prediction_mask_file] = force_model.predict(X_prediction[force_prediction_mask_file])
# 負の推定値を0Nにクランプ
Y_force_raw = np.maximum(Y_force_raw, 0.0)

print("Force model: 推定完了")

print(
    f"推定対象（接触）: "
    f"{np.sum(force_prediction_mask_file)} samples"
)

print(
    f"推定対象外（非接触）: "
    f"{np.sum(~force_prediction_mask_file)} samples"
)


# ============================================================
# 12. 推定時刻
# ============================================================

time_prediction = prediction_data[time_col].to_numpy()[n_lags - 1:]
time_axis = time_prediction - time_prediction[0]


# ============================================================
# 13. 推定結果の補正
# ============================================================

print("\n===================================")
print("推定結果の遷移区間補正")
print("===================================")


# ------------------------------------------------------------
# Bend model: 異常ピーク補正
# ------------------------------------------------------------

(
    Y_bend_transition_corrected,
    bend_transition_start,
    bend_transition_flag,
    bend_steady_flag,
    bend_initial_correction,
    bend_transition_records
) = detect_and_correct_transitions(
    time_axis,
    pam_pressure_prediction,
    valve_prediction,
    Y_bend_raw,
    pressure_change_threshold,
    valve_change_threshold,
    stable_samples,
    pressure_stable_range,
    valve_stable_range,
    min_transition_samples,
    min_start_transition_samples
)

# 線形補間の実行
Y_bend_corrected = (
    pd.Series(Y_bend_transition_corrected)
    .interpolate(
        method="linear",
        limit_area="inside"
    )
    .to_numpy()
)

# 異常ピーク補正に伴い、補完されたサンプル数
bend_transition_interpolated_count = np.sum(
    bend_transition_flag
    &
    np.isfinite(Y_bend_transition_corrected)
)

# 接触区間において、線形補間されたサンプル数
bend_remaining_interpolated_count = np.sum(
    ~np.isfinite(Y_bend_transition_corrected)
    &
    np.isfinite(Y_bend_corrected)
)

print("Bend model: 異常ピーク補正完了")

print(
    f"異常ピーク補正の回数: "
    f"{sum(r['status'] in ('completed', 'steady_state_not_detected') for r in bend_transition_records)}"
)
print(
    f"異常ピーク補正による補完: "
    f"{bend_transition_interpolated_count} samples"
)
print(
    f"曲げ角度モデル推定対象外区間の線形補間: "
    f"{bend_remaining_interpolated_count} samples"
)
print(
    f"各種補正・補間後の有効推定値: "
    f"{np.sum(np.isfinite(Y_bend_corrected))} samples"
)

# ------------------------------------------------------------
# Bend model: 初期・末尾の推定対象外区間を評価対象外とする
# ------------------------------------------------------------

# 有効なBend推定値のインデックスを取得
valid_bend_indices = np.flatnonzero(np.isfinite(Y_bend_corrected))

if len(valid_bend_indices) == 0:
    raise ValueError(
        "Bend modelの有効な推定値が存在しません。"
    )

# 最初と最後の有効推定値の位置
first_valid_bend_index = valid_bend_indices[0]
last_valid_bend_index = valid_bend_indices[-1]

# 初期・末尾の評価対象外サンプル数
initial_invalid_count = first_valid_bend_index
final_invalid_count = (
    len(Y_bend_corrected) - 1 - last_valid_bend_index
)

# 最初から最後の有効推定値までを評価対象範囲とする
bend_evaluation_mask = (
    (np.arange(len(Y_bend_corrected)) >= first_valid_bend_index)
    &
    (np.arange(len(Y_bend_corrected)) <= last_valid_bend_index)
)

print("Bend model: 初期・末尾区間の評価対象外処理完了")

print(
    f"最初の有効推定値 index: "
    f"{first_valid_bend_index}"
)
print(
    f"最初の有効推定値 time: "
    f"{time_axis[first_valid_bend_index]:.3f} s"
)
print(
    f"初期評価対象外サンプル数: "
    f"{initial_invalid_count}"
)
print(
    f"最後の有効推定値 index: "
    f"{last_valid_bend_index}"
)
print(
    f"最後の有効推定値 time: "
    f"{time_axis[last_valid_bend_index]:.3f} s"
)
print(
    f"末尾評価対象外サンプル数: "
    f"{final_invalid_count}"
)

# ------------------------------------------------------------
# 初期・末尾区間を除いた範囲にNaNが残っていないか確認
# ------------------------------------------------------------

unresolved_nan_mask = (
    bend_evaluation_mask
    & ~np.isfinite(Y_bend_corrected)
)
unresolved_nan_indices = np.flatnonzero(unresolved_nan_mask)

print("Bend model: 補間後の推定結果の有効性確認")

print(
    f"評価対象範囲内の残存NaN数: "
    f"{len(unresolved_nan_indices)}"
)

if len(unresolved_nan_indices) > 0:
    raise ValueError(
        "初期・末尾の評価対象外区間を除いても、"
        "Bend modelの推定値にNaNが残っています。"
        "遷移補正および線形補間を確認してください。"
    )


# ------------------------------------------------------------
# Force model: 異常ピーク補正
# ------------------------------------------------------------

(
    Y_force_corrected,
    force_transition_start,
    force_transition_flag,
    force_steady_flag,
    force_initial_correction,
    force_transition_records
) = detect_and_correct_transitions(
    time_axis,
    pam_pressure_prediction,
    valve_prediction,
    Y_force_raw,
    pressure_change_threshold,
    valve_change_threshold,
    stable_samples,
    pressure_stable_range,
    valve_stable_range,
    min_transition_samples,
    min_start_transition_samples
)

# 最終的な外力は負にならないようにする
Y_force_corrected = np.maximum(
    Y_force_corrected,
    0.0
)

# 非接触状態では必ず0 N
Y_force_corrected[~force_prediction_mask_file] = 0.0


# ============================================================
# 14. 実測曲げ角度を用いたPAM先端力の参照値作成
# ============================================================

# 参照値格納用配列の初期化（NaN）
Y_force_reference_tip = np.full(len(Y_force_measured),np.nan,dtype=float)

# 実測曲げ角度と実測力が有効な区間を参照値作成対象とする
force_reference_mask = (
    np.isfinite(Y_bend_measured)
    & np.isfinite(Y_force_measured)
)

if np.any(force_reference_mask):

    # 実測曲げ角度を取得（deg）
    theta_reference_deg = (Y_bend_measured[force_reference_mask])
    # 実測曲げ角度を取得（rad）
    theta_reference_rad = np.deg2rad(theta_reference_deg)
    # 実測曲げ角度のcos値を取得
    cos_theta_reference = np.cos(theta_reference_rad)

    # 実測曲げ角度のcos値が、force_angle_correction_min_cos以下の場合
    if np.any(
        cos_theta_reference <= force_angle_correction_min_cos
    ):
        raise ValueError(
            "参照値作成対象の実測曲げ角度において、"
            "余弦が設定した下限値以下になっています。"
        )

    # 実測力を実測曲げ角度で補正し、先端力の参照値を作成
    Y_force_reference_tip[force_reference_mask] = (
        Y_force_measured[force_reference_mask]
        / cos_theta_reference
    )

print("Force: 実測曲げ角度による先端力の参照値作成完了")

print(
    f"先端力の参照値を作成したサンプル数: "
    f"{np.sum(force_reference_mask)}"
)


# ============================================================
# 15. 補正結果の確認
# ============================================================

def print_transition_records(records, model_name, unit):

    print(f"\n========== {model_name} ==========")

    print(
        f"検出された遷移回数: "
        f"{sum(r['status'] in ('completed', 'steady_state_not_detected') for r in records)}"
    )

    for event_id, record in enumerate(records, start=1):

        print(f"\n遷移 {event_id}")
        print(
            f"開始時刻: "
            f"{record['transition_start_time']:.3f} s"
        )
        print(
            f"終了時刻: "
            f"{record['transition_end_time']:.3f} s"
        )
        if np.isfinite(record["old_prediction"]):

            print(
                f"変化前の推定値: "
                f"{record['old_prediction']:.3f} {unit}"
            )
        else:

            print("変化前の推定値: 取得できませんでした")

        if np.isfinite(record["new_prediction"]):

            print(
                f"変化後の推定値: "
                f"{record['new_prediction']:.3f} {unit}"
            )
        else:

            print("変化後の推定値: 取得できませんでした")

        print(f"状態: {record['status']}")


# 各モデルについて、異常ピーク補正適用の有無等をログに表示
print_transition_records(
    bend_transition_records,
    "Bend model",
    "deg"
)
print_transition_records(
    force_transition_records,
    "Force model",
    "N"
)


# ============================================================
# 16. 推定精度評価関数
# ============================================================

def evaluate_prediction(
    measured,
    predicted,
    title
):
    """
    参照値と推定値を
    - MAE: Mean Absolute Error (平均絶対誤差)
    - RMSE: Root Mean Squared Error (二乗平均平方根誤差)
    - R2: R-squared (決定係数)
    各スコアを用いて比較。
    推定精度を評価する。
    """

    mae = mean_absolute_error(
        measured,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            measured,
            predicted
        )
    )

    r2 = r2_score(
        measured,
        predicted
    )

    print(f"\n[{title}]")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return mae, rmse, r2


# ============================================================
# 17. 推定精度の評価
# ============================================================

print("\n===================================")
print("推定精度の評価")
print("===================================")


# ------------------------------------------------------------
# 評価対象マスクの作成
# ------------------------------------------------------------

# Bend model
# 非接触区間のみ（補正前）
bend_non_contact_evaluation_mask = (
    bend_prediction_mask_file
    & bend_evaluation_mask
    & np.isfinite(Y_bend_raw)
    & np.isfinite(Y_bend_measured)
)

# Bend model
# 全区間（補正後）
bend_all_evaluation_mask = (
    bend_evaluation_mask
    & np.isfinite(Y_bend_corrected)
    & np.isfinite(Y_bend_measured)
)

# Force model
# 接触区間のみ（補正前）
force_contact_evaluation_mask = (
    force_prediction_mask_file
    & force_reference_mask
    & np.isfinite(Y_force_raw)
    & np.isfinite(Y_force_reference_tip)
)

# Force model
# 全区間（補正後）
force_all_evaluation_mask = (
    force_reference_mask
    & np.isfinite(Y_force_corrected)
    & np.isfinite(Y_force_reference_tip)
)

print("\n========== Bend model : Non-contact only ==========")

if np.sum(bend_non_contact_evaluation_mask) >= 2:

    evaluate_prediction(
        Y_bend_measured[bend_non_contact_evaluation_mask],
        Y_bend_raw[bend_non_contact_evaluation_mask],
        "Bend : 補正前・非接触区間"
    )
else:

    print("警告：評価可能な非接触データが不足しています。")


print("\n========== Bend model : Corrected ==========")

if np.sum(bend_all_evaluation_mask) >= 2:

    evaluate_prediction(
        Y_bend_measured[bend_all_evaluation_mask],
        Y_bend_corrected[bend_all_evaluation_mask],
        "Bend : 異常ピーク補正・線形補間後"
    )
else:

    print("警告：補正後の評価可能なデータが不足しています。")


print("\n========== Force model : Contact only ==========")

if np.sum(force_contact_evaluation_mask) >= 2:

    evaluate_prediction(
        Y_force_reference_tip[force_contact_evaluation_mask],
        Y_force_raw[force_contact_evaluation_mask],
        "Force : 補正前・接触区間"
    )

    evaluate_prediction(
        Y_force_reference_tip[force_contact_evaluation_mask],
        Y_force_corrected[force_contact_evaluation_mask],
        "Force : 補正後・接触区間"
    )
else:

    print("警告：評価可能な接触データが不足しています。")


print("\n========== Force model : All valid intervals ==========")

if np.sum(force_all_evaluation_mask) >= 2:

    evaluate_prediction(
        Y_force_reference_tip[force_all_evaluation_mask],
        Y_force_raw[force_all_evaluation_mask],
        "Force : 補正前・全有効区間"
    )

    evaluate_prediction(
        Y_force_reference_tip[force_all_evaluation_mask],
        Y_force_corrected[force_all_evaluation_mask],
        "Force : 補正後・全有効区間"
    )
else:

    print("警告：評価可能なForceデータが不足しています。")


# ============================================================
# 18. 推定結果CSVの保存
# ============================================================

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

result = pd.DataFrame({
    "elapsed_time_s": time_prediction,
    "pam_pressure_kPa": pam_pressure_prediction,
    "passive_pam_pressure_kPa": passive_pressure_prediction,
    "valve_voltage_V": valve_prediction,
    "contact_state": contact_prediction.astype(int),
    "bend_raw_evaluation_target": bend_evaluation_mask.astype(int),
    "bend_evaluation_target": bend_all_evaluation_mask.astype(int),
    "bend_non_contact_evaluation_target": bend_non_contact_evaluation_mask.astype(int),
    "force_reference_valid": np.isfinite(Y_force_reference_tip).astype(int),
    "force_evaluation_target": force_all_evaluation_mask.astype(int),
    "force_contact_evaluation_target": force_contact_evaluation_mask.astype(int),

    "bend_angle_measured_deg": Y_bend_measured,
    "bend_angle_raw_deg": Y_bend_raw,
    "bend_angle_transition_corrected_deg": Y_bend_transition_corrected, # 異常ピーク補正後
    "bend_angle_corrected_deg": Y_bend_corrected, # 接触区間線形補間後
    "bend_transition_start": bend_transition_start.astype(int), # 異常ピーク補正関連
    "bend_transition_state": bend_transition_flag.astype(int), # 異常ピーク補正関連
    "bend_steady_state_confirmed": bend_steady_flag.astype(int), # 異常ピーク補正関連
    "bend_initial_correction_skipped": bend_initial_correction.astype(int), # 異常ピーク補正関連

    "force_measured_N": Y_force_measured,
    "force_reference_tip_N": Y_force_reference_tip,
    "force_raw_N": Y_force_raw,
    "force_corrected_N": Y_force_corrected, # 異常ピーク補正後
    "force_transition_start": force_transition_start.astype(int), # 異常ピーク補正関連
    "force_transition_state": force_transition_flag.astype(int), # 異常ピーク補正関連
    "force_steady_state_confirmed": force_steady_flag.astype(int), # 異常ピーク補正関連
    "force_initial_correction_skipped": force_initial_correction.astype(int), # 異常ピーク補正関連
})

output_csv = (
    output_dir
    / f"{prediction_path.stem}_transition_corrected.csv"
)

result.to_csv(output_csv, index=False)

print(
    f"\n推定結果CSVを保存しました: {output_csv}"
)


# ============================================================
# 19. 遷移区間の記録をCSV保存
# ============================================================

# Bend model
bend_transition_df = pd.DataFrame(bend_transition_records)

bend_transition_csv = (
    output_dir
    / f"{prediction_path.stem}_bend_transition_records.csv"
)

bend_transition_df.to_csv(bend_transition_csv, index=False)

# Force model
force_transition_df = pd.DataFrame(force_transition_records)

force_transition_csv = (
    output_dir
    / f"{prediction_path.stem}_force_transition_records.csv"
)

force_transition_df.to_csv(force_transition_csv, index=False)

print(
    f"遷移記録CSVを保存しました: {bend_transition_csv}, {force_transition_csv}"
)


# ============================================================
# 20. グラフ描画関数設定
# ============================================================
# ------------------------------------------------------------
# 描画用データの抽出
# ------------------------------------------------------------

if CUT_FIGURE:

    figure_mask = (
        (time_axis >= FIGURE_START_TIME)
        &
        (time_axis <= FIGURE_END_TIME)
    )
else:

    figure_mask = np.ones(
        len(time_axis),
        dtype=bool
    )

# 描画対象の時刻
time_plot = time_axis[figure_mask]

if len(time_plot) == 0:
    raise ValueError(
        "指定した描画時間範囲にデータがありません。"
    )

# 描画範囲の確認
print("\n========== Figure range ==========")

print(
    f"描画時間: "
    f"{time_plot[0]:.2f} - {time_plot[-1]:.2f} s"
)
print(
    f"描画サンプル数: {len(time_plot)}"
)


# ------------------------------------------------------------
# 共通凡例設定関数
# ------------------------------------------------------------

def set_figure_legend(fig, axes):

    if not isinstance(axes, (list, tuple, np.ndarray)):
        axes = [axes]

    for ax in axes:

        if LEGEND_OUTSIDE:
            ax.legend(
                loc=LEGEND_LOCATION,
                bbox_to_anchor=(1.02, 1.0),
                borderaxespad=0.0
            )
        else:
            ax.legend()

    if LEGEND_OUTSIDE:
        fig.tight_layout(
            rect=[0, 0, LEGEND_RIGHT_MARGIN, 1]
        )
    else:
        fig.tight_layout()


# ------------------------------------------------------------
# 接触・非接触区間の背景色表示
# ------------------------------------------------------------

def add_state_background(
    ax,
    time,
    state_mask,
    color,
    alpha=0.20
):
    """
    state_maskがTrueとなる連続区間に背景色を表示する。
    """

    # タイムスタンプ
    time = np.asarray(time, dtype=float)
    # 接触・非接触状態に関するマスク
    state_mask = np.asarray(state_mask, dtype=bool)
    if len(time) != len(state_mask):
        raise ValueError(
            "時刻データと状態判定データの長さが一致しません。"
        )
    if len(time) == 0:
        return

    # 各サンプルごとの時間的な範囲を求める
    if len(time) >= 2:

        midpoints = (
            time[:-1] + time[1:]
        ) / 2

        time_edges = np.concatenate([
            [time[0] - (time[1] - time[0]) / 2],
            midpoints,
            [time[-1] + (time[-1] - time[-2]) / 2]
        ])
    else:

        time_edges = np.array([
            time[0] - 0.005,
            time[0] + 0.005
        ])

    # Trueとなる連続区間の開始・終了位置を取得
    changes = np.diff(
        np.concatenate([
            [False],
            state_mask,
            [False]
        ]).astype(int)
    )
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    # 各区間に背景色を表示
    for start, end in zip(starts, ends):

        ax.axvspan(
            time_edges[start],
            time_edges[end],
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=0
        )


# ============================================================
# 21. 入力信号のグラフ
# ============================================================

fig_input, axes_input = plt.subplots(
    3,
    1,
    figsize=(14, 11),
    sharex=True
)

# ------------------------------------------------------------
# 駆動圧力
# ------------------------------------------------------------

axes_input[0].plot(
    time_plot,
    pam_pressure_prediction[figure_mask],
    color=PAM_PRESSURE_CLR,
    linewidth=0.9,
    label="PAM Active Pressure"
)
axes_input[0].set_ylabel("Pressure [kPa]")
axes_input[0].set_title("Active Pressure")
axes_input[0].grid(True)


# ------------------------------------------------------------
# 受動圧力
# ------------------------------------------------------------

axes_input[1].plot(
    time_plot,
    passive_pressure_prediction[figure_mask],
    color=PAM_PASSIVE_CLR,
    linewidth=0.9,
    label="PAM Passive Pressure"
)
axes_input[1].set_ylabel("Pressure [kPa]")
axes_input[1].set_title("Passive Pressure")
axes_input[1].grid(True)


# ------------------------------------------------------------
# バルブ電圧
# ------------------------------------------------------------

axes_input[2].plot(
    time_plot,
    valve_prediction[figure_mask],
    color=VALVE_VOLTAGE_CLR,
    linewidth=0.9,
    label="Valve Voltage"
)
axes_input[2].set_ylabel("Voltage [V]")
axes_input[2].set_xlabel("Time [s]")
axes_input[2].set_title("Valve Voltage")
axes_input[2].grid(True)

# 全体タイトルを一番下に配置
fig_input.suptitle(
    "PAM Input Signals",
    y=TITLE_INPUT
)

if LEGEND_SHOW:
    set_figure_legend(fig_input, axes_input)
else:
    fig_input.tight_layout()

input_graph_path = (
    output_dir
    / f"{prediction_path.stem}_input.png"
)

fig_input.savefig(
    input_graph_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"入力信号グラフを保存しました: {input_graph_path}")


# ============================================================
# 22. 曲げ角度の推定結果
# ============================================================

fig_bend, ax_bend = plt.subplots(
    figsize=(14, 5)
)

# 曲げ角度測定値データ
measured_plot = Y_bend_measured[figure_mask]
# 補正前の曲げ角度推定データ
raw_plot = Y_bend_raw[figure_mask]
# 異常ピーク補正後の曲げ角度推定データ
transition_corrected_plot = Y_bend_transition_corrected[figure_mask]
# 異常ピーク補正・接触区間補間後の曲げ角度推定データ
corrected_plot = Y_bend_corrected[figure_mask]
# 異常ピーク補正対象データのフラグ
transition_flag_plot = bend_transition_flag[figure_mask]
# 推定対象（非接触データ）のフラグ
non_contact_plot = bend_prediction_mask_file[figure_mask]

# 非接触区間の背景色
add_state_background(
    ax=ax_bend,
    time=time_plot,
    state_mask=non_contact_plot,
    color=NON_CONTACT_CLR,
    alpha=0.22
)

# 実測値
ax_bend.plot(
    time_plot,
    measured_plot,
    color=MEASURED_CLR,
    linewidth=1.2,
    label="Measured"
)

# Ridgeによる推定：実線
bend_ridge_mask = (
    np.isfinite(raw_plot)
    & ~transition_flag_plot
)
ax_bend.plot(
    time_plot,
    np.where(
        bend_ridge_mask,
        raw_plot,
        np.nan
    ),
    color=ESTIMATION_CLR,
    linewidth=1.5,
    linestyle="-",
    label="Estimated (Ridge)"
)

# 異常ピーク補正：点線
bend_transition_mask = (
    transition_flag_plot
    & np.isfinite(transition_corrected_plot)
)
ax_bend.plot(
    time_plot,
    np.where(
        bend_transition_mask,
        transition_corrected_plot,
        np.nan
    ),
    color=ESTIMATION_CLR,
    linewidth=1.5,
    linestyle=":",
    label="Estimated (Transition Correction)"
)

# 接触区間の線形補間：破線
bend_interpolated_mask = (
    ~np.isfinite(transition_corrected_plot)
    & np.isfinite(corrected_plot)
)
ax_bend.plot(
    time_plot,
    np.where(
        bend_interpolated_mask,
        corrected_plot,
        np.nan
    ),
    color=ESTIMATION_CLR,
    linewidth=1.5,
    linestyle="--",
    label="Estimated (Linear Interpolation)"
)

ax_bend.set_ylabel("Bend angle [deg]")
ax_bend.set_xlabel("Time [s]")
ax_bend.set_title("Bend Angle Estimation", y=TITLE_BEND_FORCE)
if LEGEND_SHOW:
    set_figure_legend(fig_bend, ax_bend)
ax_bend.grid(True)

bend_graph_path = (
    output_dir
    / f"{prediction_path.stem}_bend_corrected.png"
)

fig_bend.savefig(
    bend_graph_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"曲げ角度グラフを保存しました: {bend_graph_path}")


# ============================================================
# 23. 力の推定結果
# ============================================================

fig_force, ax_force = plt.subplots(
    figsize=(14, 5)
)

# 力測定値データ
measured_plot = Y_force_measured[figure_mask]
# 補正前の力推定データ
raw_plot = Y_force_raw[figure_mask]
# 力補正・異常ピーク補正後の力推定データ
corrected_plot = Y_force_corrected[figure_mask]
# 先端力変換後の力参照値データ
reference_plot = Y_force_reference_tip[figure_mask]
# 推定対象（接触データ）のフラグ
contact_plot = force_prediction_mask_file[figure_mask]

# 接触区間を薄いオレンジ色で表示
add_state_background(
    ax=ax_force,
    time=time_plot,
    state_mask=contact_plot,
    color=CONTACT_CLR,
    alpha=0.22
)

# 先端力変換前の力実測値
ax_force.plot(
    time_plot,
    measured_plot,
    color=MEASURED_CLR,
    linewidth=1.0,
    label="Measured (Sensor axis)"
)

# Ridgeによる推定：補正前
ax_force.plot(
    time_plot,
    raw_plot,
    color=RAW_ESTIMATION_CLR,
    alpha=0.55,
    linewidth=0.8,
    label="Ridge raw"
)

# Ridgeによる推定：補正後
ax_force.plot(
    time_plot,
    corrected_plot,
    color=ESTIMATION_CLR,
    linewidth=1.5,
    label="Corrected"
)

# 先端力変換後の参照値
ax_force.plot(
    time_plot,
    reference_plot,
    color=REFERENCE_CLR,
    linewidth=1.2,
    linestyle="--",
    label="Reference (Tip force)"
)

ax_force.set_ylabel("Force [N]")
ax_force.set_xlabel("Time [s]")
ax_force.set_title("Force Estimation", y=TITLE_BEND_FORCE)
if LEGEND_SHOW:
    set_figure_legend(fig_force, ax_force)
ax_force.grid(True)

force_graph_path = (
    output_dir
    / f"{prediction_path.stem}_force_corrected.png"
)

fig_force.savefig(
    force_graph_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"外力グラフを保存しました: {force_graph_path}")


# ============================================================
# 24. 接触状態のグラフ
# ============================================================

fig_contact, ax_contact = plt.subplots(
    figsize=(14, 4)
)

ax_contact.step(
    time_plot,
    contact_prediction[figure_mask].astype(int),
    color=DETECTION_CLR,
    where="post",
    linewidth=1,
    label="Contact state"
)

ax_contact.set_ylabel("Contact state")
ax_contact.set_yticks([0, 1])
ax_contact.set_yticklabels([
    "Non-contact",
    "Contact"
])
ax_contact.set_xlabel("Time [s]")
ax_contact.set_title("Contact / Non-contact Detection", y=TITLE_CONSTANT)
if LEGEND_SHOW:
    set_figure_legend(fig_contact, ax_contact)
ax_contact.grid(True)

contact_graph_path = (
    output_dir
    / f"{prediction_path.stem}_contact_state.png"
)

fig_contact.savefig(
    contact_graph_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"接触状態グラフを保存しました: {contact_graph_path}")


# ============================================================
# 25. 完了
# ============================================================

print("\n===================================")
print("すべての処理が完了しました")
print("===================================")

print(f"出力フォルダ: {output_dir.resolve()}")

print("\n保存ファイル：")
print(f"1. {output_csv.name}")
print(f"2. {bend_transition_csv.name}")
print(f"3. {force_transition_csv.name}")
print(f"4. {input_graph_path.name}")
print(f"5. {bend_graph_path.name}")
print(f"6. {force_graph_path.name}")
print(f"7. {contact_graph_path.name}")

# plt.show()
# plt.close("all")
