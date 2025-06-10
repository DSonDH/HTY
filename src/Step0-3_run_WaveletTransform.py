import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pywt
import pywt.data

sys.path.append("/home/sdh/HTY")
from data.recorded_station_codes import (
    khoa_tideObs_kr2code,
    khoa_tideObs_kr2en,
    LAT_LON_DICT_tideObservatory,
)
from data.recorded_dates_24hRange import TYPHOON


stations_kr = [
    "인천",
    "장항",
    "통영",
    "영광",
    "목포",
    "진도",
    "완도",
    "여수",
    "부산",
    "속초",
    "제주",
    "성산포",
    "서귀포",
]

years = range(2012, 2024)

img_WT_save_dir = "results/waveletTransform"
img_surge_save_dir = "results/surge"

csv_save_dir = "outputs/new_tidePred"
csv_dir = "data/model_input/2023"
csvs = os.listdir(csv_dir)

for station in stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    station_code = khoa_tideObs_kr2code[station]

    # 가정: 한 station에 여려 연도가 합쳐져서 1개 csv로 저장되어있음
    csv_name = [csv for csv in csvs if station_code in csv][0]

    # 1분간격 QC된 조위데이터
    df = pd.read_csv(f"{csv_dir}/{csv_name}", index_col="시간", encoding="cp949")
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    # FIXME: 예측조위 내가 뽑은걸로 불러와서 쓰기   
    for year in years:
        year += 1
        df_pred = pd.read_csv(
            f"{csv_save_dir}/newTidePred_{station_en}_{year}.csv",
            index_col="time",
            encoding="cp949",
        )
        df_pred.index = pd.to_datetime(df_pred.index)
        df_pred.sort_index(inplace=True)

        df_pred_feb = df_pred[df_pred.index.month == 2]


        # 시간 간격이 1분인지 확인
        time_diffs = df_pred.index.to_series().diff().dropna()
        time_diffs_feb = time_diffs.index.dt == 2

        test = time_diffs == pd.Timedelta(minutes=0)

        df_pred_true = df_pred.iloc[1:][test.values]

        df_pred["예측조위"] = df_pred["예측조위"].fillna(np.nan)

        df = df.join(df_pred["예측조위"], how="left")

    station_code = khoa_tideObs_kr2code[station]
    lat, lon = LAT_LON_DICT_tideObservatory[station_code]

    # 해일고 시기: 11년 중 residual이 2sigma 이상인 기간
    df["residual"] = df["조위"] - df["예측조위"]

    # TODO: qc는 어떻게 하는게 좋은지
    df["residual"][df["residual"] <= -300.0] = np.nan  # -300cm 이하의 값은 NaN으로 처리

    sigma = df["residual"].std()
    df["surge"] = df["residual"] >= 2 * sigma
    # TODO: 절댓값은 포함 안하는게 맞으려나 ... ?
    # 물리적으로, 파동은 높아졌다 하면 낮아지는것도 심해지긴 함.
    # 근데 침수를 고려하면 음의 잔차는 의미가 없는거고 ...

    print(f"surge ratio for {station_en}: {df['surge'].sum() / len(df):.2%}")

    # TODO: 2일 간격으로 볼건지? 일단 모델 입력자료를 2일로 해가꼬 2일이 기준이긴 함.
    # 모델 입력자료를 2일로 한 이유는 lagging 길수록 성능이 좋아져서, 그러나 결측에 의한 샘플 손실도 늘어서 trade off로 2일 정함
    # 선행연구 (국내논문)에서는 며칠 봤는지?

    # 모든 surge 가 true인 시점의 전후 2일 총 4일을 가시화
    # window = pd.Timedelta(days=2)
    # visualized_ranges = []

    # for surge_time in df.index[df["surge"]]:
    #     start_time = surge_time - window
    #     end_time = surge_time + window

    #     # 이전에 시각화한 구간과 겹치면 skip
    #     if any((start_time < vr[1]) and (end_time > vr[0]) for vr in visualized_ranges):
    #         continue

    #     visualized_ranges.append((start_time, end_time))

    #     segment = df.loc[start_time:end_time]
    #     if len(segment) == 0:
    #         continue

    #     t = (segment.index - segment.index[0]).total_seconds().values
    #     signal = segment["residual"].values
    #     # residual 시계열 가시화
    #     plt.figure(figsize=(10, 6))
    #     plt.plot(t, signal, label="Residual")
    #     plt.axhline(y=2 * sigma, color="r", linestyle="--", label="2σ Surge Threshold")
    #     plt.axhline(y=-2 * sigma, color="r", linestyle="--")
    #     plt.title(f"Surge Event at {station_en} on {surge_time}")
    #     plt.xlabel("Time")
    #     plt.ylabel("Residual [cm]")
    #     plt.legend()
    #     plt.grid()

    #     # x축 tick 갯수를 5개로 제한
    #     ax = plt.gca()
    #     ticks = np.linspace(t[0], t[-1], 5)
    #     ticklabels = [
    #         (segment.index[0] + pd.Timedelta(seconds=val)).strftime("%Y-%m-%d %H:%M:%S")
    #         for val in ticks
    #     ]
    #     ax.set_xticks(ticks)
    #     ax.set_xticklabels(
    #         ticklabels,
    #         ha="center",
    #         fontsize=10,
    #     )

    #     plt.tight_layout()
    #     plt.savefig(f"{img_surge_save_dir}/{station_en}_surge_{surge_time}.png")
    #     plt.close()

    # continue

    # wavelet transform start!!!!
    window = pd.Timedelta(days=2)
    used_ranges = []
    for surge_time in df.index[df["surge"]]:
        start_time = surge_time - window
        end_time = surge_time

        # 이전에 시각화한 구간과 겹치면 skip
        if any((start_time < vr[1]) and (end_time > vr[0]) for vr in used_ranges):
            continue

        used_ranges.append((start_time, end_time))

        signal = df.loc[start_time:end_time]
        if len(signal) == 0:
            continue

        # 2. Continuous Wavelet Transform 수행
        scales = np.arange(1, 128)
        waveletname = "cmor"  # Complex Morlet wavelet
        coefficients, frequencies = pywt.cwt(
            signal, scales, waveletname, sampling_period=1 / 100
        )

        plt.figure(figsize=(10, 6))

        plt.subplot(2, 1, 1)
        plt.plot(t, signal)
        plt.title("Original Signal")
        plt.xlabel("Time [s]")
        plt.ylabel("Amplitude")

        plt.subplot(2, 1, 2)
        plt.imshow(
            np.abs(coefficients),
            extent=[0, 1, 1, 128],
            cmap="jet",
            aspect="auto",
            vmax=np.abs(coefficients).max(),
            vmin=0,
        )
        plt.title("Wavelet Transform (Scalogram)")
        plt.ylabel("Scale")
        plt.xlabel("Time [s]")

        plt.tight_layout()
        plt.savefig(f"{img_WT_save_dir}/{station_en}_wavelet_transform.png")
        plt.close()

    # # 1. 시계열 데이터 생성 (합성된 신호)
    # t = np.linspace(0, 1, 400, endpoint=False)
    # signal = np.sin(2 * np.pi * 7 * t)
    # # + np.sin(2 * np.pi * 13 * t)
    # # + np.cos(2 * np.pi * 13 * t)
    # # signal[100:120] += 2  # 이상점 삽입

    # # 2. Continuous Wavelet Transform 수행
    # scales = np.arange(1, 128)
    # waveletname = "cmor"  # Complex Morlet wavelet
    # coefficients, frequencies = pywt.cwt(
    #     signal, scales, waveletname, sampling_period=1 / 100
    # )

    # # 3. 결과 시각화
    # plt.figure(figsize=(10, 6))

    # # 원시 신호
    # plt.subplot(2, 1, 1)
    # plt.plot(t, signal)
    # plt.title("Original Signal")
    # plt.xlabel("Time [s]")
    # plt.ylabel("Amplitude")

    # # Wavelet Scalogram
    # plt.subplot(2, 1, 2)
    # plt.imshow(
    #     np.abs(coefficients),
    #     extent=[0, 1, 1, 128],
    #     cmap="jet",
    #     aspect="auto",
    #     vmax=np.abs(coefficients).max(),
    #     vmin=0,
    # )
    # plt.title("Wavelet Transform (Scalogram)")
    # plt.ylabel("Scale")
    # plt.xlabel("Time [s]")

    # plt.tight_layout()
    # plt.savefig(f"{img_save_dir}/{station_en}_wavelet_transform.png")
    # plt.close()
