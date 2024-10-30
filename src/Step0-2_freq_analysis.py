import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append("/home/sdh/HTY")
from data.recorded_latlon import LAT_LON_DICT_tideObservatory
from data.recorded_station_codes import khoa_tideObs_kr2code, khoa_tideObs_kr2en
from scipy.fft import fft, ifft, fftfreq


class LowPassFilter(object):
    """cut-off frequency보다 작은 주파수를 통과시키는 필터"""

    def __init__(self, cut_off_freqency, ts):
        # cut_off_freqency: 차단 주파수
        # ts: 주기

        self.ts = ts
        self.cut_off_freqency = cut_off_freqency
        self.tau = 1 / (2 * np.pi * self.cut_off_freqency)
        self.prev_data = 0.0

    def filter(self, data):
        val = (self.ts * data + self.tau * self.prev_data) / (self.tau + self.ts)
        self.prev_data = val
        return val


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

years = range(2013, 2024)

img_save_dir = "results/residual_천문조성분없애기"
csv_save_dir = "data/model_input/2023/tidePred_revised"
csv_dir = "data/model_input/2023"
csvs = os.listdir(csv_dir)
csvs_2012 = os.listdir(f"{csv_dir}/2012")

for station in stations_kr:
    # 가정: 한 station에 여려 연도가 합쳐져서 1개 csv로 저장되어있음
    csv_name = [csv for csv in csvs if station in csv][0]
    csv_name_2012 = [csv for csv in csvs_2012 if station in csv][0]

    # 1분간격 QC된 조위데이터
    df_original = pd.read_csv(
        f"{csv_dir}/{csv_name}", index_col="시간", encoding="cp949"
    )
    df_original.index = pd.to_datetime(df_original.index)

    # 2012년 따로 불러서 합치기
    df_2012 = pd.read_csv(
        f"{csv_dir}/2012/{csv_name_2012}", index_col="시간", encoding="cp949"
    )
    df_2012.index = pd.to_datetime(df_2012.index)
    df_2012.rename(columns={"조위(cm)": "조위"}, inplace=True)

    df_original = pd.concat([df_2012, df_original])
    df_original.sort_index(inplace=True)

    for year in years:
        start_t_str = f"{year}-01-01 00:00:00"  # 369일로 돌리는게 정석임
        end_t_str = (pd.to_datetime(start_t_str) + pd.DateOffset(days=369)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        if end_t_str not in df_original.index:
            end_t_str = f"{year}-12-31 23:59:00"

        obs_1y = df_original[start_t_str:end_t_str]
        obs_1y.index = pd.to_datetime(obs_1y.index)

        # ==============================================================
        # 실제로잘 맞는지 확인하려고 obs랑 비교하고자 함

        # 전후 가시화해서 주기성분 잘 없어졌는지 확인하고자 함
        residual = obs_1y["조위"] - obs_1y["예측조위"]
        residual.interpolate(method="time", inplace=True)
        residual.dropna(inplace=True)

        # 푸리에 변환을 통해 주파수 영역으로 변환
        residual_freq = fft(residual.values)
        # Sampling rate is 1 minute, so the sampling interval is 1/60 hours
        sampling_interval = 1 / 60
        freqs = fftfreq(len(residual_freq), sampling_interval)

        # 성분 제거
        cut_low, cut_high = 1 / (60 * 14), 1 / (60 * 12)  # FIXME:
        threshold = 1 / (60 * 5)  # FIXME:
        filtered_freq = residual_freq.copy()
        filtered_freq[(freqs < -threshold) | (freqs > threshold)] = 0
        # filtered_freq[(freqs >= cut_low) & (freqs <= cut_high)] = 0
        # filtered_freq[(freqs <= -cut_low) & (freqs >= -cut_high)] = 0

        # 제거된 주파수 대역 신호만 추출
        removed_band_freq = residual_freq - filtered_freq
        removed_signal = ifft(removed_band_freq).real
        removed_signal = pd.DataFrame(
            removed_signal, index=residual.index, columns=["Residual_filtered"]
        )

        # Extract each month and save to jpg
        print("\n drawing each month start!")
        for month in range(1, 13):
            monthly_residual = residual[residual.index.month == month]
            monthly_residual_after = removed_signal[removed_signal.index.month == month]

            fig, ax0 = plt.subplots(figsize=(17, 3), nrows=1, sharex=True)
            t_month = monthly_residual.index.to_pydatetime()

            ax0.plot(t_month, monthly_residual_after, label="Residual_new", color="C2")
            ax0.plot(
                t_month,
                monthly_residual,
                label="Residual_before",
                color="gray",
                linestyle="--",
            )
            fig.legend(loc="upper right")
            fig.suptitle(
                f"{khoa_tideObs_kr2en[station]} {year} Month:{month}, Residual Min: {monthly_residual.min():.2f}, Max: {monthly_residual.max():.2f}"
            )
            ax0.set_ylim([monthly_residual.min() - 0.1, monthly_residual.max() + 0.1])
            plt.savefig(f"{img_save_dir}/fft_{station}_{year}_month_{month:02d}.jpg")
            plt.close(fig)
