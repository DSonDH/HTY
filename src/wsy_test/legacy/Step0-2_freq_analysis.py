import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append("/home/sdh/HTY")
from data.recorded_station_codes import (
    LAT_LON_DICT_tideObservatory,
    khoa_tideObs_kr2code,
    khoa_tideObs_kr2en,
)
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
        cut_low, cut_high = 1 / (60 * 14), 1 / (60 * 12)  # FIXME
        threshold = 1 / (60 * 5)  # FIXME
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

        # # ==============================================================
        # # 천문조 성분 제거를 FFT로 대체하는 것은 원리적으로 가능하지만, 실제로는 UTide와 같은 조석 해석 패키지가 더 정확하게 천문조 성분(주기, 위상, 진폭 등)을 분리합니다.
        # # FFT는 신호의 모든 주파수 성분을 일괄적으로 분해하지만, 조석은 특정 주기(예: M2, S2 등)에 해당하는 성분만 제거해야 하므로, FFT만으로는 정확한 성분 분리가 어렵고, 위상 정보도 손실될 수 있습니다.
        # # 만약 FFT로 특정 주파수 대역(예: 12시간, 24시간 등)을 notch filter 등으로 제거하고 싶다면 아래와 같이 구현할 수 있습니다.

        # # 예시: 12시간, 24시간 성분 제거 (notch filter 방식)

        # def remove_tidal_constituents_fft(signal, dt, periods_hours=None):
        #     """
        #     Remove both semidiurnal and diurnal tidal constituents using FFT.
        #     periods_hours: list of periods (in hours) to remove.
        #     If None, removes common semidiurnal and diurnal constituents.
        #     """
        #     # Default: include major semidiurnal and diurnal tidal periods
        #     if periods_hours is None:
        #         # Semidiurnal: M2 (12.42h), S2 (12.00h), N2 (12.66h), K2 (11.97h)
        #         # Diurnal: K1 (23.93h), O1 (25.82h), P1 (24.07h), Q1 (26.87h)
        #         # # 67개 분조의 주기(단위: 시간)
        #         # periods_hours = [
        #         #     12.42, 12.00, 23.93, 0.9973, 25.82, 24.07, 11.97, 12.87, 6.21, 26.87,
        #         #     12.04, 12.66, 6.10, 12.90, 12.00, 12.02, 8.18, 23.10, 27.55, 327.86, 13.66, 14.77,
        #         # ]
        #         # # periods_hours = [12.42, 12.00, 12.66, 11.97, 23.93, 25.82, 24.07, 26.87]

        #         ...

        #     signal = np.nan_to_num(signal, nan=0.0)
        #     n = len(signal)
        #     freqs = fftfreq(n, d=dt / 3600)  # dt: 초 단위, freqs: 1/시간
        #     fft_vals = fft(signal)

        #     # for period in periods_hours:
        #     #     target_freq = 1 / period
        #     #     mask = (np.abs(freqs - target_freq) < 1e-1) | (
        #     #         np.abs(freqs + target_freq) < 1e-1
        #     #     )
        #     #     fft_vals[mask] = 0

        #     mask = (np.abs(freqs) >= 0.3) & (np.abs(freqs) <= 2)
        #     fft_vals[mask] = 0
        #     filtered = np.real(ifft(fft_vals))
        #     return filtered

        # # 적용 예시
        # dt_seconds = 60  # 1분 간격
        # values = obs_targetTime["조위"].values
        # smth = remove_tidal_constituents_fft(values, dt_seconds)
        # # residual_fft = obs_targetTime["조위"] - smth
        # residual_fft = smth

        # RMSE_fft = np.sqrt(np.sum(residual_fft**2) / len(residual_fft)).round(2)
        # # residual_fft가 천문조 성분이 제거된 결과입니다.

        # # residual_new, residual_fft 같이 그리고 저장
        # fig, ax = plt.subplots(figsize=(12, 4))
        # ax.plot(
        #     obs_targetTime.index, obs_targetTime["조위"], label="Tide_obs", color="gray"
        # )
        # ax.plot(
        #     obs_targetTime.index, residual_new, label="Residual_new (UTide)", color="C1"
        # )
        # ax.plot(
        #     obs_targetTime.index,
        #     residual_fft,
        #     label="Residual_fft (FFT)",
        #     color="C2",
        #     alpha=0.7,
        # )
        # ax.set_title(
        #     f"{station_en} {year+1} Residuals: UTide vs FFT\nRMSE_new={RMSE_new:.2f}, RMSE_fft={RMSE_fft:.2f}"
        # )
        # ax.set_ylabel("Residual (cm)")
        # ax.legend()
        # plt.tight_layout()
        # plt.savefig(f"results/utide_fft/residual_compare_{station_en}_{year+1}.jpg")
        # plt.close(fig)

        # continue

        # # 참고: 실제 조석 해석(UTide 등)은 천문조의 위상, 진폭, 천문 인자까지 반영하므로, 연구/실무에서는 UTide 방식이 더 권장됩니다.
        # # ==============================================================
