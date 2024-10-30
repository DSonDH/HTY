import os
import sys
import utide
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append("/home/sdh/HTY")
from data.recorded_latlon import LAT_LON_DICT_tideObservatory
from data.recorded_station_codes import khoa_tideObs_kr2code, khoa_tideObs_kr2en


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

years = range(2012, 2024)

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

    station_code = khoa_tideObs_kr2code[station]
    lat, lon = LAT_LON_DICT_tideObservatory[station_code]

    for year in years:
        start_t_str = f"{year}-01-01 00:00:00"  # 369일로 돌리는게 정석임
        end_t_str = (pd.to_datetime(start_t_str) + pd.DateOffset(days=369)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        if end_t_str not in df_original.index:
            end_t_str = f"{year}-12-31 23:59:00"

        obs_past369 = df_original[start_t_str:end_t_str]
        obs_past369.index = pd.to_datetime(obs_past369.index)

        # start analysis
        coef = utide.solve(  # TODO: 이게 fitting이 덜된건지, reconstruct가 잘못된건지 확인해야함
            obs_past369.index,
            obs_past369["조위"],
            lat=lat,
            nodal=False,
            method="ols",  # ols (default), robust (ols랑 거의 같은데 시간은 배로 걸림)
            trend=False,
            conf_int="linear",  # MC
            Rayleigh_min=0.95,  # default 1 ..  (이것도 바꿔봤자 의미는 없는듯)
        )

        idx_targetTime = obs_past369.index + pd.DateOffset(years=1)
        idx_targetTime = idx_targetTime[idx_targetTime.year == year + 1]
        # components = ["M2", "S2", "K1", "O1"]  # 4대분조
        # components = ["M2", "S2", "N2", "K2", "2N2", "MU2", "NU2", "L2", "T2"]  # 반일주조 성분
        # components = ["K1", "O1", "P1", "Q1", "OO1", "M1", "J1"]  # 일주조 성분
        # components = ["M2", "S2", "N2", "K2", "2N2", "MU2", "NU2", "L2", "T2", "K1", "O1", "P1", "Q1", "OO1", "M1", "J1"]  # 반일주조 + 일주조 성분
        components = None  # 반일주조, 일주조 성분 다 넣으면 유사해지지만 결국 residual은 원래대로 수렴할 뿐.
        # 따라서 residual에 주파수분석을통해서 12시간 성분을 따로 빼는 작업을 수행해야함

        tide_targetTime = utide.reconstruct(
            idx_targetTime, coef, verbose=False, constit=components
        )

        # utide 예측결과
        predTide = pd.DataFrame(
            {
                "time": tide_targetTime.t_in,
                "predTide": tide_targetTime.h,
            }
        )

        # save the tidePred results
        predTide.to_csv(
            csv_save_dir + f"/newTidePred_{station}_{year + 1}.csv", index=False
        )

        if year == 2023:  # 2024년 obs를 따로 수집 안했으므로...
            continue

        # ==============================================================
        # 실제로잘 맞는지 확인하려고 obs랑 비교하고자 함
        obs_targetTime = df_original.loc[idx_targetTime]

        # 전후 가시화해서 주기성분 잘 없어졌는지 확인하고자 함
        residual = obs_targetTime["조위"] - tide_targetTime.h
        residual_before = obs_targetTime["조위"] - obs_targetTime["예측조위"]

        # tide_targetTime에 filtering하는건 아무 의미가 없고, residual에 filtering하고
        # 다시 tidePred를 산출해야함.
        # apply low pass filter to the tide_targetTime
        # LPF = LowPassFilter(13 * 60, 1)  # remove high frequency components
        # residual_filtered = LPF.filter(residual)
        residual_filtered = residual

        # Extract each month and save to jpg
        print("\n drawing each month start!")
        for month in range(1, 13):
            monthly_data = obs_targetTime[obs_targetTime.index.month == month]
            monthly_residual = residual_filtered[obs_targetTime.index.month == month]
            monthly_tidePred = monthly_data["조위"] - monthly_residual
            monthly_residual_before = residual_before[
                obs_targetTime.index.month == month
            ]

            fig, (ax0, ax1, ax2) = plt.subplots(figsize=(17, 5), nrows=3, sharex=True)
            t_month = monthly_data.index.to_pydatetime()

            ax0.plot(t_month, monthly_data["조위"], label="Observations", color="C0")
            ax1.plot(t_month, monthly_tidePred, label="Prediction", color="C1")
            ax2.plot(t_month, monthly_residual, label="Residual", color="C2")
            ax2.plot(
                t_month,
                monthly_residual_before,
                label="Residual_before",
                color="gray",
                linestyle="--",
            )
            fig.legend(loc="upper right")
            fig.suptitle(
                f"{khoa_tideObs_kr2en[station]} {year + 1} Month:{month}, Residual Min: {monthly_residual.min():.2f}, Max: {monthly_residual.max():.2f}"
            )
            ax0.set_ylim(
                [monthly_data["조위"].min() - 0.1, monthly_data["조위"].max() + 0.1]
            )
            ax1.set_ylim([monthly_tidePred.min() - 0.1, monthly_tidePred.max() + 0.1])
            ax2.set_ylim([monthly_residual.min() - 0.1, monthly_residual.max() + 0.1])
            plt.savefig(
                f"{img_save_dir}/utide_{station}_{year + 1}_month_{month:02d}.jpg"
            )
            plt.close(fig)

        # # draw whole year
        # plt.ioff()
        # print("\n drawing start!")

        # t = obs_targetTime.index.to_pydatetime()
        # fig, ax0 = plt.subplots(figsize=(17, 5), nrows=1, sharex=True)
        # ax0.plot(t, residual, label="Residual", color="C2")
        # ax0.plot(
        #     t, residual_before, label="Residual_before", color="gray", linestyle="--"
        # )
        # fig.legend(ncol=1, loc="upper center")
        # plt.savefig(f"{img_save_dir}/utide_{station}_{year + 1}.png")
        # plt.close(fig)
