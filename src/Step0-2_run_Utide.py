import os
import sys
import utide
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append('/home/sdh/HTY')
from data.recorded_latlon import LAT_LON_DICT_tideObservatory
from data.recorded_station_codes import khoa_tideObs_kr2code

# TODO: 차장님 조언으로는 phase shift시키는게 좀 귀찮아질 수 있다고 함.
# 직접 1년치 뽑은거 1달씩 보면서 제대로 되었는지 확인해야함.
# 13개 모든 지점 별로, 11년 각각 .... ㅠㅠ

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

csv_dir = "data/model_input/2023"
csvs = os.listdir(csv_dir)
for station in stations_kr:
    # 가정: 한 station에 여려 연도가 합쳐져서 1개 csv로 저장되어있음
    csv_name = [csv for csv in csvs if station in csv][0]

    # 1분간격 QC된 조위데이터
    df_original = pd.read_csv(f"{csv_dir}/{csv_name}", index_col="시간", encoding="cp949")

    station_code = khoa_tideObs_kr2code[station]
    lat, lon = LAT_LON_DICT_tideObservatory[station_code]

    for year in years:
        start_t_str = f"{year}-01-01 00:00:00"
        end_t_str = f"{year}-12-31 23:59:00"
        freq = "1min"
        interval = 60

        obs = df_original[start_t_str:end_t_str]
        obs.index = pd.to_datetime(obs.index)

        # start analysis
        coef = utide.solve(
            obs.index,
            obs["조위"],
            lat=37.451,
            nodal=False,
            method="ols",  # ols (default), robust (ols랑 거의 같은데 시간은 배로 걸림)
            trend=False,
            conf_int="linear",  # MC
            Rayleigh_min=0.95,  # default 1 ..  (이것도 바꿔봤자 의미는 없는듯)
        )

        # print(coef.keys())
        # tide = utide.reconstruct(obs.index, coef, verbose=False)
        # print(tide.keys())

        # FIXME: 2013년은 2012년꺼 가져와야함.

        # FIXME: 2023년은 2024년 obs를 가져와하는데 안만들어도 되니깐
        # 예외처리

        # TODO: 현업화에서는 utide solve된 상태로 저장해서 바로 reconstruct하도록 하면 편할듯
        
        idx_1year_after = obs.index + pd.DateOffset(years=1)
        tide_1year_after = utide.reconstruct(idx_1year_after, coef, verbose=False)
        obs_1year_after = df_original.loc[idx_1year_after]

        t = obs.index.to_pydatetime()

        residual = obs_1year_after["조위"] - tide_1year_after.h
        residual_before = obs_1year_after["조위"] - obs_1year_after["예측조위"]






        # draw whole year
        plt.ioff()
        print("\n drawing start!")
        fig, ax0 = plt.subplots(figsize=(17, 5), nrows=1, sharex=True)
        ax0.plot(t, residual, label="Residual", color="C2")
        ax0.plot(
            t, residual_before, label="Residual_before", color="gray", linestyle="--"
        )
        fig.legend(ncol=1, loc="upper center")
        plt.savefig(f"./utide_{year}.png")
        plt.close(fig)

        # Extract each month and save to jpg
        print("\n drawing each month start!")
        for month in range(1, 13):
            monthly_data = obs[obs.index.month == month]
            monthly_tide = tide_1year_after.h[obs.index.month == month]
            monthly_residual = residual[obs.index.month == month]
            monthly_residual_before = residual_before[obs.index.month == month]

            fig, (ax0, ax1, ax2) = plt.subplots(figsize=(17, 5), nrows=3, sharex=True)
            t_month = monthly_data.index.to_pydatetime()

            ax0.plot(t_month, monthly_data["조위"], label="Observations", color="C0")
            ax1.plot(t_month, monthly_tide, label="Prediction", color="C1")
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
                f"Month: {month}, Residual Min: {monthly_residual.min():.2f}, Max: {monthly_residual.max():.2f}"
            )
            ax0.set_ylim(
                [monthly_data["조위"].min() - 0.1, monthly_data["조위"].max() + 0.1]
            )
            ax1.set_ylim([monthly_tide.min() - 0.1, monthly_tide.max() + 0.1])
            ax2.set_ylim([monthly_residual.min() - 0.1, monthly_residual.max() + 0.1])
            plt.savefig(f"./utide_{year}_month_{month:02d}.jpg")
            plt.close(fig)
