import os
import sys
import utide
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.append("/home/kjh/share/HTY")
from data.recorded_station_codes import (
    khoa_tideObs_kr2code,
    khoa_tideObs_kr2en,
    LAT_LON_DICT_tideObservatory,
)
from data.recorded_dates_24hRange import TYPHOON
from data.recorded_dates import get_longTerm_sea_level_increase

# FIXME:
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

# FIXME:
years = range(2012, 2024)

# FIXME:
img_save_dir = "results/residual_TideMeteoRemoval"
csv_save_dir = "outputs/new_tidePred"
csv_dir = "data/model_input/2023"
csvs = os.listdir(csv_dir)
csvs_2012 = os.listdir(f"{csv_dir}/2012")

for station in stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    station_code = khoa_tideObs_kr2code[station]

    # 가정: 한 station에 여려 연도가 합쳐져서 1개 csv로 저장되어있음
    csv_name = [csv for csv in csvs if station_code in csv][0]
    csv_name_2012 = [csv for csv in csvs_2012 if station in csv][0]

    # 1분간격 QC된 조위데이터
    df = pd.read_csv(f"{csv_dir}/{csv_name}", index_col="시간", encoding="cp949")
    df.index = pd.to_datetime(df.index)
    df_2012 = pd.read_csv(
        f"{csv_dir}/2012/{csv_name_2012}", index_col="시간", encoding="cp949"
    )
    df_2012.index = pd.to_datetime(df_2012.index)
    df_2012.rename(columns={"조위(cm)": "조위"}, inplace=True)
    df = pd.concat([df_2012, df])
    df.sort_index(inplace=True)

    # TYPHOON에서 해당 station의 태풍 기간을 가져와서 제외
    for period in TYPHOON:
        start, end = pd.to_datetime(period[0]), pd.to_datetime(period[1])
        df[(df.index >= start) & (df.index <= end)] = np.nan

    station_code = khoa_tideObs_kr2code[station]
    lat, lon = LAT_LON_DICT_tideObservatory[station_code]

    for year in years:
        # 369일로 돌리는게 정석임
        # #FIXME:TODO: 조위분석에서는 달의 주기(음력)와 태양력(양력)의 차이, 그리고 조석 성분의 정확한 분리를 위해
        #              1년보다 더 긴 369일을 사용하는게 관례적임.
        start_t_str = f"{year}-01-01 00:00:00"
        end_t_str = (pd.to_datetime(start_t_str) + pd.DateOffset(days=369)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        if end_t_str not in df.index:
            end_t_str = f"{year}-12-31 23:59:00"

        obs_past369 = df[start_t_str:end_t_str]
        obs_past369.index = pd.to_datetime(obs_past369.index)

        # LTT(Long Term Trend, 장기해수면상승분)를 연단위로 상수로 고려하는게 천문조 개선 성능에 유의미하면 하고
        # linear하게 하는게 더 좋으면 기존 내 방법을 고수하고, 왜 그런지도 고찰
        # long-term sea level increase 제거 (250609추가)
        long_term_sea_level = get_longTerm_sea_level_increase(
            station, start_t_str, end_t_str, freq="T"
        )

        obs_past369 = obs_past369.copy()  # SettingWithCopyWarning 방지
        obs_past369.loc[:, "성분조절된조위"] = (
            obs_past369["조위"] - long_term_sea_level.values.squeeze()
        )

        # start analysis
        coef = utide.solve(
            obs_past369.index,
            obs_past369["성분조절된조위"],
            lat=lat,
            nodal=False,  # nodal / satellite correction 여부
            method="ols",  # ols (default, ordinary least square), robust (ols랑 거의 같은데 시간은 배로 걸림)
            trend=False,  # linear trend 포함할지 말지
            conf_int="linear",  # MC, none, linear: linearized confidence intervals 계산
            Rayleigh_min=0.95,  # default 1 ..  (이것도 바꿔봤자 의미는 없는듯)
        )

        # 250610 버그발견 : 현재연도가 윤년이면, +1 년될 때 dummy날짜가 생김
        # idx_targetTime = obs_past369.index + pd.DateOffset(years=1)
        # idx_targetTime 구하는 방식 바꿈
        idx_targetTime = pd.date_range(
            start=f"{year + 1}-01-01",
            end=f"{year + 2}-01-01",
            freq="T",
            inclusive="left",
        )

        # components = ["M2", "S2", "K1", "O1"]  # 4대분조
        # components = ["M2", "S2", "N2", "K2", "2N2", "MU2", "NU2", "L2", "T2"]  # 반일주조 성분
        # components = ["K1", "O1", "P1", "Q1", "OO1", "M1", "J1"]  # 일주조 성분
        # components = ["M2", "S2", "N2", "K2", "2N2", "MU2", "NU2", "L2", "T2", "K1", "O1", "P1", "Q1", "OO1", "M1", "J1"]  # 반일주조 + 일주조 성분
        components = None
        # 반일주조, 일주조 성분 다 넣으면 유사해지지만 결국 residual은 원래대로 수렴할 뿐.
        # 즉, 현재 예측조위에 128개 성분이 다 들어가있음
        # 따라서 residual에 주파수분석을통해서 12시간 성분을 따로 빼는 작업을 수행하던지
        # 아니면, 지형적 특성에 의해서 생기는 신호로 보고, 연구방향을 틀던지!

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
        if not os.path.exists(csv_save_dir):
            os.makedirs(csv_save_dir, exist_ok=True)
        predTide.to_csv(
            csv_save_dir + f"/newTidePred_{station_en}_{year + 1}.csv", index=False
        )

        # ==============================================================
        # 실제로잘 맞는지 확인하려고 obs랑 비교하고자 함

        if year == 2023:
            print("아직 24년 자료 수집 덜되었으므로, 2023년은 성능비교 못함")
            continue

        obs_targetTime = df.loc[idx_targetTime]

        assert len(idx_targetTime) == len(tide_targetTime.t_in)

        # 전후 가시화해서 주기성분 잘 없어졌는지 확인하고자 함
        # TODO 성분제거된 조위가 아니라, 그냥 조위로 성능 비교함.
        # 후속 연구와의 연결점이 이게 더 좋은거 같아서.
        residual_new = (
            obs_targetTime["조위"] - tide_targetTime.h
        )  # TODO:FIXME: 조화분해로 얻은 조석성분의 예측조위
        residual_before = obs_targetTime["조위"] - obs_targetTime["예측조위"]

        RMSE_new = np.sqrt(np.sum(residual_new**2) / len(residual_new)).round(2)
        RMSE_before = np.sqrt(
            np.sum(residual_before**2) / len(residual_before)
        ).round(2)

        # Save RMSE results to CSV
        if not os.path.exists(img_save_dir):
            os.makedirs(img_save_dir, exist_ok=True)
        rmse_record_path = os.path.join(img_save_dir, "record_rmse.csv")
        row_name = f"{station_en}_{year+1}"
        rmse_df = pd.DataFrame(
            {
                "RMSE_before": [RMSE_before],
                "RMSE_new": [RMSE_new],
            },
            index=[row_name],
        )

        if os.path.exists(rmse_record_path):
            existing = pd.read_csv(rmse_record_path, index_col=0)
            existing.loc[row_name] = [RMSE_before, RMSE_new]
            existing.to_csv(rmse_record_path)
        else:
            rmse_df.to_csv(rmse_record_path)

        print(
            f"{station_en} {year + 1} RMSE_before: {RMSE_before:.2f}, RMSE_residual: {RMSE_new:.2f}"
        )

        # Extract each month and save to jpg
        print("\n drawing each month start!")

        for month in range(1, 13):
            monthly_data = obs_targetTime[obs_targetTime.index.month == month]
            monthly_residualNew = residual_new[obs_targetTime.index.month == month]
            monthly_TWH_new = monthly_data["조위"] - monthly_residualNew
            monthly_residual_before = residual_before[
                obs_targetTime.index.month == month
            ]

            rmse_monthly_new = np.sqrt(
                np.sum(monthly_residualNew**2) / len(monthly_residualNew)
            )
            rmse_monthly_before = np.sqrt(
                np.sum(monthly_residual_before**2) / len(monthly_residual_before)
            )

            # draw each month
            fig, (ax0, ax1) = plt.subplots(figsize=(12, 5), nrows=2, sharex=True)
            t_month = monthly_data.index.to_pydatetime()

            ax0.plot(t_month, monthly_data["조위"], label="Tide_obs", color="gray")
            ax0.plot(
                t_month, monthly_data["예측조위"], label="TidePred_old", color="skyblue"
            )
            ax0.plot(t_month, monthly_TWH_new, label="TidePred_new", color="C1")
            ax1.plot(t_month, monthly_residualNew, label="Residual_new", color="C1")
            ax1.plot(
                t_month,
                monthly_residual_before,
                label="Residual_before",
                color="skyblue",
                linestyle="--",
            )
            # ✅ 축 라벨 추가
            ax0.set_ylabel("Tide Height (cm)", fontsize=11)
            ax1.set_ylabel("Residual (cm)", fontsize=11)
            ax1.set_xlabel("Time", fontsize=11)

            # ✅ 날짜 포맷 (월-일)
            ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

            # ✅ y축 범위 자동화
            ax0.set_ylim(
                [monthly_data["조위"].min() - 0.1, monthly_data["조위"].max() + 0.1]
            )
            ax1.set_ylim(
                [monthly_residualNew.min() - 0.1, monthly_residualNew.max() + 0.1]
            )

            # ✅ 제목, 범례, 여백
            fig.suptitle(
                f"{station_en} {year + 1}-{month:02d}, "
                f"Residual Min: {monthly_residualNew.min():.2f}, Max: {monthly_residualNew.max():.2f}, "
                f"RMSE change: {rmse_monthly_before:.2f} → {rmse_monthly_new:.2f}",
                fontsize=13,
            )
            fig.legend(loc="upper right")
            fig.suptitle(
                f"{station_en} {year + 1}-{month: 02d}"
                + f", Residual Min: {monthly_residualNew.min():.2f}, Max: {monthly_residualNew.max():.2f}, "
                + f"RMSE change: {rmse_monthly_before:.2f} -> {rmse_monthly_new:.2f}"
            )
            ax0.set_ylim(
                [monthly_data["조위"].min() - 0.1, monthly_data["조위"].max() + 0.1]
            )
            ax1.set_ylim(
                [monthly_residualNew.min() - 0.1, monthly_residualNew.max() + 0.1]
            )
            plt.savefig(
                f"{img_save_dir}/utide_{station_en}_{year + 1}_month_{month:02d}.jpg"
            )
            plt.close(fig)


# summarize RMSE results (diff = RMSE_before - RMSE_new)
years_summary = range(2013, 2024)
diff_df = pd.DataFrame(
    index=[khoa_tideObs_kr2en[k] for k in stations_kr], columns=years_summary
)

for station in stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    for year in years_summary:
        val = (
            existing.loc[f"{station_en}_{year}", "RMSE_before"]
            - existing.loc[f"{station_en}_{year}", "RMSE_new"]
        )
        diff_df.loc[station_en, year] = val.round(2)

diff_df["average"] = round(diff_df.astype(float).mean(axis=1), 2)

print(diff_df)

diff_df.to_csv(
    "results/residual_TideMeteoRemoval/record_rmse_diff.csv", encoding="utf-8-sig"
)
