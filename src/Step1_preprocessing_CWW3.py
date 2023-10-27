from typing import List
import os
import joblib
import pandas as pd
import numpy as np
import netCDF4 as nc
import matplotlib.cm as cm

from utils_visualize_HTY import draw_time_series_twoData_and_save
from utils_metrics import calculate_correlation
from utils_visualize_HTY import (
    plot_hist2d_and_save,
    draw_pcolormesh_map_using_mplToolkits,
)

X_incheon = joblib.load("data/processed/Incheon_lag6_predict.pkl")["x"]
X_janghang = joblib.load("data/processed/Janghang_lag6_predict.pkl")["x"]
X_tongyeong = joblib.load("data/processed/Tongyeong_lag6_predict.pkl")["x"]


for obsName in ["busn", "dajn", "gwju", "jeju"]:
    cww3_data = nc.Dataset(f"data/수치모델/CWW3_{obsName}-total.nc")
    var = cww3_data.variables

    for feature in [
        "wh",
        # "wp",
    ]:
        y_label_name = "WP" if feature == "wp" else "WH(m)"

        data = var[feature][:]  # (10216, 106, 121)
        data[data == -9999] = np.nan

        lat = var["lat"][:]  # (106, 121)
        lon = var["lon"][:]  # (106, 121)
        time = var["time"][:]  # (10216,)

        cww3_times = [
            pd.to_datetime("1900-01-01 00:00") + pd.Timedelta(hours=item + 9)  # UTC + 9
            for item in time
        ]  # '2019-07-01 12:00' ~ '2023-01-01 09:00'

        print(f"{obsName} lat range: {lat.min()} ~ {lat.max()}")
        print(f"{obsName} lon range: {lon.min()} ~ {lon.max()}")

        # draw scatter plot
        draw_pcolormesh_map_using_mplToolkits(
            lon.data,
            lat.data,
            data[0, ...].data,
            title=f"{obsName}_{feature}",
            title_fontSize=30,
            cbar_label="wh(m)",
            cbar_min=0,
            cbar_max=2,
            save_path=f"results/CWW3_KMA_timeseries/{obsName}_pcolormesh.jpg",
        )

        # draw_scatter_map_using_mplToolkits(
        #     lon.flatten(),
        #     lat.flatten(),
        #     title=f"{obsName}_{feature}",
        #     title_fontSize=30,
        #     save_path=f"results/CWW3_KMA_timeseries/{obsName}_pcolormesh.jpg",
        # )

        # continue

        idx_near_area = []
        lat_lon_Incheon = []

        latlon = {
            "Incheon": {
                "덕적도": (37.24, 126.02),
                "외연도": (36.25, 125.75),
            },
            "Janghang": {
                "신안": (34.73, 126.24),
                "외연도": (36.25, 125.75),
                "칠발도": (34.80, 125.78),
            },
            "Tongyeong": {
                "거제도": (34.77, 128.90),
                "거문도": (34.00, 127.50),
            },
        }
        for station in ["Incheon", "Janghang", "Tongyeong"]:
            latlon_station = latlon[station]
            for site_idx, site in enumerate(list(latlon_station.keys())):
                print(station, site, latlon_station[site])

                dist_lat = np.abs(lat - latlon_station[site][0]).data
                dist_lon = np.abs(lon - latlon_station[site][1]).data
                assert np.abs(lat - latlon_station[site][0]).mask.sum() == 0
                assert np.abs(lon - latlon_station[site][1]).mask.sum() == 0

                mask_lat = dist_lat < 0.5
                mask_lon = dist_lon < 0.5
                mask = mask_lat & mask_lon
                mask.sum() / lat.size  # 대략 %

                # average data of the area, plot time-series
                filtered_data = data.data[:, mask]

                if not sum(~np.isnan(filtered_data)).any():
                    continue

                data_CWW3_avg = np.nanmean(filtered_data, axis=1)
                df_CWW3 = pd.DataFrame(index=cww3_times, data=data_CWW3_avg)

                if station == "Incheon":
                    df_KMA = (
                        X_incheon.filter(like="lag00")
                        .filter(like=feature)
                        .filter(like=f"{site_idx + 1}")
                    )
                elif station == "Janghang":
                    df_KMA = (
                        X_janghang.filter(like="lag00")
                        .filter(like=feature)
                        .filter(like=f"{site_idx + 1}")
                    )
                elif station == "Tongyeong":
                    df_KMA = (
                        X_tongyeong.filter(like="lag00")
                        .filter(like=feature)
                        .filter(like=f"{site_idx + 1}")
                    )

                # CWW3이랑 KMA둘 다 3시간 간격 됨
                intersection = df_CWW3.index.intersection(df_KMA.index)
                df_KMA = df_KMA.loc[intersection]
                df_CWW3 = df_CWW3.loc[intersection]
                assert len(df_CWW3) == len(intersection)

                if (~df_CWW3.isna().values).sum() == 0:
                    continue

                # draw scatter plot
                dir_path = f"results/CWW3_KMA_timeseries/dataof_{obsName}_{station}_{site}_{feature}"
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)
                save_path = f"{dir_path}/CWW3_KMA_scatter_plot.jpg"

                bool1 = df_KMA.isna().any(axis=1) if df_KMA.ndim > 1 else df_KMA.isna()
                bool2 = df_CWW3.isna().any(axis=1) if df_CWW3.ndim > 1 else df_CWW3.isna()
                drop_mask = bool1 | bool2

                df_KMA_nonan = df_KMA[~drop_mask]
                df_CWW3_nonan = df_CWW3[~drop_mask]

                current_max = np.max([df_CWW3_nonan.max(), df_KMA_nonan.max()])

                # scatter plot 추가
                plot_hist2d_and_save(
                    df_KMA_nonan.values.squeeze(),  # 정답
                    df_CWW3_nonan.values.squeeze(),  # 비교군
                    figsize=(5, 5),
                    font_weight="bold",
                    suptitle=f"{obsName}_{station}_{site}_{feature}",
                    x_range=[-1, current_max + 1],
                    y_range=[-1, current_max + 1],
                    cbar_min=0,
                    cbar_max=50,
                    cbar_fraction = 0.047,
                    ylabel=feature,
                    save_path=save_path,
                )

                # data_CWW3_avg, data_KMA 두개 두달씩 시계열 그려보기
                target = [df_CWW3.index[0]]
                target.extend(
                    list(pd.date_range(df_CWW3.index[0], df_CWW3.index[-1], freq="2M"))
                )
                target.append(df_CWW3.index[-1])

                for i in range(len(target) - 1):
                    idx_start = target[i]
                    idx_end = target[i + 1]
                    save_path = f"{dir_path}/{idx_start}.jpg"

                    df_KMA_nonan = df_KMA.dropna()
                    df_CWW3_nonan = df_CWW3.dropna()
                    itsct = df_KMA_nonan.index.intersection(df_CWW3_nonan.index)
                    df_KMA_nonan = df_KMA_nonan.loc[itsct]
                    df_CWW3_nonan = df_CWW3_nonan.loc[itsct]
                    rmse = np.sqrt(
                        np.mean((df_KMA_nonan.values - df_CWW3_nonan.values) ** 2)
                    )
                    corr = calculate_correlation(
                        df_KMA_nonan.values, df_CWW3_nonan.values
                    )

                    kma_tmp = df_KMA.loc[idx_start:idx_end]
                    cww3_tmp = df_CWW3.loc[idx_start:idx_end]
                    x = np.arange(len(kma_tmp))

                    draw_time_series_twoData_and_save(
                        kma_tmp,
                        cww3_tmp,
                        x=kma_tmp.index,
                        title=f"{station}_{site}_{feature}_{idx_start}\n RMSE: {rmse :.2f},  corr: {corr :.2f}",
                        y_label_name=y_label_name,
                        label_name1="KMA",
                        label_name2="CWW3",
                        save_path=save_path,
                        # x_ticks=x_ticks,
                        # xticklabels=xticklabels,
                        dpi=100,
                        dot_size=5,
                        line_width=0.5,
                        # scatter_marker="x",
                        legend_loc="upper left",
                    )
