from typing import List
import os
import sys
import joblib
import pandas as pd
import numpy as np
import netCDF4 as nc

from utils_visualize import draw_time_series_data_and_save
from utils_metrics import calculate_correlation

sys.path.append("/home/sdh/HTY")
from data.recorded_latlon import latlon


if __name__ == "__main__":
    X_incheon = joblib.load("data/processed/Incheon_lag6_predict_TyphoonV2.pkl")["x"]
    X_janghang = joblib.load("data/processed/Janghang_lag6_predict_TyphoonV2.pkl")["x"]
    X_tongyeong = joblib.load("data/processed/Tongyeong_lag6_predict_TyphoonV2.pkl")[
        "x"
    ]

    for feature in ["ws", "ap"]:
        wrf_data = nc.Dataset(f"data/수치모델/WRF_{feature}.nc")
        y_label_name = "WS(m/s)" if feature == "ws" else "AP(hPa)"
        # read nc data
        var = wrf_data.variables
        if feature == "ap":
            data = var["w_press"][:] / 10
        else:
            data = var["w_spd"][:] / 10

        lat = var["w_lat"][:]
        lon = var["w_lon"][:]
        time = var["w_time"][:]

        wrf_times = [
            pd.to_datetime("1900-01-01 00:00") + pd.Timedelta(hours=item + 9)  # UTC + 9
            for item in time
        ]  # 2019-09-02 00:00 ~ 2022-12-31 23:00
        # select near area index
        idx_near_area = []
        lat_lon_Incheon = []
        df_WRF_oneFeature_allStations = pd.DataFrame(index=wrf_times)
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
                data_WRF_avg = filtered_data.mean(axis=1)
                df_WRF = pd.DataFrame(index=wrf_times, data=data_WRF_avg)

                df_WRF.to_csv(f"data/수치모델/WRF_{station}_{site}_{feature}.csv")
                # continue

                df_WRF_oneFeature_allStations.loc[wrf_times, f"{station}_{site}"] = (
                    data_WRF_avg
                )

                if station == "Incheon":
                    df_KMA = X_incheon
                elif station == "Janghang":
                    df_KMA = X_janghang
                elif station == "Tongyeong":
                    df_KMA = X_tongyeong

                df_KMA = (
                    df_KMA.filter(like="lag00")
                    .filter(like=feature)
                    .filter(like=f"{site_idx + 1}")
                )

                intersection = df_WRF.index.intersection(df_KMA.index)
                df_KMA = df_KMA.loc[intersection]
                df_WRF = df_WRF.loc[intersection]
                assert len(df_WRF) == len(intersection)

                # data_WRF_avg, data_KMA 두개 두달씩 시계열 그려보기
                target = [df_WRF.index[0]]
                target.extend(
                    list(pd.date_range(df_WRF.index[0], df_WRF.index[-1], freq="1M"))
                )
                target.append(df_WRF.index[-1])

                dir_path = (
                    f"results/KMA_3NM_timeSeries/WRF_KMA_timeseries/"
                    + f"{station}_{site}_{feature}"
                )
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)

                # TOI setting
                target = [
                    pd.to_datetime("2019-09-17 06:00"),
                    pd.to_datetime("2019-10-18 06:00"),
                ]
                for i in range(len(target) - 1):
                    idx_start = target[i]
                    idx_end = target[i + 1]
                    save_path = f"{dir_path}/{idx_start}.jpg"

                    df_KMA_nonan = df_KMA.dropna()
                    df_WRF_nonan = df_WRF.dropna()
                    itsct = df_KMA_nonan.index.intersection(df_WRF_nonan.index)
                    df_KMA_nonan = df_KMA_nonan.loc[itsct]
                    df_WRF_nonan = df_WRF_nonan.loc[itsct]
                    rmse = np.sqrt(
                        np.mean(
                            (
                                df_KMA_nonan.values.squeeze()
                                - df_WRF_nonan.values.squeeze()
                            )
                            ** 2
                        )
                    )
                    corr = calculate_correlation(
                        df_KMA_nonan.values, df_WRF_nonan.values
                    )

                    kma_tmp = df_KMA.loc[idx_start:idx_end]
                    wrf_tmp = df_WRF.loc[idx_start:idx_end]
                    x = np.arange(len(kma_tmp))
                    x_ticks = x[::48]
                    # x_ticks = np.append(x_ticks, 23)
                    xticklabels = [wrf_tmp.index[i] for i in x_ticks]

                    draw_time_series_data_and_save(
                        wrf_tmp,
                        kma_tmp,
                        x=x,
                        title=f"{station}_{site}_{feature}_{idx_start}\n RMSE: {rmse :.2f},  corr: {corr :.2f}",
                        suptitle_size=12,
                        y_label_name=y_label_name,
                        label_name2="WRF",
                        label_name1="KMA",
                        x_ticks=x_ticks,
                        xticklabels=xticklabels,
                        dpi=100,
                        dot_size=30,
                        line_width=1,
                        # scatter_marker="x",
                        legend_bbox_to_anchor=(0, 0.8),
                        legend_fontsize=10,
                        legend_loc="center left",
                        plot_marker="--.",
                        scatter_marker1=".",
                        save_path=save_path,
                    )
