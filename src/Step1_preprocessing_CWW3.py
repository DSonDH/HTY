from typing import List
import os
import joblib
import pandas as pd
import numpy as np
import netCDF4 as nc

from utils_visualize_HTY import draw_time_series_twoData_and_save
from utils_metrics import calculate_correlation

X_incheon = joblib.load("data/processed/Incheon_lag6_predict.pkl")["x"]
X_janghang = joblib.load("data/processed/Janghang_lag6_predict.pkl")["x"]
X_tongyeong = joblib.load("data/processed/Tongyeong_lag6_predict.pkl")["x"]


for station_file in ["busn", "dajn", "gawn", "gawn", "gwju"]:
    cww3_data = nc.Dataset(f"data/수치모델/CWW3_{station_file}.nc")
    print(cww3_data.shape)


        # dir_path = f"results/WRF_KMA_timeseries/{station}_{site}_{feature}"
        # if not os.path.exists(dir_path):
        #     os.makedirs(dir_path)

        # for i in range(len(target) - 1):
        #     idx_start = target[i]
        #     idx_end = target[i + 1]
        #     save_path = f"{dir_path}/{idx_start}.jpg"

        #     df_KMA_nonan = df_KMA.dropna()
        #     df_WRF_nonan = df_WRF.dropna()
        #     itsct = df_KMA_nonan.index.intersection(df_WRF_nonan.index)
        #     df_KMA_nonan = df_KMA_nonan.loc[itsct]
        #     df_WRF_nonan = df_WRF_nonan.loc[itsct]
        #     rmse = np.sqrt(
        #         np.mean((df_KMA_nonan.values - df_WRF_nonan.values) ** 2)
        #     )
        #     corr = calculate_correlation(df_KMA_nonan.values, df_WRF_nonan.values)

        #     kma_tmp = df_KMA.loc[idx_start:idx_end]
        #     wrf_tmp = df_WRF.loc[idx_start:idx_end]
        #     x = np.arange(len(kma_tmp))

        #     draw_time_series_twoData_and_save(
        #         kma_tmp,
        #         wrf_tmp,
        #         x=kma_tmp.index,
        #         title=f"{station}_{site}_{feature}_{idx_start}\n RMSE: {rmse :.2f}(m/s),  corr: {corr :.2f}",
        #         y_label_name=y_label_name,
        #         label_name1="KMA",
        #         label_name2="WRF",
        #         save_path=save_path,
        #         # x_ticks=x_ticks,
        #         # xticklabels=xticklabels,
        #         dpi=100,
        #         dot_size=5,
        #         line_width=0.1,
        #         # scatter_marker="x",
        #         legend_loc="upper left",
        #     )
