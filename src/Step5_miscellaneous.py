from typing import Union

import os
import sys
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import (
    convert_infer_hourStr,
    get_singleColName_from_multiCol,
    get_ordinary_time_indices,
)
from utils_metrics import calculate_metrics_regression

sys.path.append("/home/sdh/HTY")
from data.recorded_dates import (
    METEO,
    RIVER_HIGH,
    TYPHOON,
    TOHT,
    TYPHOON_NAMES,
    ORDINARY,
    when_NM_replace_AIpred,
)

from legacy.utils_step4 import draw_time_indices_obs_pred_and_others_presentationVer

from utils_visualize import (
    draw_time_series_data_and_save,
)


if __name__ == "__main__":
    TOI_typhoon = [
        "2022-09-06 09:00",
        "2018-10-06 15:00",
        "2020-09-07 02:00",
        "2022-09-05 13:00",
        "2016-10-05 00:00",
        "2020-09-02 21:00",
    ]
    TOI_meteo = [
        "2022-03-26 00:00",
        "2015-05-11 16:00",
        "2020-01-07 20:00",
        "2019-03-20 08:00",
        "2019-03-20 12:00",
        "2019-04-09 12:00",
    ]
    for station in ["Incheon", "Janghang", "Tongyeong"]:
        df_TWH = pd.read_csv(
            f"/home/sdh/HTY/data/TWH_1min_interval/TWH_{station}.csv",
            index_col="관측시간",
        )

        # 안쓰는 특징들 버리자. 파주기는 원래 없는듯.
        df_TWH = df_TWH.drop(columns=["풍향(deg)", "풍속(m/s)", "기압(hPa)"])
        df_TWH = df_TWH.rename(columns={"조위(cm)": "TWH"})

        # 시간 format이 달라서 변환해야함.
        time_stringFormat_fixed = [
            item.replace("/", "-") if "/" in item else item for item in df_TWH.index
        ]

        if station == "Tongyeong":
            # 통영에 특정 시간이 이상하게 기록되어서 하드코딩 조치함.
            idx = [
                i for i, item in enumerate(time_stringFormat_fixed) if len(item) < 19
            ]
            time_stringFormat_fixed[idx[0]] = "2" + time_stringFormat_fixed[idx[0]]

        df_TWH = df_TWH.set_index(pd.to_datetime(time_stringFormat_fixed))
        df_TWH = df_TWH.sort_index()

        df_TWH = df_TWH.replace("-", np.nan)
        df_TWH = df_TWH.astype(float)

        # 중복 정보가 있어서 중복 제거
        df_TWH = df_TWH[~df_TWH.index.duplicated(keep="last")]

        for flag in ["typhoon", "meteo"]:
            x = np.arange(1441)
            x_ticks = x[::240]
            # x_ticks = np.append(x_ticks, 1440)
            xticklabels = [f"{i // 60 }h" for i in x_ticks]

            if flag == "typhoon":
                toi = TOI_typhoon
            else:
                toi = TOI_meteo

            for time_idx_str in toi:
                time_idx = pd.to_datetime(time_idx_str)
                time_idx2 = time_idx + pd.Timedelta("1D")

                save_path = (
                    f"results/TWH_plot_1min_some_events/{station}_{flag}_{time_idx}.jpg"
                )

                draw_time_series_data_and_save(
                    df_TWH.loc[time_idx:time_idx2],
                    None,
                    x=x,
                    y_range=None,
                    suptitle=f"{station}_{flag}_{time_idx}",
                    suptitle_size=15,
                    draw_legend=False,
                    label_name1=f"총수위",
                    legend_bbox_to_anchor=(0.5, 1.15),
                    legend_ncols=1,
                    legend_loc="center",
                    legend_fontsize=12,
                    x_ticks=x_ticks,
                    x_label_name="시간",
                    y_label_name=f"총수위 (cm)",
                    xticklabels=xticklabels,
                    dot_size=5,
                    zorder_plot=0,
                    zorder_scatter=10,
                    groundTruth_color="k",
                    scatter_marker1="o",
                    dpi=100,
                    save_path=save_path,
                    # y_range=Y_RANGE[target],
                    # legend_loc = "upper center"
                    # fontsize = 12
                )
