import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from omegaconf import OmegaConf
from Step1_data_analysis.Draw_histogram import draw_histogram_base


LAT_LON_DICT = {
    "Namhae": (34.41, 127.59),
    "Geoje": (34.46, 128.54),
    "Tongyeong": (34.23, 128.13),
}


def diff_fn(x: pd.Series):
    return x.iloc[-1] - x.iloc[0]


def preprocess_raw_data(cfg: OmegaConf) -> None:
    if not os.path.exists(f"data/Raw_data_{cfg.station}.csv"):
        return

    csv = pd.read_csv(f"data/Raw_data_{cfg.station}.csv", encoding="euc-kr")
    assert len(csv) > 0, "recorded csv has no informations !"

    renamer = {
        "일시": "datetime",
        "풍속(m/s)": "ws",
        "현지기압(hPa)": "ap",
        "유의파고(m)": "wh",
        "파주기(sec)": "wp",
    }
    csv = csv.rename(columns=renamer)[renamer.values()]
    csv = csv.set_index(pd.to_datetime(csv.datetime))
    csv = csv.drop(columns=["datetime"])
    csv = csv.sort_index()

    csv_wh = csv.filter(like="wh")

    csv_wh_diff = csv.wh.diff().replace(np.nan, 0)
    
    mean = csv_wh_diff.abs().mean()
    std = csv_wh_diff.abs().std()

    draw_histogram_base(
        "wh",
        csv_wh_diff,
        f"3sigma :{mean - 3 * std :.2f} ~ {mean + 3 * std :.2f}",
        "results/statistical_analysis/hist_diff_logscale.jpg",
        is_log_scale=True,
    )

    # csv_wh_2h = csv.wh.rolling(window="120T", min_periods=1).apply(diff_fn)
    # csv_wh_6h = csv_wh.rolling(window="360T", min_periods=1).apply(diff_fn)

    # draw_histogram_base(
    #     "wh", csv_wh_2h, "TongYeoung", "results/statistical_analysis/hist_diff_2h.jpg"
    # )
    # draw_histogram_base(
    #     "wh", csv_wh_6h, "TongYeoung", "results/statistical_analysis/hist_diff_6h.jpg"
    # )

    # draw_histogram_base(
    #     "wh",
    #     csv_wh_2h,
    #     "TongYeoung",
    #     "results/statistical_analysis/hist_diff_2h_logscale.jpg",
    #     is_log_scale=True,
    # )
    # draw_histogram_base(
    #     "wh",
    #     csv_wh_6h,
    #     "TongYeoung",
    #     "results/statistical_analysis/hist_diff_6h_logscale.jpg",
    #     is_log_scale=True,
    # )


# def preprocess_QCver2_data(cfg: OmegaConf) -> None:
#     if not os.path.exists(f"data/csv_qc_ver2/{cfg.station}.csv"):
#         return

#     csv = pd.read_csv(f"data/csv_qc_ver2/{cfg.station}.csv")
#     assert len(csv) > 0, "recorded csv has no informations !"

#     renamer = {
#         "일시": "datetime",
#         "풍속": "ws",
#         "기압": "ap",
#         "파고": "wh",
#         "파주기": "wp",
#     }
#     csv = csv.rename(columns=renamer)[renamer.values()]
#     csv = csv.set_index(pd.to_datetime(csv.datetime))
#     csv = csv.drop(columns=["datetime"])
#     csv = csv.sort_index()

#     csv_wh = csv.filter(like="wh")

#     csv_wh_diff = csv.wh.diff().replace(np.nan, 0)
    
#     mean = csv_wh_diff.abs().mean()
#     std = csv_wh_diff.abs().std()

#     draw_histogram_base(
#         "wh",
#         csv_wh_diff,
#         f"3sigma :{mean - 3 * std :.2f} ~ {mean + 3 * std :.2f}",
#         "results/statistical_analysis/hist_diff_logscale.jpg",
#         is_log_scale=True,
#     )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY tuning code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg = OmegaConf.load(f"./conf/{args.config_name}")

    for station in cfg.stations:
        cfg.station = station

        preprocess_raw_data(cfg)
        # preprocess_QCver2_data(cfg)
