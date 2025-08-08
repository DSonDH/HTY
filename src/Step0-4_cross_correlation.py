import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pycwt as wavelet
from pycwt.helpers import find

sys.path.append("/home/sdh/HTY")
from data.recorded_station_codes import (
    khoa_tideObs_kr2code,
    khoa_tideObs_kr2en,
    LAT_LON_DICT_tideObservatory,
)
from data.recorded_dates_24hRange import TYPHOON
from statsmodels.tsa.ar_model import AutoReg
from scipy import signal


def prewhiten(series, ar_order):
    """
    Prewhitens a time series using an autoregressive (AR) model.

    Args:
        series (array-like): The input time series.
        ar_order (int): The order of the AR model.

    Returns:
        array-like: The residuals from the AR model (prewhitened series).
    """

    model = AutoReg(series, lags=ar_order)
    results = model.fit()
    residuals = results.resid
    return residuals


def cross_correlation(series1, series2, max_lag):
    """
    Calculates the cross-correlation of two series.

    Args:
        series1 (array-like): The first time series.
        series2 (array-like): The second time series.
        max_lag (int): The maximum lag to compute.

    Returns:
        tuple: A tuple containing (lags, cross-correlation values).
    """

    corr = signal.correlate(series1, series2, mode="full")
    lags = np.arange(-len(series1) + 1, len(series2))
    lags = lags[np.argmax(lags) - len(series1) + 1 : np.argmax(lags) + len(series2)]
    corr = corr[np.argmax(corr) - len(series1) + 1 : np.argmax(corr) + len(series2)]

    # Normalize the cross-correlation
    corr = corr / np.sqrt(np.sum(series1**2) * np.sum(series2**2))

    return lags, corr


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

# TODO:FIXME: 1분간격, 10분간격, 1시간 간격으로 다양하게 보고 분석해야함

years = range(2013, 2025)

img_WT_save_dir = "results/waveletTransform"

csv_save_dir = "outputs/new_tidePred"
csv_dir = "data/model_input/2023"
csvs = os.listdir(csv_dir)
img_surge_save_dir = "results/surge/surge_time_series_images"
surge_img_save_dir = "results/surge/waveletTransform"
draw_surge_time_series = False

"""
    조사원 해양관측부이 로드
    기상청 해양기상부이 로드
    조사원 1분간격 실측조위 로드
    조사원 1분간격 내가만든 예측조위 로드

    실측조위랑 예측조위 빼서 residual 구하기
    surge 기간 구하기
    surge 기간에 대해서 residual 신호와 부이 신호의 cross-correlation 구하기
    부이에서는 파고, 풍속, 기압에 대해서 cross-correlation 구함
"""

for station in stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    station_code = khoa_tideObs_kr2code[station]

    # Load observed tide data (1-min interval)
    obs_tide_path = os.path.join(csv_dir, f"{station_en}_obs.csv")
    obs_tide_df = pd.read_csv(
        obs_tide_path, parse_dates=["datetime"], index_col="datetime"
    )

    # Load predicted tide data (1-min interval)
    pred_tide_path = os.path.join(csv_save_dir, f"{station_en}_pred.csv")
    pred_tide_df = pd.read_csv(
        pred_tide_path, parse_dates=["datetime"], index_col="datetime"
    )

    # Load KHOA ocean buoy data
    buoy_path = os.path.join("data/buoy", f"{station_en}_buoy.csv")
    if os.path.exists(buoy_path):
        buoy_df = pd.read_csv(buoy_path, parse_dates=["datetime"], index_col="datetime")
    else:
        buoy_df = None

    # Load KMA ocean weather buoy data
    kma_buoy_path = os.path.join("data/kma_buoy", f"{station_en}_kma_buoy.csv")
    if os.path.exists(kma_buoy_path):
        kma_buoy_df = pd.read_csv(
            kma_buoy_path, parse_dates=["datetime"], index_col="datetime"
        )
    else:
        kma_buoy_df = None

    # Calculate residual (observed - predicted)
    residual = obs_tide_df["tide"] - pred_tide_df["tide"]

    # Find surge periods from TYPHOON dict
    surge_periods = TYPHOON.get(station_en, [])

    for period in surge_periods:
        start, end = pd.to_datetime(period[0]), pd.to_datetime(period[1])
        residual_surge = residual.loc[start:end]

        # For each buoy type, calculate cross-correlation with residual during surge
        for buoy_name, df in [("KHOA", buoy_df), ("KMA", kma_buoy_df)]:
            if df is None:
                continue
            for param in ["wave_height", "wind_speed", "pressure"]:
                if param not in df.columns:
                    continue

                buoy_signal = df[param].loc[start:end]

                # Align indices
                aligned = pd.concat(
                    [residual_surge, buoy_signal], axis=1, join="inner"
                ).dropna()

                if aligned.empty:
                    continue

                res_sig = aligned.iloc[:, 0]
                buoy_sig = aligned.iloc[:, 1]

                # Prewhiten the signals
                res_sig = prewhiten(res_sig, ar_order=1)
                buoy_sig = prewhiten(buoy_sig, ar_order=1)

                # Calculate cross-correlation
                lag, corr = cross_correlation(
                    res_sig, buoy_sig, max_lag=len(res_sig) - 1
                )

                max_corr_idx = np.argmax(np.abs(corr))
                max_corr = corr[max_corr_idx]
                max_lag = lag[max_corr_idx]

                # plot the cross-correlation
                plt.figure(figsize=(12, 6))
                plt.plot(lag, corr, label=f"{buoy_name} {param}")
                plt.axhline(0, color="black", lw=0.5, ls="--")
                plt.axvline(
                    max_lag, color="red", lw=0.5, ls="--", label=f"Max Lag: {max_lag}"
                )
                plt.title(f"Cross-Correlation: {station_en} {param} during Surge")
                plt.xlabel("Lag (days)")
                plt.ylabel("Cross-Correlation")
                plt.legend()
                plt.grid()
                plt.savefig(
                    os.path.join(
                        img_surge_save_dir,
                        f"{station_en}_{buoy_name}_{param}_cross_correlation.png",
                    )
                )
