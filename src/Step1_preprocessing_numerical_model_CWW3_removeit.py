import sys
import os
import joblib
import pandas as pd
import numpy as np
import netCDF4 as nc

from utils_visualize import draw_time_series_data_and_save
from utils_metrics import calculate_correlation
from utils_visualize import (
    plot_hist2d_and_save,
    draw_pcolormesh_map_using_mplToolkits,
)

sys.path.append("/home/sdh/HTY")
from data.recorded_latlon import latlon


if __name__ == "__main__":
    station = "Incheon"
    obsName = "dajn"
    feature = "wh"

    cww3_data = nc.Dataset(f"data/수치모델/CWW3_{obsName}-total.nc")
    var = cww3_data.variables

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

    idx_near_area = []
    lat_lon_Incheon = []

    latlon_station = 37.46, 126.71

    dist_lat = np.abs(lat - latlon_station[0]).data
    dist_lon = np.abs(lon - latlon_station[1]).data
    assert np.abs(lat - latlon_station[0]).mask.sum() == 0
    assert np.abs(lon - latlon_station[1]).mask.sum() == 0

    mask_lat = dist_lat < 0.14
    mask_lon = dist_lon < 0.13
    mask = mask_lat & mask_lon

    mask.sum()

    # average data of the area, plot time-series
    filtered_data = data.data[:, mask]

    data_CWW3_avg = np.nanmean(filtered_data, axis=1)
    np.nanmin(data_CWW3_avg)
    np.nanmax(data_CWW3_avg)

    df_cww3 = pd.DataFrame(data_CWW3_avg * 100, index=cww3_times, columns=[feature])
