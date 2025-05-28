import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pywt
import pywt.data

sys.path.append("/home/sdh/HTY")
from data.recorded_station_codes import (
    khoa_tideObs_kr2code,
    khoa_tideObs_kr2en,
    LAT_LON_DICT_tideObservatory,
)
from data.recorded_dates_24hRange import TYPHOON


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

img_save_dir = "results/waveletTransform"
csv_save_dir = "outputs/new_tidePred"
csv_dir = "data/model_input/2023"
csvs = os.listdir(csv_dir)
csvs_2012 = os.listdir(f"{csv_dir}/2012")

for station in stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    station_code = khoa_tideObs_kr2code[station]

    # 가정: 한 station에 여려 연도가 합쳐져서 1개 csv로 저장되어있음
    csv_name = [csv for csv in csvs if station_code in csv][0]

    # 1분간격 QC된 조위데이터
    # df = pd.read_csv(f"{csv_dir}/{csv_name}", index_col="시간", encoding="cp949")
    # df.index = pd.to_datetime(df.index)
    # df.sort_index(inplace=True)

    station_code = khoa_tideObs_kr2code[station]
    lat, lon = LAT_LON_DICT_tideObservatory[station_code]


    # 1. 시계열 데이터 생성 (합성된 신호)
    t = np.linspace(0, 1, 400, endpoint=False)
    signal = np.sin(2 * np.pi * 7 * t) + np.cos(2 * np.pi * 13 * t)
    signal[100:120] += 2  # 이상점 삽입

    # 2. Continuous Wavelet Transform 수행
    scales = np.arange(1, 128)
    waveletname = 'cmor'  # Complex Morlet wavelet
    coefficients, frequencies = pywt.cwt(signal, scales, waveletname, sampling_period=1/400)

    # 3. 결과 시각화
    plt.figure(figsize=(10, 6))

    # 원시 신호
    plt.subplot(2, 1, 1)
    plt.plot(t, signal)
    plt.title("Original Signal")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # Wavelet Scalogram
    plt.subplot(2, 1, 2)
    plt.imshow(np.abs(coefficients), extent=[0, 1, 1, 128], cmap='jet', aspect='auto',
            vmax=np.abs(coefficients).max(), vmin=0)
    plt.title("Wavelet Transform (Scalogram)")
    plt.ylabel("Scale")
    plt.xlabel("Time [s]")

    plt.tight_layout()
    plt.savefig(f"{img_save_dir}/{station_en}_wavelet_transform.png")
    plt.close()