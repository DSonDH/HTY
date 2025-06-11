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
from mpl_toolkits.axes_grid1 import make_axes_locatable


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

for station in stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    station_code = khoa_tideObs_kr2code[station]

    # 가정: 한 station에 여려 연도가 합쳐져서 1개 csv로 저장되어있음
    csv_name = [csv for csv in csvs if station_code in csv][0]

    # 1분간격 QC된 조위데이터
    df = pd.read_csv(f"{csv_dir}/{csv_name}", index_col="시간", encoding="cp949")
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    df["newPredTide"] = np.nan

    # 예측조위 내가 뽑은걸로 불러와서 쓰기
    for year in years:
        df_pred = pd.read_csv(
            f"{csv_save_dir}/newTidePred_{station_en}_{year}.csv",
            index_col="time",
            encoding="cp949",
        )
        df_pred.index = pd.to_datetime(df_pred.index)
        df_pred.sort_index(inplace=True)

        # 시간 간격이 1분인지 확인
        time_diffs = df_pred.index.to_series().diff().dropna()
        assert len(set(time_diffs)) == 1

        df_pred.rename(columns={"predTide": "newPredTide"}, inplace=True)

        df["newPredTide"].update(df_pred["newPredTide"])

    assert df["newPredTide"].notna().all(), "예측조위가 NaN이 존재하면 안됨"

    station_code = khoa_tideObs_kr2code[station]
    lat, lon = LAT_LON_DICT_tideObservatory[station_code]

    # 해일고 시기: 11년 중 residual이 2sigma 이상인 기간
    df["residual"] = df["조위"] - df["newPredTide"]

    # TODO: qc는 어떻게 하는게 좋은지
    df["residual"][df["residual"] <= -300.0] = np.nan  # -300cm 이하의 값은 NaN으로 처리

    sigma = df["residual"].std()
    df["surge"] = df["residual"] >= 2 * sigma
    # TODO: 절댓값은 포함 안하는게 맞으려나 ... ?
    # 물리적으로, 파동은 높아졌다 하면 낮아지는것도 심해지긴 함.
    # 근데 침수를 고려하면 음의 잔차는 의미가 없는거고 ...

    print(f"surge ratio for {station_en}: {df['surge'].sum() / len(df):.2%}")

    # TODO: 2일 간격으로 볼건지? 일단 모델 입력자료를 2일로 해가꼬 2일이 기준이긴 함.
    # 모델 입력자료를 2일로 한 이유는 lagging 길수록 성능이 좋아져서, 그러나 결측에 의한 샘플 손실도 늘어서 trade off로 2일 정함
    # 선행연구 (국내논문)에서는 며칠 봤는지?

    if draw_surge_time_series == True:
        # 모든 surge 가 true인 시점의 전후 2일 총 4일을 가시화
        window = pd.Timedelta(days=2)
        visualized_ranges = []

        for surge_time in df.index[df["surge"]]:
            start_time = surge_time - window
            end_time = surge_time + window

            # 이전에 시각화한 구간과 겹치면 skip
            if any(
                (start_time < vr[1]) and (end_time > vr[0]) for vr in visualized_ranges
            ):
                continue

            visualized_ranges.append((start_time, end_time))

            segment = df.loc[start_time:end_time]
            if len(segment) == 0:
                continue

            t = (segment.index - segment.index[0]).total_seconds().values
            signal = segment["residual"].values

            # residual 시계열 가시화
            plt.figure(figsize=(10, 6))
            plt.plot(t, signal, label="Residual")
            plt.axhline(
                y=2 * sigma, color="r", linestyle="--", label="2σ Surge Threshold"
            )
            plt.axhline(y=-2 * sigma, color="r", linestyle="--")
            plt.title(f"Surge Event at {station_en} on {surge_time}")
            plt.xlabel("Time")
            plt.ylabel("Residual [cm]")
            plt.legend()
            plt.grid()

            # x축 tick 갯수를 5개로 제한
            ax = plt.gca()
            ticks = np.linspace(t[0], t[-1], 5)
            ticklabels = [
                (segment.index[0] + pd.Timedelta(seconds=val)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                for val in ticks
            ]
            ax.set_xticks(ticks)
            ax.set_xticklabels(
                ticklabels,
                ha="center",
                fontsize=10,
            )

            plt.tight_layout()
            plt.savefig(f"{img_surge_save_dir}/{station_en}_surge_{surge_time}.png")
            plt.close()

    # wavelet transform start!!!!
    window = pd.Timedelta(days=2)
    used_ranges = []
    for surge_time in df.index[df["surge"]]:
        start_time = surge_time - window
        end_time = surge_time

        # 이전에 시각화한 구간과 겹치면 skip
        if any((start_time < vr[1]) and (end_time > vr[0]) for vr in used_ranges):
            continue

        used_ranges.append((start_time, end_time))

        signal = df.loc[start_time:end_time]
        if len(signal) == 0:
            continue

        # Wavelet Transform 수행
        dt = 1  # FIXME: sampling interval
        mother = "morlet"  # Wavelet mother function

        # TODO:FIXME: debugging용
        # url = "http://paos.colorado.edu/research/wavelets/wave_idl/nino3sst.txt"
        # data = np.genfromtxt(url, skip_header=19)

        data = signal["residual"].values

        if np.isnan(data).any():
            continue

        p = np.polyfit(np.arange(len(data)), data, 1)
        data = data - np.polyval(p, np.arange(len(data)))

        std = data.std()  # Standard deviation
        variance = std**2  # Variance
        data_norm = data / std  # Normalized dataset

        # FIXME AR(1) 모델을 사용하여 alpha 계산하는건데,
        # 왜 조건을 거지같이 해놔서 에러반환하게 했는지 모르겠음
        try:
            alpha, _, _ = wavelet.ar1(data_norm)
        except:
            alpha = np.corrcoef(data_norm[:-1], data_norm[1:])[0, 1]

        # W : numpy.ndarray
        #     Wavelet transform according to the selected mother wavelet.
        #     Has (J+1) x N dimensions.
        # sj : numpy.ndarray
        #     Vector of scale indices given by sj = s0 * 2**(j * dj),
        #     j={0, 1, ..., J}.
        # freqs : array like
        #     Vector of Fourier frequencies (in 1 / time units) that
        #     corresponds to the wavelet scales.
        # coi : numpy.ndarray
        #     Returns the cone of influence, which is a vector of N
        #     points containing the maximum Fourier period of useful
        #     information at that particular time. Periods greater than
        #     those are subject to edge effects.
        # fft : numpy.ndarray
        #     Normalized fast Fourier transform of the input signal.
        # fftfreqs : numpy.ndarray
        #     Fourier frequencies (in 1/time units) for the calculated
        #     FFT spectrum.
        wave, scales, freqs, coi, fft, fftfreqs = wavelet.cwt(
            data_norm, dt, wavelet=mother
        )

        iwave = wavelet.icwt(wave, scales, dt, wavelet=mother) * std
        iwave = np.real(iwave)

        power = (np.abs(wave)) ** 2
        fft_power = np.abs(fft) ** 2
        period = 1 / freqs

        power /= scales[:, None]

        signif, fft_theor = wavelet.significance(
            data_norm, dt, scales=scales, sigma_test=0, alpha=alpha, wavelet=mother
        )
        sig95 = np.ones([1, len(data)]) * signif[:, None]
        sig95 = power / sig95

        Cdelta = wavelet.wavelet._check_parameter_wavelet(mother).cdelta
        scale_avg = (scales * np.ones((len(data), 1))).transpose()
        scale_avg = power / scale_avg  # As in Torrence and Compo (1998) equation 24
        scale_avg = variance * (1 / 12) * dt / Cdelta * scale_avg.sum(axis=0)

        # =============================================
        t = np.arange(len(data))
        fontSize = 15

        # Prepare the figure
        plt.close("all")
        plt.ioff()
        figprops = dict(figsize=(11, 10), dpi=72)
        fig = plt.figure(**figprops)

        # First sub-plot, the original time series anomaly and inverse wavelet
        # transform.
        ax = plt.axes([0.1, 0.75, 0.8, 0.2])  # x, y, width, height
        ax.plot(t, iwave, "-", linewidth=1, color=[0.5, 0.5, 0.5])
        ax.plot(t, data_norm, "k", linewidth=1.5)
        # ax.axhline(y=2 * sigma, color="r", linestyle="--", label="2σ Surge Threshold")
        ax.set_title("a) Residual Time Series", fontsize=fontSize)
        ax.set_ylabel(f"Surge [cm]", fontsize=fontSize)
        ax.grid()

        # Second sub-plot, the normalized wavelet power spectrum and significance
        # level contour lines and cone of influece hatched area. Note that period
        # scale is logarithmic.
        bx = plt.axes([0.1, 0.37, 0.8, 0.28], sharex=ax)
        levels = [0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]  # FIXME:
        bx.contourf(  # power spectrum 그리기
            t,
            np.log2(period),
            np.log2(power),
            np.log2(levels),  # FIXME:
            extend="both",
            cmap=plt.cm.viridis,
        )
        extent = [t.min(), t.max(), 0, max(period)]
        bx.contour(  # significance level contour lines
            t,
            np.log2(period),
            sig95,
            [0.0, 0.05],  # FIXME: significance level 범위 이렇게 보는게 맞는건지?
            colors="k",
            linewidths=2,
            extent=extent,
        )
        bx.fill(  # 둥근모양으로 안중요한부분 반투명으로 가리기
            np.concatenate(
                [
                    t[5:-5],  # TODO: period 2이상만 살리려고 하드코딩함
                    t[-1:] + dt,
                    t[-1:] + dt,
                    t[:1] - dt,
                    t[:1] - dt,
                ]
            ),
            np.concatenate(
                [
                    np.log2(coi)[5:-5],  # TODO: period 2이상만 살리려고 하드코딩함
                    [1],
                    np.log2(period[-1:]),
                    np.log2(period[-1:]),
                    [1],
                ]
            ),
            "k",
            alpha=0.3,
            hatch="x",
        )
        bx.set_title(
            f"b) Wavelet Power Spectrum ({mother.capitalize()})", fontsize=fontSize
        )
        bx.set_ylabel("Period (Minute)", fontsize=fontSize)
        Yticks = 2 ** np.arange(
            np.ceil(np.log2(period.min())), np.ceil(np.log2(period.max()))
        )
        bx.set_yticks(np.log2(Yticks))
        bx.set_yticklabels(Yticks)

        # Add colorbar next to the second sub-plot with a thicker width
        dx = plt.axes([0.8, 0.37, 0.13, 0.28], sharex=ax)
        divider = make_axes_locatable(dx)
        cax = divider.append_axes("right", size="20%", pad=0.05)
        cbar = plt.colorbar(
            plt.cm.ScalarMappable(
                cmap=plt.cm.viridis,
                norm=plt.Normalize(
                    vmin=np.log2(levels).min(), vmax=np.log2(levels).max()
                ),
            ),
            cax=cax,
        )
        cbar.set_label("Power (log2 scale)", fontsize=fontSize)
        dx.axis("off")

        # Third sub-plot, the scale averaged wavelet spectrum.
        cx = plt.axes([0.1, 0.07, 0.8, 0.2], sharex=ax)
        # dx.axhline(signif, color="k", linestyle="--", linewidth=1.0)
        cx.plot(t, scale_avg, "k-", linewidth=1.5)
        cx.set_title("c) Scale-Averaged Power", fontsize=fontSize)
        cx.set_xlabel("Time (min)", fontsize=fontSize)
        cx.set_ylabel(f"Average variance [cm]", fontsize=fontSize)
        cx.grid()

        ax.set_xlim([t.min(), t.max()])

        plt.savefig(
            f"{surge_img_save_dir}/surge_wavelet_{station_en}_{surge_time}.png", dpi=300
        )
        plt.close()
