import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pycwt as wavelet

sys.path.append("/home/kjh/share/HTY")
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

    df["residual"] = df["조위"] - df["newPredTide"]

    residual = df["residual"]
    to_remove = []  # 이상치 제거할 시간 리스트
    if station_en == "Incheon":
        times_below_threshold = residual[(residual <= -100) | (residual >= 400)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Janghang":
        to_remove.extend(
            pd.date_range("2022-04-02 15:00:00", "2022-04-04 09:00:00", freq="T")
        )
        residual_2022 = residual["2022"]
        times_below_threshold = residual_2022[residual_2022 > 150].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Tongyeong":
        times_below_threshold = residual[residual < -50].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Yeonggwang":
        times_below_threshold = residual[(residual < -150) | (residual > 200)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Mokpo":
        times_below_threshold = residual[(residual < -100)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Jindo":
        times_below_threshold = residual[(residual < -100)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Wando":
        times_below_threshold = residual[(residual < -100) | (residual > 200)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Jeju":
        times_below_threshold = residual[(residual > 220)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Seongsanpo":
        times_below_threshold = residual[(residual < -80) | (residual > 100)].index
        to_remove.extend(times_below_threshold)
    elif station_en == "Seogwipo":
        times_below_threshold = residual[(residual < -75)].index
        to_remove.extend(times_below_threshold)

    df["residual"][to_remove] = np.nan  # -300cm 이하의 값은 NaN으로 처리

    # 해일고 시기: 11년 중 일 최고 residual이 의 z-score가 2 이상인 기간
    # daily로 해일고 시기가 나오므로, 분단위로 정확하게 기상해일 도달시간 따로 찾은거임
    # 그 작업은 wavelet transform을 통해서 진행함

    sigma = df["residual"].std()

    df["surge"] = df["residual"] >= 2 * sigma

    print(f"surge ratio for {station_en}: {df['surge'].sum() / len(df):.2%}")

    # TODO: 2일 간격으로 볼건지? 일단 모델 입력자료를 2일로 해가꼬 2일이 기준이긴 함.
    # 모델 입력자료를 2일로 한 이유는 lagging 길수록 성능이 좋아져서, 그러나 결측에 의한 샘플 손실도 늘어서 trade off로 2일 정함
    if draw_surge_time_series:
        # 모든 surge 가 true인 시점의 전후 2일 총 4일을 가시화
        window = pd.Timedelta(days=2)
        visualized_ranges = []

        for surge_time in df.index[df["surge"]]:
            start_time = surge_time - window
            end_time = surge_time + window

            # 이전에 시각화한 구간과 겹치면 skip
            if any((start_time < t[1]) and (start_time >= t[0]) for t in used_ranges):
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
    window = pd.Timedelta(days=1)
    used_ranges = []
    for surge_time in df.index[df["surge"]]:

        start_time = surge_time - window
        end_time = surge_time + window

        # 이전에 시각화한 구간과 겹치면 skip
        if any((start_time < t[1]) and (start_time >= t[0]) for t in used_ranges):
            continue

        used_ranges.append((start_time, end_time))

        df_tmp2 = df.loc[start_time:end_time]
        if len(df_tmp2) == 0:
            continue
        # TODO:FIXME: 10분 평균해서 진행하는게 해양학적으로 의미있는 주기를 확인할 수 있음 (1분간격은 too fine)
        # TODO:FIXME: 결측을 대체해서 진행하면 더 많은 건수 볼 수 있음. 날라가는 비율 적지는 않은듯?
        data = df_tmp2["residual"].values
        if np.isnan(data).any():
            print(f"Skipping {station_en} at {surge_time} due to NaN values in data.")
            continue

        # TODO FIXME debugging용
        # url = "http://paos.colorado.edu/research/wavelets/wave_idl/nino3sst.txt"
        # data = np.genfromtxt(url, skip_header=19)
        # data = np.repeat(data, 5)

        # x1 = np.linspace(0.0, 10, len(df_tmp2["residual"]) // 3, endpoint=False)
        # x2 = np.linspace(0.0, 10, len(df_tmp2["residual"]) // 3, endpoint=False)
        # x3 = np.linspace(0.0, 10, len(df_tmp2["residual"]) // 3, endpoint=False)
        # y1 = np.sin(1 * np.pi * x1)
        # y2 = np.append(y1, np.sin(4 * np.pi * x2))
        # data = np.append(y2, np.sin(8 * np.pi * x3))

        # t = np.arange(len(data))  # 시간 인덱스, 0부터 시작하는 정수 배열
        # data = (
        #     np.sin(2 * np.pi * t / 60)  # 1시간 주기 성분
        #     + 0.5 * np.sin(2 * np.pi * t / 30)  # 30분 주기 성분
        #     + 0.2 * np.sin(2 * np.pi * t / 10)  # 10분 주기 성분
        #     + 0.1 * np.random.randn(len(t))  # 백색 잡음
        # )

        # t = np.arange(len(data))  # 시간 인덱스, 0부터 시작하는 정수 배열
        # data = 5 * np.sin(2 * np.pi * 1 * t / 30)  # 진폭 5짜리 주기 성분
        # data += 0.5 * np.random.randn(len(t))  # 백색 잡음 추가
        # data[1000:1020] += 10  # 인위적인 이상치 추가

        # 다음 논문을 바탕으로 구현한 코드를 가져다 씀
        # (https://pycwt.readthedocs.io/en/latest/tutorial/cwt/#fn:2)
        # Torrence, C. and G. P. Compo, 1998: A Practical Guide to Wavelet Analysis.
        # https://journals.ametsoc.org/view/journals/atot/24/12/2007jtecho511_1.xml

        # wavelet transform을 위한 데이터 전처리
        p = np.polyfit(np.arange(len(data)), data, 1)
        linear_trend = np.polyval(p, np.arange(len(data)))
        data_noTrend = data - linear_trend
        std = data_noTrend.std()
        variance = std**2
        data_norm = data_noTrend / std

        try:
            # Lag-1 autocorrelation for red noise
            # Torrence & Compo (1998)의 방법론에 따르면, AR(1) 계수는 유의성 검정의
            # 기준 스펙트럼을 정의하는 데 핵심적인 요소
            # 근데 논문에서 제안한 수식이 안먹는 경우가 있어서 (루트안에 음수) 예외처리함
            # 내가 추가한 수식이랑 큰 차이는 없어보임
            alpha, _, _ = wavelet.ar1(data_norm)
        except:
            alpha = np.corrcoef(data_norm[:-1], data_norm[1:])[0, 1]

        # Wavelet Transform 수행
        # ======================================================================
        dt = 1  # FIXME: sampling interval, 시간해상도
        dj = 1 / 12  # FIXME scale resolution, 스케일 해상도
        s0 = 2 * dt  # Starting scale
        # J = 7 / dj  # FIXME number of scales, 스케일의 개수
        # 전체 주기 범위를 다 포함하도록 재조정 (gpt추천, 왜 잘되는지는 모름 거의 모든 항 잘 맞히는듯!)
        J = int(np.log2(len(data) * dt / s0) / dj)
        mother = (
            "morlet"  # FIXME morlet, paul, dog, mexicanhat: Wavelet mother function
            # 기상해일 선행연구에서는 morlet을 사용했다고 함.
        )

        # W : numpy.ndarray
        #     Wavelet transform according to the selected mother wavelet.
        #     Has (J+1) x N dimensions. 복소계수 행렬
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
            data_norm, dt, dj=dj, J=J, wavelet=mother
        )  # continuous wavelet transform

        # CWT 결과를 역변환하여 원래 신호 복원, 영 딴판으로 나오면 분석이 잘못된것임
        iwave = wavelet.icwt(wave, scales, dt, wavelet=mother)

        # real part: 신호의 특정시간과 주파수에서의 진폭정보: 에너지 분포, 진폭변화 분석에 사용
        # imginary part: 신호의 위상정보, 신호의 복잡한 구조를 표현: 신호의 위상변화나 주기성 분석에 사용
        iwave = np.real(iwave)
        iwave = iwave * std
        iwave = iwave + linear_trend  # 원래 신호 복원

        # wavelet power spectrum: 시간-주파수 영역에서의 에너지 분포
        power = (np.abs(wave)) ** 2

        # furier power spectrum: 주파수 영역에서의 에너지 분포
        fft_power = np.abs(fft) ** 2
        period = 1 / freqs

        # TODO FIXME
        # 스펙트럼 편향 보정, 다양한 스케일에서 스펙트럼 비교,
        # 통계적 유의성 검정에서도 일관된 기준 제공 ... 이라고 Liu et al. (2007)에서
        # 제안한거를 반영한거임 근데, 적어도 총해수위 분석관점에서는 너무 영역이 보수적으로 나오는 느낌?
        # 그렇다고 적용안하면 (주석처리하면) 너무 많은 영역이 유의미하다고 나옴
        # https://github.com/regeirk/pycwt/issues/27
        power /= scales[:, None]

        signif, fft_theor = wavelet.significance(
            1.0,
            dt,
            scales=scales,
            sigma_test=0,
            alpha=alpha,
            significance_level=0.95,
            wavelet=mother,
        )
        # signif 값이 29.1이라는 것은 특정 스케일에서 웨이블릿 파워가 29.1을
        # 초과할 경우, 해당 파워가 통계적으로 (95% 신뢰수준에서) 유의미하다는 것을 의미.
        # 즉, 해당 스케일에서의 파워가 29.1보다 크다면, 이는 단순한 잡음이 아닌
        # 실제 신호의 특징일 가능성이 높다. Torrence & Compo (1998)의 방법론에 기반
        sig95 = np.ones([1, len(data)]) * signif[:, None]
        sig95 = power / sig95
        # power를 sig95값으로 나누었으므로, 각 스케일과 시간에서의 파워 스펙트럼이
        # 유의성 임계값을 초과하는지를 판단할 수 있다. 즉, sig95의 값이 1보다 크면
        # 해당 영역이 통계적으로 유의하다는 의미

        # mother wavelet의 에너지 정규화 상수, 웨이블릿 종류따라 다름
        # period 2분에서 60분 사이의 스케일만 선택
        # FIXME: 해양학적으로 의미있는 부분만 선택해야함: 태풍 / 기상해일 등 주요시기의 주기가 어떻게 되는지?
        sel = np.nonzero(np.ravel((period >= 2) & (period <= 128)))[0]
        Cdelta = wavelet.wavelet._check_parameter_wavelet(mother).cdelta
        # Calculate scale-averaged power, but mask out regions outside the cone of influence (coi)
        scale_avg = (scales * np.ones((len(data), 1))).transpose()
        scale_avg = power / scale_avg  # As in Torrence and Compo (1998) equation 24
        scale_avg = variance * dj * dt / Cdelta * scale_avg[sel, :].sum(axis=0)

        # Mask out time points outside the cone of influence
        # 추가한 코든데, 양 끝 shading부분이 너무 유의미하다고 구라치면 날려버림
        period_sel = period[sel]
        coi_mask = period_sel[:, None] <= coi  # shape: (len(sel), len(data))
        valid_mask = coi_mask.all(axis=0)  # shape: (len(data),)
        scale_avg_masked = np.copy(scale_avg)
        scale_avg_masked[~valid_mask] = np.nan
        scale_avg = scale_avg_masked

        scale_avg_signif, tmp = wavelet.significance(
            variance,
            dt,
            scales,
            2,
            alpha,
            significance_level=0.95,
            dof=[scales[sel[0]], scales[sel[-1]]],
            wavelet=mother,
        )

        # 가시화 코드
        # ======================================================================
        t = np.arange(len(data))
        fontSize = 15

        # Prepare the figure
        plt.close("all")
        plt.ioff()
        figProperties = dict(figsize=(11, 10), dpi=72)
        fig = plt.figure(**figProperties)
        fig.suptitle(
            f"Wavelet Transform at {station_en} ({surge_time})", fontsize=fontSize
        )
        # First sub-plot, the original time series anomaly and inverse wavelet
        # transform.
        ax = plt.axes([0.1, 0.7, 0.8, 0.2])  # x, y, width, height
        ax.plot(t, iwave, "-", linewidth=1, color=[0.5, 0.5, 0.5])
        ax.plot(t, data, "k", linewidth=1.5)
        ax.axhline(y=2 * sigma, color="r", linestyle="--", label="2σ Surge Threshold")
        ax.set_title("a) Residual Time Series", fontsize=fontSize)
        ax.set_ylabel(f"Surge [cm]", fontsize=fontSize)
        ax.grid()
        ax.legend(
            ["Inverse Wavelet Transform", "Residual Time Series"],
            loc="upper right",
            fontsize=fontSize / 1.5,
        )

        # Second sub-plot, the normalized wavelet power spectrum and significance
        # level contour lines and cone of influece hatched area. Note that period
        # scale is logarithmic.
        bx = plt.axes([0.1, 0.35, 0.8, 0.28], sharex=ax)
        levels = [0.03125, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]  # FIXME
        bx.contourf(  # power spectrum 그리기
            t,
            np.log2(period),
            np.log2(power),
            # np.log2(levels),  # FIXME
            extend="both",
            cmap=plt.cm.viridis,
        )
        extent = [t.min(), t.max(), 0, max(period)]
        bx.contour(  # significance level contour lines
            t,
            np.log2(period),
            sig95,
            [-99, 1],  # FIXME 원래 설정값: [-99, 1]
            # : 1을 넘으면 sig95를 넘었으므로 유의미한 값이라는 뜻
            colors="k",
            linewidths=2,
            extent=extent,
        )

        # np.log2(period[-1:])값 초과면 절삭
        coi_boundary = np.minimum(np.log2(coi)[5:-5], np.log2(period[-1:]))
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
                    coi_boundary,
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
        bx.set_ylabel("Period [min]", fontsize=fontSize)
        Yticks = 2 ** np.arange(
            np.ceil(np.log2(period.min())), np.ceil(np.log2(period.max()))
        )
        bx.set_yticks(np.log2(Yticks))
        bx.set_yticklabels(Yticks)

        # Add colorbar next to the second sub-plot with a thicker width
        dx = plt.axes([0.8, 0.35, 0.13, 0.28], sharex=ax)
        divider = make_axes_locatable(dx)
        cax = divider.append_axes("right", size="20%", pad=0.05)
        cbar = plt.colorbar(
            plt.cm.ScalarMappable(
                cmap=plt.cm.viridis,
                norm=plt.Normalize(
                    vmin=np.log2(power).min(), vmax=np.log2(power).max()
                ),
            ),
            cax=cax,
        )
        cbar.set_label("Power [cm2/min]", fontsize=fontSize)
        dx.axis("off")

        # Third sub-plot, the scale averaged wavelet spectrum.
        cx = plt.axes([0.1, 0.07, 0.8, 0.2], sharex=ax)
        cx.axhline(scale_avg_signif, color="k", linestyle="--", linewidth=1.0)
        cx.plot(t, scale_avg, "k-", linewidth=1.5)
        cx.set_title("c) Scale-Averaged Power", fontsize=fontSize)
        cx.set_xlabel("Time (min)", fontsize=fontSize)
        cx.set_ylabel(f"Average variance [cm2]", fontsize=fontSize)
        cx.grid()

        ax.set_xlim([t.min(), t.max()])
        if not os.path.exists(surge_img_save_dir):
            os.makedirs(surge_img_save_dir)
        safe_surge_time = str(surge_time).replace(":", "-").replace(" ", "_")
        plt.savefig(
            f"{surge_img_save_dir}/surge_wavelet_{station_en}_{safe_surge_time}.png",
            dpi=300,
        )
        plt.close()
