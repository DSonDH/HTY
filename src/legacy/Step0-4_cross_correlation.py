# ─────────────────── 기본 모듈
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import signal
from scipy.signal import detrend
from typing import List, Tuple, Dict
from matplotlib import font_manager, rc
import matplotlib.dates as mdates

sys.path.append("/home/wsy/share/hty2025")
from data.recorded_station_codes import (
    khoa_tideObs_en2kr,
    khoa_tideObs_kr2en,
    kma_asos_kr2code,
    kma_buoy_kr2code,
    khoa_buoy_kr2code,  # 부이 관측소 명->코드
    khoa_tideObs_kr2code,
)
from data.recorded_dates_24hRange import TYPHOON  # list[(start, end)]


# ─────────────────── config
class CFG:
    years = range(2013, 2024)
    data_root = "./data/model_input/2023"  # 연도별 조위, 부위 CSV 상위 폴더
    out_dir = "./src/wsy_test/results/"  # img save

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

    data_resources = {
        "Incheon": {
            "kma_buoy": [22101, 22108, 22102],
            "kma_asos_rain": [112],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0001",
        },
        "Janghang": {
            "kma_buoy": [22108, 22102],
            "kma_asos_rain": [140],
            "river": [3014690, 3014650],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0024",
        },
        "Tongyeong": {
            "kma_buoy": [22103, 22104],
            "kma_asos_rain": [162],
            "river": [],
            "khoa_buoyNtide": ["KG_0025"],
            "tide_station": "DT_0014",
        },
        "Yeonggwang": {
            "kma_buoy": [22107, 22102],
            "kma_asos_rain": [252],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0003",
        },
        "Mokpo": {
            "kma_buoy": [22103, 22107],
            "kma_asos_rain": [165],
            "river": [5008690, 5004698],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0007",
        },
        "Jindo": {
            "kma_buoy": [22107, 22102],
            "kma_asos_rain": [175],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0028",
        },
        "Wando": {
            "kma_buoy": [22103, 22107],
            "kma_asos_rain": [170],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0027",
        },
        "Yeosu": {
            "kma_buoy": [22103, 22107],
            "kma_asos_rain": [168],
            "river": [],
            "khoa_buoyNtide": ["KG_0025"],
            "tide_station": "DT_0016",
        },
        "Busan": {
            "kma_buoy": [22104],
            "kma_asos_rain": [159],
            "river": [],
            "khoa_buoyNtide": ["KG_0025", "TW_0062"],
            "tide_station": "DT_0005",
        },
        "Sokcho": {
            "kma_buoy": [22105, 21229, 22106],
            "kma_asos_rain": [90],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0012",
        },
        "Jeju": {
            "kma_buoy": [22107],
            "kma_asos_rain": [184],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0004",
        },
        "Seongsanpo": {
            "kma_buoy": [22107],
            "kma_asos_rain": [188],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0022",
        },
        "Seogwipo": {
            "kma_buoy": [22107],
            "kma_asos_rain": [189],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0010",
        },
    }

    khoa_buoy_kr2code = {
        # 관측소 명, 관측소 번호, 위도, 경도, 최신관측시간
        "감천항": "TW_0088",  # 	35.052	129.003	2024-08-29 11:10:00
        "경인항": "TW_0077",  # 	37.523	126.592	2024-09-03 18:50:00
        "경포대해수욕장": "TW_0089",  # 	37.808	128.931	2024-09-03 18:50:00
        "고래불해수욕장": "TW_0095",  # 	36.58	129.454	2024-09-03 18:50:00
        "광양항": "TW_0074",  # 	34.859	127.792	2024-09-03 18:50:00
        "군산항": "TW_0072",  # 	35.984	126.508	2024-09-03 18:50:00
        "낙산해수욕장": "TW_0091",  # 	38.122	128.65	2024-09-03 18:50:00
        "남해동부": "KG_0025",  # 	34.222	128.419	2024-09-03 18:30:00
        "대천해수욕장": "TW_0069",  # 	36.274	126.457	2024-09-03 18:50:00
        "대한해협": "KG_0024",  # 	34.919	129.121	2024-09-03 18:30:00
        "마산항": "TW_0085",  # 	35.103	128.631	2024-09-03 18:50:00
        "망상해수욕장": "TW_0094",  # 	37.616	129.103	2024-09-03 18:50:00
        "부산항": "TW_0087",  # 	35.091	129.085	2024-09-03 18:50:00
        "부산항신항": "TW_0086",  # 	35.043	128.761	2024-09-03 18:50:00
        "상왕등도": "TW_0079",  # 	35.652	126.194	2024-09-03 18:50:00
        "생일도": "TW_0081",  # 	34.258	126.96	2024-09-03 18:50:00
        "속초해수욕장": "TW_0093",  # 	38.198	128.631	2024-09-03 18:50:00
        "송정해수욕장": "TW_0090",  # 	35.164	129.219	2024-09-03 18:50:00
        "여수항": "TW_0083",  # 	34.794	127.808	2024-09-03 18:50:00
        "완도항": "TW_0078",  # 	34.325	126.763	2024-09-03 18:50:00
        "우이도": "TW_0080",  # 	34.543	125.802	2024-09-03 18:50:00
        "울릉도북동": "KG_0101",  # 	38.007	131.552	2024-09-03 18:30:00
        "울릉도북서": "KG_0102",  # 	37.742	130.601	2024-09-03 18:30:00
        "인천항": "TW_0076",  # 	37.389	126.533	2024-09-03 18:50:00
        "임랑해수욕장": "TW_0092",  # 	35.302	129.292	2024-09-03 18:50:00
        "제주남부": "KG_0021",  # 	32.09	126.965	2024-09-03 18:30:00
        "제주해협": "KG_0028",  # 	33.7	126.59	2024-09-03 18:30:00
        "중문해수욕장": "TW_0075",  # 	33.234	126.409	2024-09-03 18:50:00
        "태안항": "TW_0082",  # 	37.006	126.27	2024-09-03 18:50:00
        "통영항": "TW_0084",  # 	34.773	128.46	2024-09-03 18:50:00
        "평택당진항": "TW_0070",  # 	37.136	126.54	2024-09-03 18:50:00
        "한수원_고리": "HB_0002",  # 	35.318	129.314	2024-09-03 18:56:00
        "한수원_기장": "HB_0001",  # 	35.182	129.235	2024-09-03 18:56:00
        "한수원_나곡": "HB_0009",  # 	37.119	129.395	2024-09-03 18:56:00
        "한수원_덕천": "HB_0008",  # 	37.1	129.404	2024-09-03 18:56:00
        "한수원_온양": "HB_0007",  # 	37.019	129.425	2024-09-03 18:56:00
        "한수원_진하": "HB_0003",  # 	35.384	129.368	2024-09-03 18:56:00
        "해운대해수욕장": "TW_0062",  # 	35.148	129.17	2024-09-03 18:50:00
    }

    resample_rule = "30T"  # 30‑minute (time interval) - 모델입력은 60T (1시간)
    lead_lag_h = 24  # 태풍 전·후 확장 시간 (h)

    # 부이 컬럼 매핑(한글 → 영문 라벨)
    param_map: Dict[str, str] = {
        "기압": "pressure",  # "기압": "ap",
        "풍속": "wind_speed",  # "풍속": "ws",
        "유의파고": "wave_height",  # "유의파고": "wh",
    }


cfg = CFG()
os.makedirs(cfg.out_dir, exist_ok=True)


# ─────────────────── 데이터 로더
# 조사원 조위관측소 데이터에서 잔차구하기
def load_residual(station_kr) -> pd.Series:
    res_ = []
    data_path = os.listdir(cfg.data_root)
    files = [f for f in data_path if "조위관측소" in f and station_kr in f]
    assert len(files) == 1
    df = (
        pd.read_csv(os.path.join(cfg.data_root, files[0]), encoding="euc-kr")
        .loc[:, ["시간", "조위", "예측조위"]]
        .rename(columns={"시간": "datetime"})
        .set_index("datetime")
    )
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    res_.append(df["조위"] - df["예측조위"])
    res = pd.concat(res_).sort_index().resample(cfg.resample_rule).mean()
    return res.dropna()


# KMA : 기상청, KHOA : 조사원
# dict_features = cfg.data_resources[cfg.station] (ex. data_resources["Tongyeong"]["khoa_buoyNtide"]


def load_khoa_buoy(station_en: str) -> dict:
    """
    각 부이별로 station에 맞는 부이 데이터프레임을 반환
    반환 형태: {부이 관측소명(한글): DataFrame, ...}
    """
    data_path = os.listdir(cfg.data_root)
    code_buoy = cfg.data_resources[station_en]["khoa_buoyNtide"]
    buoy_kr2code = cfg.khoa_buoy_kr2code

    df_dict = {}

    if not code_buoy:
        # 빈 리스트면 df_dict (빈 dict) 반환
        return df_dict

    for code in code_buoy:
        # (1) 부이 코드 → 관측소명(한글) 매핑 체크
        kr_names = [k for k, v in buoy_kr2code.items() if v == code]

        assert (
            len(kr_names) > 0
        ), f"부이 코드 {code}에 해당하는 관측소명(kr_name)이 없음"
        kr_name = kr_names[0]

        # (2) 실제 파일 탐색
        files = [
            f
            for f in data_path
            if "조사원" in f
            and "부이" in f
            and str(code) in f  # station별 해당 부이 code에 맞는 파일 탐색
        ]
        assert (
            len(files) == 1
        ), f"부이 코드 {code} ({kr_name})에 해당하는 파일이 {len(files)}개입니다: {files}"

        # (3) 파일 읽기 및 전처리
        df = pd.read_csv(
            os.path.join(cfg.data_root, files[0]),
            encoding="euc-kr",
            parse_dates=["시간"],
            index_col="시간",
        )
        df.sort_index(inplace=True)
        df_proc = df[cfg.param_map.keys()].resample(cfg.resample_rule).mean()

        df_dict[kr_name] = df_proc

    return df_dict


def cross_correlation(x: np.ndarray, y: np.ndarray):
    """
    두 시계열 간 정규화된 교차상관 계산
    """
    n = len(x)
    x0, y0 = x - x.mean(), y - y.mean()

    # y0 = y0[40:-40]

    # x0: 145  # target
    # y0: 65  # source
    full = signal.correlate(x0, y0, mode="full")  # 209, x0 + y0 - 1
    valid = signal.correlate(x0, y0, mode="valid")  # 81, x0 - y0 + 1
    same = signal.correlate(x0, y0, mode="same")  # 145, x0의 모양을 따름

    denom = np.sqrt(np.sum(x0**2) * np.sum(y0**2))
    corr = full / denom
    lags = np.arange(-n + 1, n)
    return lags, corr

def cross_correlate_with_nan(x: np.ndarray, y: np.ndarray, mode="full"):
    """
    결측치(np.nan)가 포함된 두 시계열의 교차상관을 계산.
    각 시프트(지연)마다 겹치는 구간에서 nan이 아닌 값만 사용하여 상관계수를 계산.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.ndim == 1 and y.ndim == 1, "x, y must be 1D arrays"
    n = len(x)
    m = len(y)
    if mode == "full":
        out_len = n + m - 1
        lags = np.arange(-m + 1, n)
    elif mode == "same":
        out_len = n
        lags = np.arange(-(m // 2), n - m // 2)
    elif mode == "valid":
        out_len = max(n, m) - min(n, m) + 1
        lags = np.arange(0, out_len)
    else:
        raise ValueError("mode must be 'full', 'same', or 'valid'")

    corr = np.full(out_len, np.nan)
    for i, lag in enumerate(lags):
        if lag < 0:
            x_slice = x[:lag]  # lag<0: x 앞부분, y 뒷부분
            y_slice = y[-lag:]
        elif lag > 0:
            x_slice = x[lag:]
            y_slice = y[:-lag]
        else:
            x_slice = x
            y_slice = y

        # nan이 아닌 값만 사용
        mask = ~np.isnan(x_slice) & ~np.isnan(y_slice)
        if np.sum(mask) < 2:
            continue
        x0 = x_slice[mask] - np.mean(x_slice[mask])
        y0 = y_slice[mask] - np.mean(y_slice[mask])
        
        denom = np.sqrt(np.sum(x0**2) * np.sum(y0**2))
        if denom == 0:
            continue

        corr[i] = np.sum(x0 * y0) / denom

    return lags, corr


def plot_xcorr(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    lags_sec: np.ndarray,
    corr_raw: np.ndarray,
    time_index: pd.DatetimeIndex,
    station: str,
    buoy_kr_name: str,
    param_kr: str,
    param_en: str,
    t_start: pd.Timestamp,
    t_end: pd.Timestamp,
    save: str,
    unit: str = "hour",
    z_conf: float = 2.576,  # 99% CI
):
    # --- 단위 및 시간축
    factor = 3600 if unit == "hour" else 60
    # xlabel = "Time [h]" if unit == "hour" else "Time [min]"
    # t = np.arange(len(x_raw)) * dt_sec / factor

    # --- CI 계산
    N = len(corr_raw)
    ci = z_conf / np.sqrt(N)

    # --- Figure & subplots: 마지막 subplot을 1.2배 크게
    fig, axs = plt.subplots(
        3,
        1,
        figsize=(10, 13),
        gridspec_kw={"height_ratios": [1, 1, 1.2]},  # 3번째 subplot을 1.2배 크게
        constrained_layout=True,
    )
    fig.suptitle(
        f"{station} 조위관측소 ↔ {buoy_kr_name} 부이 ({kr}) 상관분석 \n{t_start:%F %R} ~ {t_end:%F %R}",
        fontsize=16,
        fontweight="bold",
    )

    # 공통 날짜 포맷터
    locator = mdates.AutoDateLocator()
    formatter = mdates.DateFormatter("%m/%d\n%H:%M")

    # ── (1) 잔차 시계열
    axs[0].plot(time_index, x_raw, color="k", lw=1.5)
    axs[0].set_title(f"\n{station} 잔차 (Residual)", fontsize=13)
    # axs[0].set_xlabel(xlabel)
    axs[0].set_ylabel("residual (cm)", fontsize=11)
    axs[0].grid(True, ls="--", lw=0.8, alpha=0.6)
    axs[0].xaxis.set_major_locator(locator)
    axs[0].xaxis.set_major_formatter(formatter)
    plt.setp(
        axs[0].get_xticklabels(), ha="center"
    )  # x-tick 레이블을 30° 회전 (rotation=30,)
    # axs[0].xaxis.set_major_locator(mtick.MaxNLocator(7))
    # axs[0].yaxis.set_major_locator(mtick.MaxNLocator(5))

    # ── (2) 부이 시계열
    axs[1].plot(time_index, y_raw, color="#ff7f00", lw=1.5)
    axs[1].set_title(f"\n{buoy_kr_name} {param_kr} ({param_en})", fontsize=13)
    # axs[1].set_xlabel(xlabel)
    axs[1].set_ylabel(f"{param_en}", fontsize=11)  # or f"{param_kr}")
    axs[1].grid(True, ls="--", lw=0.8, alpha=0.6)
    axs[1].xaxis.set_major_locator(locator)
    axs[1].xaxis.set_major_formatter(formatter)
    plt.setp(
        axs[1].get_xticklabels(), ha="center"
    )  # x-tick 레이블을 30° 회전 (rotation=30,)/ ha: 글자 정렬렬

    # ── (3) Cross-correlation
    lag_h = lags_sec / factor
    axs[2].plot(
        lag_h,
        corr_raw,
        color="b",
        lw=2,
        alpha=0.95,
        label="cross-correlation(상관계수)",
    )
    axs[2].axhspan(-ci, ci, color="lightgrey", alpha=0.9)  # , label="99% C")
    axs[2].axhline(0, color="k", ls="--", lw=0.8)

    # 의미 있는 피크: max/min 둘 중 lag=0에 가까운 쪽
    idx_max, idx_min = np.argmax(corr_raw), np.argmin(corr_raw)
    val_max, val_min = corr_raw[idx_max], corr_raw[idx_min]
    lag_max, lag_min = lag_h[idx_max], lag_h[idx_min]

    # max, min 모두 저장
    peaks = [
        {"lag": lag_max, "corr": val_max, "color": "green", "label": "양(+)의 상관 = "},
        {"lag": lag_min, "corr": val_min, "color": "red", "label": "음(-)의 상관 = "},
    ]

    # 절댓값이 더 큰 것 중 lag=0에 가까운 쪽만 남기기
    # abs_max = max(peak_candidates, key=lambda d: abs(d["corr"]))["corr"] # corr 절댓값이 더 큰거
    # best_peaks = [d for d in peak_candidates if abs(d["corr"]) == abs(abs_max)]

    # Lag가 0에 더 가까운 것
    best_peak = min(peaks, key=lambda d: abs(d["lag"]))

    # 강조!
    axs[2].scatter(
        [best_peak["lag"]],
        [best_peak["corr"]],
        color=best_peak["color"],
        s=70,
        zorder=3,
        label=f'{best_peak["label"]}{best_peak["corr"]:.2f}',
    )  # ({best_peak["lag"]:.1f},
    axs[2].text(
        best_peak["lag"],
        best_peak["corr"] + (0.1 if best_peak["corr"] > 0 else -0.28),
        f'lag = {best_peak["lag"]:.1f}\ncorr = {best_peak["corr"]:.2f}',
        color=best_peak["color"],
        fontsize=12,
        ha="center",
        fontweight="bold",
    )

    axs[2].set_title(
        f"\n{station} 잔차 vs {buoy_kr_name} {param_kr} 교차상관분석",
        fontsize=13,
        fontweight="bold",
    )
    axs[2].set_xlabel(f"지연시간(lag) ({'h' if unit=='hour' else 'min'})")
    axs[2].set_ylabel("Norm. cross-correlation", fontsize=11)  # 상관계수
    axs[2].set_ylim(-1.2, 1.2)
    axs[2].grid(True, ls="--", lw=0.8, alpha=0.8)
    # axs[2].xaxis.set_major_locator(mtick.MaxNLocator(8))
    # axs[2].yaxis.set_major_locator(mtick.MaxNLocator(5))
    axs[2].legend(frameon=True, fontsize=11, fancybox=True, framealpha=0.95)

    # --- 저장
    fig.savefig(save, dpi=300)
    plt.close(fig)


# ─────────────────── 메인 태풍기간 x-corr 분석
# font_name = font_manager.FontProperties(fname="./malgun.ttf").get_name()
# rc("font", family=font_name)
# plt.rcParams["axes.unicode_minus"] = False

lead = pd.Timedelta(hours=cfg.lead_lag_h)

for station in cfg.stations_kr:
    station_en = khoa_tideObs_kr2en[station]
    residual = load_residual(station)
    buoy_dict = load_khoa_buoy(station_en)

    if not buoy_dict:  # buoy_dict가 false(빈 리스트)라면,
        print(f"[{station_en}] 부이 데이터 없음, 다음 station으로 넘어감")
        continue

    for buoy_kr_name, buoy_df in buoy_dict.items():  # 여러 부이 파일 반복
        for t_start, t_end in TYPHOON:
            p_s, p_e = pd.to_datetime(t_start), pd.to_datetime(t_end)
            win_s, win_e = p_s - lead, p_e + lead  # window
            res_seg = residual.loc[win_s:win_e].dropna()

            if len(res_seg) < 10:
                continue

            dt_sec = (res_seg.index[1] - res_seg.index[0]).total_seconds()
            pname = f"{station_en}_{buoy_kr_name}_{win_s:%Y%m%d%H%M}_{win_e:%Y%m%d%H%M}"

            # 부이 각 파라미터
            for kr, en in cfg.param_map.items():
                if kr not in buoy_df.columns:
                    continue

                buoy_seg = buoy_df[kr].loc[win_s:win_e].dropna()
                common = res_seg.index.intersection(
                    buoy_seg.index
                )  # 공통 시간 index 추출

                if len(common) < 10:
                    continue

                # 잔차와 인덱스 동기화 및 정렬
                res_w_common = (
                    pd.Series(res_seg, index=res_seg.index).loc[common].values
                )
                b_raw = buoy_seg.loc[common].astype(float)
                # b_dt = detrend(b_raw)  # 선형 추세만 제거

                dt_sec = (common[1] - common[0]).total_seconds()

                x_arr = res_w_common
                y_arr = b_raw  # b_dt

                lags, corr = cross_correlation(x_arr, y_arr)

                plot_xcorr(
                    x_arr,
                    y_arr,
                    lags * dt_sec,
                    corr,
                    time_index=common,
                    station=station,
                    buoy_kr_name=buoy_kr_name,
                    param_kr=kr,
                    param_en=en,
                    t_start=win_s,
                    t_end=win_e,
                    # title=f"{station_en} residual vs {en}\n{win_s:%F %R} ~ {win_e:%F %R}",
                    save=f"{cfg.out_dir}/{pname}_{en}_xcorr.png",
                    unit="hour",
                    z_conf=2.576,  # 99% CI
                )

                print(f"✔ {pname} {en} 완료")
