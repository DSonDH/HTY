'''
# 250714
# 1. corr함수 Nan처리 추가 + mode는 same으로 (lag는 +/- 24h) ✔
# 2. surge기간을 구간으로 구해서 (start, end)로 저장하지 말고, 중간값(샘플 기준 중간 시점(int)) 하나만 뽑고 window를 전/후 24h 시각화 ✔
# 3. best_peak 뽑는 로직 수정 -> 기압은 (-)상관 중 abs가 가장 큰 값/ 나머지는 (+)상관 중 abs가 가장 큰 값 (local optimun) 구하도록 ✔

# 250721
1. 해일고 기간 중 중앙값 추출 및 전후 48시간 잔차 및 부이 시계열 시각화, x-corr 결과 시각화는 mode=='same'으로 
2. 부이 선정 논리 전, 잔차+부이feature+CC 결과 시각화 (subplot)

# 250728
1. 모든 부이 × 모든 feature × 모든 surge_period 루프 돌면서, 각각의 best_peak 정보를 csv파일에 저장 (summary)
csv 파일에 해일고 기간별 cc값 저장

#250807
1. plot 시각화는 수행 X, 결과 모두 csv만 저장하도록

# TODO 2. 조위-부이 상관도(feature별) scatter 시각화 (csv 저장된 값을 바탕으로 ! )
# TODO 3. 최종 부이 상관계수 (mean) 스칼라로 저장 ! -> 해당 부이의 상관계수
#     (3. 모든 해일고 기간에 대해서, 전체 best_peak의 mean!계산-> scalar 로 해당 부이의 상관계수 선정 )
# TODO는 2025년 확대 관측소에 대한 csv 모두 저장 후 수행
'''

# ─────────────────── 기본 모듈
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import List, Tuple, Dict
from matplotlib import font_manager, rc

# FIXME : 수행 환경(sys.path) 수정 필요 
sys.path.append("/home/wsy/share/hty2025")
from data.recorded_station_codes import khoa_tideObs_kr2en 

# FIXME : test config 파일 -> 데이터 전처리 시 수정 및 fix 필요 
# (out_dir 및 filename함수 규칙 확인 - base_dir : sys.path 기반)
from config_CC_test import CFG, filename
cfg = CFG()
out_dir = CFG.get_out_dir()
os.makedirs(out_dir, exist_ok=True)

# ──── 0) 데이터 로더 ───────────────
# 조사원 조위관측소 데이터에서 잔차구하기
def load_residual(station_kr) -> pd.Series:
    res_ = []
    data_path = os.listdir(cfg.data_root)
    files = [
        f for f in data_path
        if "조위관측소" in f and station_kr in f 
        ]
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
# 모든 부이 데이터 불러옴
def load_buoy() -> Dict[str, pd.DataFrame]: 
    '''
    각 station별로 전체 부이 (기상청 + 조사원) 데이터와 상관도 분석을 위해 
    전체 부이 데이터 load!  
    반환 형태: {부이 관측소명(한글): DataFrame, ...}
    # data_root 폴더 내 '부이' CSV를 전부 읽어,
    # key=부이명(한글), value=DataFrame(시간인덱스, param_map 컬럼)
    '''
    df_dict = {}
    data_path = os.listdir(cfg.data_root)
    buoy_kr2code = cfg.buoy_kr2code
    
    # 모든 파일을 한 번에 훑으며, 관측소명이 파일명에 포함되어 있으면 바로 매핑
    for f in data_path:
        if "부이" not in f:
            continue
        for buoy_kr in buoy_kr2code.keys():
            if buoy_kr in f:
                df = pd.read_csv(
                    os.path.join(cfg.data_root, f),
                    encoding="euc-kr",
                    parse_dates=["시간"],
                    index_col="시간"
                )
                df.sort_index(inplace=True)
                # 실제 존재하는 컬럼만 추출 (없으면 skip)
                available_cols = [col for col in cfg.param_map.keys() if col in df.columns]
                if len(available_cols) == 0:
                    df_dict[buoy_kr] = None
                    print(f"파일 '{f}'에는 분석 대상 컬럼이 없습니다. (건너뜀) \n")
                    # continue
                    break
                df_proc = df[cfg.param_map.keys()].resample(cfg.resample_rule).mean()
                df_dict[buoy_kr] = df_proc
                break 
    return df_dict

# 이상해일고 추출
def get_surge_periods(
    residual: pd.Series,
    sigma_mul: float = 2,
    min_len: int = 1 # 최소 샘플 갯수
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    잔차 residual(11년치)에서, 매년(prev_year 1/1~12/31)의 std()를 이용해 threshold= sigma_mul*sigma_prev
    를 계산하고, 그 threshold로 다음 해(curr_year 1/1~12/31) 구간에서 surge(residual>=thr)를 추출. 
    - surge 구간을 '샘플 개수'로 판단. 
    - min_len: 분 단위 최소 연속 길이(예: resample이 30T면 min_len=4는 2시간), 샘플 갯수 최소 조건.
        ㄴ 예시대로 min_len=4면, 최소 2시간 연속으로 잔차가 2*sigma를 넘는 구간만 [surge]로 인정
    
    periods (= List[Tuple[pd.Timestamp, pd.Timestamp]]) 의 각 원소는 (시작시간, 종료시간)의 Timestamp 쌍 
    """
    periods = []
    
    # 년도별, station별 surge threshold를 딕셔너리로 저장하기
    surge_dict = {}
    # 예시) surge_dict = {'2013': 30, '2014': 33, ....}
        
    # 전체 연도 목록
    years = sorted(set(residual.index.year))
    for y in years:
        prev_year = y - 1
        if prev_year not in years:
            continue
        # 전년 데이터
        prev = residual[residual.index.year == prev_year]
        # 금년 데이터
        curr = residual[residual.index.year == y]
        if prev.empty or curr.empty:
            continue
        
        # threshold 계산 (전년 데이터의 sigma를 기반으로)
        thr = sigma_mul * prev.std()
        # ---- 여기서 surge_dict에 기록!
        surge_dict[y] = thr
        
        # 금년 중 surge 여부 mask
        # is_surge → pandas.Series (인덱스: 시각(datetime) / 값: True (surge임) or False (아님) )길이: curr와 동일 (1년치 샘플 개수)
        is_surge = curr >= thr
        
        # 연속 True 구간 추출 (run-length encoding)
        idx_list = list(is_surge.index) # is_surge.index = pd.Timestamp?
        start_idx = None

        for i, flag in enumerate(is_surge):
            if flag and start_idx is None:
                start_idx = i
            elif not flag and start_idx is not None:
                if (i - start_idx) >= min_len: #최소 샘플 갯수 충족
                    periods.append((idx_list[start_idx], idx_list[i-1]))
                start_idx = None
        # 마지막이 True로 끝난 경우
        if start_idx is not None and (len(is_surge) - start_idx) >= min_len:
            periods.append((idx_list[start_idx], idx_list[-1]))
    return periods, surge_dict

# ── 1) 교차상관 , best_peak 구하기  ─────────────────────
def cross_correlate_with_nan(x: np.ndarray, y: np.ndarray, mode="same"):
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

def best_peak(corr: np.ndarray, lags_h: np.ndarray, param_kr: str):
    # 선택 방식 수정 (250717) => AP: 음의 상관관계 선택, WH & WS : 양의 상관관계 선택
    param = param_kr.lower()
    idx_max, idx_min = np.argmax(corr), np.argmin(corr)
    peaks = [
        {"lag": lags_h[idx_max], "corr": corr[idx_max], "color": "green", "label": "양(+)의 상관 = "},
        {"lag": lags_h[idx_min], "corr": corr[idx_min], "color": "red",   "label": "음(-)의 상관 = "}
    ]

    # 조건별 필터링 (기압: 음의 상관, 풍속/유의파고: 양의 상관)
    if param == '기압':
        filtered = [d for d in peaks if d["corr"] < 0]
    elif param in ['풍속', '유의파고']:
        filtered = [d for d in peaks if d["corr"] > 0]
    else:
        raise ValueError("지원하지 않는 param_kr 값입니다.")

    if len(filtered) == 0:
        return None  # 조건에 맞는 피크가 없을 경우

    # lag=0에 가장 가까운 피크 선택
    best = min(filtered, key=lambda d: abs(d["lag"]))
    return best

def best_peak2(corr: np.ndarray, lags_h: np.ndarray):
    idx_max, idx_min = np.argmax(corr), np.argmin(corr)
    candidates = [
        {"corr": corr[idx_max], "lag": lags_h[idx_max],  "color": "green", "label": "양(+)의 상관 = "},
        {"corr": corr[idx_min], "lag": lags_h[idx_min],  "color": "red",   "label": "음(-)의 상관 = "},
    ]
    # lag=0에 가장 가까운 피크 선택
    return min(candidates, key=lambda d: abs(d["lag"]))


# ── 2) 시각화  ─────────────────────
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
    surge_thr_dict:Dict,
    unit: str = "hour",
    z_conf: float =2.576, # 임의 상수로 설정
    ):
    
    factor = 3600 if unit == "hour" else 60
    N = len(corr_raw)
    ci = z_conf / np.sqrt(N)
    
    # --- Figure & subplots: 마지막 subplot을 1.2배 크게
    fig, axs = plt.subplots(
        3, 1,
        figsize=(10, 13),
        gridspec_kw={'height_ratios': [1, 1, 1.2]}, # 3번째 subplot을 1.2배 크게
        constrained_layout=True
    )
    fig.suptitle(
        f"{station} 조위관측소 ↔ {buoy_kr_name} 부이 ({kr}) 상관분석 \n{t_start:%F %R} ~ {t_end:%F %R}",
        fontsize=16, fontweight='bold'
    )

    # 공통 날짜 포맷터
    locator = mdates.AutoDateLocator()
    formatter = mdates.DateFormatter('%m/%d\n%H:%M') 
    
    # ── (1) 잔차 시계열
    axs[0].plot(time_index, x_raw, color="k", lw=1.5)
    if surge_thr_dict is not None:
        years = {t.year for t in time_index}
        if len(years) == 1:
            year = years.pop()
            thr = surge_thr_dict.get(year)
            if thr is not None:
                axs[0].axhline(y=thr, color="r", ls="--", label=f"{year}년 2σ : {int(thr)}")
            axs[0].legend(fontsize=10)

    axs[0].set_title(f"\n{station} 잔차 (Residual)", fontsize=13)
    axs[0].set_ylabel("residual (cm)",fontsize=11)
    axs[0].grid(True, ls="--", lw=0.8, alpha=0.6)
    axs[0].xaxis.set_major_locator(locator)
    axs[0].xaxis.set_major_formatter(formatter)
    plt.setp(axs[0].get_xticklabels(), ha="center") # x-tick 레이블을 30° 회전 (rotation=30,)

    # ── (2) 부이 시계열
    axs[1].plot(time_index, y_raw, color="#ff7f00", lw=1.5)
    axs[1].set_title(f"\n{buoy_kr_name} {param_kr} ({param_en})", fontsize=13)
    axs[1].set_ylabel(f"{param_en}", fontsize=11) # or f"{param_kr}")
    axs[1].grid(True, ls="--", lw=0.8, alpha=0.6)
    axs[1].xaxis.set_major_locator(locator)
    axs[1].xaxis.set_major_formatter(formatter)
    plt.setp(axs[1].get_xticklabels(), ha="center") # x-tick 레이블을 30° 회전 (rotation=30,)/ ha: 글자 정렬렬

    # ── (3) Cross-correlation
    lag_h = lags_sec / factor
    axs[2].plot(lag_h, corr_raw, color="b", lw=2, alpha=0.95, label="cross-correlation(상관계수)")
    axs[2].axhspan(-ci, ci, color="lightgrey", alpha=0.9)
    axs[2].axhline(0, color="k", ls="--", lw=0.8)

    # local optimum 
    best = best_peak2(corr_raw, lag_h, param_kr)# min(peaks, key=lambda d: abs(d["lag"]))
    if best is not None:
        # 강조!
        axs[2].scatter([best["lag"]], [best["corr"]],
                    color=best["color"], s=70, zorder=3, label=f'{best["label"]}{best["corr"]:.2f}') #({best_peak["lag"]:.1f},
        axs[2].text(
            best["lag"],
            best["corr"] + (0.1 if best["corr"] > 0 else -0.28),
            f'lag = {best["lag"]:.1f}\ncorr = {best["corr"]:.2f}',
            color=best["color"], fontsize=12, ha="center", fontweight="bold"
        )
    
    axs[2].set_title(f"\n{station} 잔차 vs {buoy_kr_name} {param_kr} 교차상관분석", fontsize=13, fontweight='bold') 
    axs[2].set_xlabel(f"지연시간(lag) ({'h' if unit=='hour' else 'min'})")
    axs[2].set_ylabel("Norm. cross-correlation",fontsize=11) # 상관계수
    axs[2].set_ylim(-1.2, 1.2)
    axs[2].grid(True, ls="--", lw=0.8, alpha=0.8)
    axs[2].legend(frameon=True, fontsize=11, fancybox=True, framealpha=0.95)
    
    fig.savefig(save, dpi=300)
    plt.close(fig)


# ── 3) Main문 (custom)  ─────────────────────
# ===========(2013~2024) 해일고 전 구간 잔차 vs 부이 x-corr 분석==========
font_name = font_manager.FontProperties(fname="./malgun.ttf").get_name()
rc('font', family=font_name)
plt.rcParams['axes.unicode_minus'] = False
lead = float(cfg.lead_lag_h)
buoy_all_data = load_buoy()
param_map  = cfg.param_map
station_surge_dict={} # 관측소별, 연도별 해일고 값 (2-sigma)

for station in cfg.stations_kr: # 모든 조위관측소에 대해
    station_en = khoa_tideObs_kr2en[station]
    residual = load_residual(station)
    surge_periods, surge_dict = get_surge_periods(residual, sigma_mul=2) # 년도별, surge 구간 뽑아오기
    station_surge_dict[station] = surge_dict
    # print(surge_dict)
    # print(len(surge_periods))
    
    if not surge_periods:
        print(f"[{station}] surge 없음")
        continue

    # 모든 부이 x 모든 feature 변수 이중 반복
    for buoy_kr, df in buoy_all_data.items():
        if df is None or df.empty:
            continue   
        
        # FIXME: 저장 경로 구성 (코드 돌릴 때 config -> out_dir 확인) 
        # (1) 관측소 / 부이 하위폴더 경로
        sub_dir = os.path.join(out_dir, station, buoy_kr)
        os.makedirs(sub_dir, exist_ok=True)
        summary_rows = [] # 각 부이별로 csv에 저장할 요약

        for surge_idx, (start, end) in enumerate(surge_periods, 1): # 해일고 기간 전체
            # 중앙 샘플 시각(mid_time)만 선택
            seg_index = residual.loc[start:end].index
            if len(seg_index) == 0:
                continue
            mid_time = seg_index[len(seg_index)//2] 
            
            ws = mid_time - pd.Timedelta(hours=lead)   # surge(mid_time) 전후 2일 총 4일
            we = mid_time + pd.Timedelta(hours=lead)      
            res_seg = residual.loc[ws:we].dropna()
                
            for kr, en in param_map.items(): # 부이 features 
                if kr not in df.columns:
                    print(f"'{buoy_kr}-{kr}' 컬럼 없음")
                    continue
                buoy_seg = df[kr].loc[ws:we].dropna()
                common = res_seg.index.intersection(buoy_seg.index)
                if len(common) < 2:
                    continue   #  공통시간 존재 X
                x = res_seg.loc[common].values
                y = buoy_seg.loc[common].astype(float).values
                lags, corr = cross_correlate_with_nan(x, y, 'same')
                dt_sec = (common[1] - common[0]).total_seconds()
                
                lag_h = lags * dt_sec / 3600
                best = best_peak2(corr, lag_h, kr)
                
                # Append summary (csv 저장을 위해서)
                if best is not None:
                    summary_rows.append({
                        'station': station,
                        'residual': x,
                        'buoy': buoy_kr,
                        'buoy_seg': y,
                        'param_kr': kr,
                        'surge_idx': surge_idx,
                        'mid_time': mid_time,
                        'lag_h(optimal)': best['lag'],
                        'corr(optimal)': best['corr']
                    })

                # print(summary_rows)
                '''# (2) plot 저장 파일명: mid_time 기준 타임스탬프 사용
                ts  = mid_time.strftime("%Y%m%d%H%M")
                save_name = (
                    f"{station}_{buoy_kr}_{kr}_surge{surge_idx}_{ts}.png"
                )
                save_path = filename(sub_dir, save_name) 
                
                plot_xcorr(
                    x, y, lags * dt_sec, corr,
                    time_index=common,
                    station=station,
                    buoy_kr_name=buoy_kr,
                    param_kr=kr, param_en=en,
                    t_start=ws, t_end=we,
                    save=save_path,
                    surge_thr_dict=surge_dict,    
                )                                   
                print(f"✔ {buoy_kr} {kr} {en} surge{surge_idx} 완료, 저장: {save_path}")
                '''
                
        # 부이별 x-corr 결과 csv 저장 
        if summary_rows:
            cols = ['station', 'residual', 'buoy', 'buoy_seg', 'param_kr', 'surge_idx', 'mid_time', 'lag_h(optimal)', 'corr(optimal)']
            df_buoy = pd.DataFrame(summary_rows, columns=cols)
            # FIXME : sub_dir 수정 필요 
            csv_path = os.path.join(sub_dir, f"{station}_{buoy_kr}_surge_X-corr_summary.csv")
            df_buoy.to_csv(csv_path, index=False, encoding='euc-kr')
            print(f"✔ Saved summary CSV: {csv_path}")
            
