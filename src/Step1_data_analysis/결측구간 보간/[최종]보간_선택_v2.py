# -*- coding: utf-8 -*-
"""
총해수위 예측 입력자료 결측 보간 통합 스크립트 (안전 보간/클리핑 강화판)

변경 핵심:
- CubicSpline 대신 단조 스플라인(PCHIP) 우선 사용(폴백: CubicSpline → time 선형)
- 잔차 보간값을 관측 잔차의 견고 범위(robust bounds)로 clip 하여 과도 진동 방지
- 조위: (관측-예측조위) 잔차 보간 + 120분 초과 미보간 유지
- 기압/유량: FFT로 주기 성분 추출 → 잔차 안전 보간(+clip) → 복원
- 풍속/유의파고: 안전 보간(+clip) 후 상한 초과는 NaN으로 되돌림(재보간 안 함)
- 칼만 필터는 “보간된 지점”에만 적용
- 마커 컬럼: <변수>_보간 에 보간된 위치만 "True", 그 외 빈칸("")

입출력 경로:
  입력:  /home/lsh/share/time_QC/<타입>/{station}/*.csv
  출력:  /home/lsh/share/time_QC/interpolation/<타입>/{station}/동일파일명.csv

사용 예:
    python interpolate_all.py --type ASOS
    python interpolate_all.py --type 해양관측부이
    python interpolate_all.py --type 해양기상부이
    python interpolate_all.py --type 조위관측소
    python interpolate_all.py --type 홍수통제소
"""

import os
import glob
import argparse
import traceback
from typing import Optional, Sequence, Tuple, Dict

import numpy as np
import pandas as pd

# ----- SciPy Interpolators (optional, prefer PCHIP) -----
try:
    from scipy.interpolate import PchipInterpolator
    PCHIP_OK = True
except Exception:
    PCHIP_OK = False

try:
    from scipy.interpolate import CubicSpline
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

# --------------------------- 경로 설정 ---------------------------
INPUT_BASES: Dict[str, str] = {
    "ASOS":        r"/home/lsh/share/time_QC/ASOS",
    "해양관측부이": r"/home/lsh/share/time_QC/marine_buoy",
    "해양기상부이": r"/home/lsh/share/time_QC/ocean_buoy",
    "조위관측소":   r"/home/lsh/share/time_QC/tidestation",
    "홍수통제소":   r"/home/lsh/share/time_QC/water_station",
}
OUTPUT_BASE = r"/home/lsh/share/time_QC/interpolation_최종"

# --------------------------- 공통 유틸 ---------------------------

def _read_csv_robust(path: str) -> pd.DataFrame:
    """
    CP949/UTF-8-SIG 자동 판별 + 혼합타입 경고 방지.
    - 모든 컬럼을 일단 문자열(dtype=str)로 로드 → DtypeWarning 방지
    - low_memory=False 로 청크 기반 타입추론 비활성화
    - 자주 보이는 결측 표기들을 NaN 으로 통일
    - 공백 트리밍
    """
    common_kwargs = dict(
        dtype=str,                 # 혼합 타입 경고 방지
        low_memory=False,          # 청크 타입추론 끄기
        na_values=["", " ", "-", "NA", "N/A", "NaN", "nan", "null", "NULL"],
        keep_default_na=True,
    )
    last_err = None
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            df = pd.read_csv(path, encoding=enc, **common_kwargs)
            # 공백 제거(양쪽)
            df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
            return df
        except Exception as e:
            last_err = e
            continue
    # 마지막 시도: 인코딩 자동
    return pd.read_csv(path, **common_kwargs)


def _write_csv_robust(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")

def _ensure_datetime_index(df: pd.DataFrame, time_col: str = "시간") -> pd.DataFrame:
    if time_col not in df.columns:
        raise ValueError(f"시간 컬럼 '{time_col}'이(가) 존재하지 않습니다.")
    x = df.copy()
    x[time_col] = pd.to_datetime(x[time_col])
    x = x.set_index(time_col).sort_index()
    return x

def _nan_runs(mask: np.ndarray) -> Sequence[Tuple[int, int]]:
    if mask.size == 0:
        return []
    diff = np.diff(mask.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, mask.size]
    return list(zip(starts, ends))

def _long_gap_mask(s: pd.Series, max_minutes: int) -> pd.Series:
    """max_minutes를 초과하는 NaN 구간 전체를 True로 마스킹."""
    is_nan = s.isna().values
    runs = _nan_runs(is_nan)
    mask = pd.Series(False, index=s.index)
    for a, b in runs:
        if b <= a:
            continue
        # 구간 길이(분): 시작과 끝 인덱스의 시간차
        dur_min = (s.index[b-1] - s.index[a]).total_seconds() / 60.0
        if dur_min > max_minutes:
            mask.iloc[a:b] = True
    return mask

def _safe_interpolate(s: pd.Series) -> pd.Series:
    """
    단조 스플라인(PCHIP) → CubicSpline → time 선형 순 폴백.
    내삽만 수행.
    """
    s = s.copy().astype(float)
    t = s.index.view(np.int64) / 1e9  # seconds
    y = s.values
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return s  # 보간 불가

    try:
        if PCHIP_OK:
            f = PchipInterpolator(t[ok], y[ok])
            yhat = f(t)
        elif SCIPY_OK:
            cs = CubicSpline(t[ok], y[ok], bc_type="natural")
            yhat = cs(t)
        else:
            return s.interpolate(method="time", limit_direction="both")
        # 내삽 영역만 채우기
        tmin, tmax = t[ok].min(), t[ok].max()
        fill = (~ok) & (t >= tmin) & (t <= tmax)
        y[fill] = yhat[fill]
        return pd.Series(y, index=s.index, name=s.name)
    except Exception:
        return s.interpolate(method="time", limit_direction="both")

def _robust_bounds(s: pd.Series, expand: float = 0.2) -> Tuple[float, float]:
    """
    관측값의 견고한 상하한을 계산해 과도한 튐을 차단.
    기본: [q1 - 6*IQR, q3 + 6*IQR] 범위를 expand 비율만큼 확대.
    관측값이 너무 적을 때는 0.1%~99.9% 백분위 사용.
    """
    v = pd.to_numeric(s, errors="coerce").dropna()
    if len(v) < 10:
        lo, hi = v.quantile(0.001), v.quantile(0.999)
        span = (hi - lo) * expand
        return lo - span, hi + span

    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 6 * iqr, q3 + 6 * iqr
    span = (hi - lo) * expand
    return lo - span, hi + span

def _fft_trend(s: pd.Series, keep_ratio: float = 0.1) -> pd.Series:
    """FFT로 지배적 주기 성분 재구성 (NaN은 임시 선형보간으로 스펙 추정)."""
    y = s.astype(float).values
    n = len(y)
    if n < 8 or np.isnan(y).all():
        return pd.Series(np.zeros_like(y), index=s.index, name=s.name)
    # 스펙 추정용 임시 선형보간
    y_lin = pd.Series(y, index=s.index).interpolate("time").bfill().ffill().values
    Y = np.fft.rfft(y_lin)
    power = np.abs(Y) ** 2
    k = max(1, int(len(Y) * keep_ratio))
    keep_idx = np.argsort(power)[-k:]
    Y_filt = np.zeros_like(Y, dtype=complex)
    Y_filt[keep_idx] = Y[keep_idx]
    trend = np.fft.irfft(Y_filt, n=n)
    return pd.Series(trend, index=s.index, name=s.name)

def _apply_kalman_1d(
    s: pd.Series,
    process_var: float = 1e-3,
    meas_var: float = 1e-2,
    only_on_mask: Optional[pd.Series] = None,
) -> pd.Series:
    """1D 칼만 필터: only_on_mask가 있으면 해당 위치만 필터값 사용."""
    out = s.copy().astype(float).values
    x_est = 0.0
    p_est = 1.0
    for i, z in enumerate(out):
        if np.isnan(z):
            p_est = p_est + process_var
            continue
        p_pred = p_est + process_var
        K = p_pred / (p_pred + meas_var)
        x_est = x_est + K * (z - x_est)
        p_est = (1 - K) * p_pred
        out[i] = x_est
    res = pd.Series(out, index=s.index, name=s.name)
    if only_on_mask is not None:
        blended = s.copy().astype(float)
        m = only_on_mask.fillna(False).values
        blended.values[m] = res.values[m]  # 보간 지점만 칼만 값으로 교체
        return blended
    return res

def _post_cap_to_nan(s: pd.Series, cap: float) -> Tuple[pd.Series, pd.Series]:
    """보간 후 상한(cap) 초과값을 NaN으로 되돌림. 반환: (수정된 시리즈, 상한 초과 마스크)"""
    s2 = pd.to_numeric(s, errors="coerce").copy()
    changed_mask = (s2.notna()) & (s2 > cap)
    s2[changed_mask] = np.nan
    return s2, changed_mask

def _mask_to_col(mask: pd.Series) -> pd.Series:
    """True/빈칸 문자열 마커 컬럼으로 변환."""
    col = pd.Series("", index=mask.index, dtype="object")
    col[mask.fillna(False)] = "True"
    return col

# --------------------------- 공통 보간 빌딩 블록 ---------------------------

def _interp_with_bounds(s: pd.Series, max_gap_min: int, clip_expand: float = 0.2) -> Tuple[pd.Series, pd.Series]:
    """
    안전 보간 + 긴 결측 미보간 + 견고 클리핑 + 칼만(보간 지점).
    (캡/물리 상한 처리는 별도에서 수행)
    """
    long_mask = _long_gap_mask(s, max_minutes=max_gap_min)
    s_i = _safe_interpolate(s)
    s_i[long_mask] = np.nan
    lo, hi = _robust_bounds(s, expand=clip_expand)
    s_i = s_i.clip(lower=lo, upper=hi)
    interp_mask_only = (s.isna() & s_i.notna())
    s_k = _apply_kalman_1d(s_i, only_on_mask=interp_mask_only)
    return s_k, _mask_to_col(interp_mask_only)

def _interp_wind(s: pd.Series, max_gap_min=360) -> Tuple[pd.Series, pd.Series]:
    """풍속: 안전 보간(6h) + 견고 clip → 상한 15 적용(초과 NaN) → 칼만(보간 지점)."""
    long_mask = _long_gap_mask(s, max_minutes=max_gap_min)
    s_i = _safe_interpolate(s)
    s_i[long_mask] = np.nan
    # 견고 클리핑
    lo, hi = _robust_bounds(s)
    s_i = s_i.clip(lower=lo, upper=hi)
    # 상한 처리
    s_i, _ = _post_cap_to_nan(s_i, 15.0)
    interp_mask_only = (s.isna() & s_i.notna())  # 상한초과로 NaN 된 것은 보간으로 간주하지 않음
    s_k = _apply_kalman_1d(s_i, only_on_mask=interp_mask_only)
    return s_k, _mask_to_col(interp_mask_only)

def _interp_wave(s: pd.Series, max_gap_min=360) -> Tuple[pd.Series, pd.Series]:
    """유의파고: 안전 보간(6h) + 견고 clip → 상한 3 적용(초과 NaN) → 칼만(보간 지점)."""
    long_mask = _long_gap_mask(s, max_minutes=max_gap_min)
    s_i = _safe_interpolate(s)
    s_i[long_mask] = np.nan
    # 견고 클리핑
    lo, hi = _robust_bounds(s)
    s_i = s_i.clip(lower=lo, upper=hi)
    # 상한 처리
    s_i, _ = _post_cap_to_nan(s_i, 3.0)
    interp_mask_only = (s.isna() & s_i.notna())
    s_k = _apply_kalman_1d(s_i, only_on_mask=interp_mask_only)
    return s_k, _mask_to_col(interp_mask_only)

def _interp_pressure_fft(s: pd.Series, max_gap_min=360) -> Tuple[pd.Series, pd.Series]:
    """기압: FFT→잔차 안전 보간(6h)+견고 clip→복원 → 칼만(보간 지점)."""
    long_mask = _long_gap_mask(s, max_minutes=max_gap_min)
    trend = _fft_trend(s, keep_ratio=0.1)
    resid = s.astype(float) - trend
    resid_i = _safe_interpolate(resid)
    resid_i[long_mask] = np.nan
    # 잔차 견고 클리핑
    lo, hi = _robust_bounds(resid)
    resid_i = resid_i.clip(lower=lo, upper=hi)
    restored = (resid_i + trend).rename(s.name)
    interp_mask_only = resid.isna() & resid_i.notna()
    s_k = _apply_kalman_1d(restored, only_on_mask=interp_mask_only)
    return s_k, _mask_to_col(interp_mask_only)

def _interp_flow_fft(s: pd.Series, max_gap_min=360) -> Tuple[pd.Series, pd.Series]:
    """유량: FFT→잔차 안전 보간(6h)+견고 clip→복원 → 칼만(보간 지점)."""
    long_mask = _long_gap_mask(s, max_minutes=max_gap_min)
    trend = _fft_trend(s, keep_ratio=0.1)
    resid = s.astype(float) - trend
    resid_i = _safe_interpolate(resid)
    resid_i[long_mask] = np.nan
    # 잔차 견고 클리핑
    lo, hi = _robust_bounds(resid)
    resid_i = resid_i.clip(lower=lo, upper=hi)
    restored = (resid_i + trend).rename(s.name)
    interp_mask_only = resid.isna() & resid_i.notna()
    s_k = _apply_kalman_1d(restored, only_on_mask=interp_mask_only)
    return s_k, _mask_to_col(interp_mask_only)

# --------------------------- 요소별 파이프라인 ---------------------------

def interp_tide(df: pd.DataFrame) -> pd.DataFrame:
    """
    조위관측소:
      - 조위: (조위-예측조위) 잔차 안전 보간, 120분 초과 미보간, 견고 clip → 복원 → 칼만(보간 지점)
      - (존재 시) 기압: FFT→잔차 안전 보간(6h)+clip→복원 → 칼만
      - (존재 시) 풍속: 안전 보간(6h)+clip+상한15 → 칼만
      - (존재 시) 유의파고: 안전 보간(6h)+clip+상한3 → 칼만
    """
    required = ["시간", "조위", "예측조위"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"[조위관측소] 필수 컬럼 누락: {c}")
    x = _ensure_datetime_index(df, "시간")

    # 조위(핵심)
    obs  = x["조위"].astype(float)
    pred = x["예측조위"].astype(float)
    resid = (obs - pred).rename("resid(조위)")
    long_mask = _long_gap_mask(resid, max_minutes=120)

    resid_i = _safe_interpolate(resid)
    resid_i[long_mask] = np.nan
    # 과도 진동 방지: 잔차 견고 범위로 clip
    lo, hi = _robust_bounds(resid)
    resid_i = resid_i.clip(lower=lo, upper=hi)

    tide_out = (resid_i + pred).rename("조위")
    interp_mask_only = resid.isna() & resid_i.notna()

    x["조위"] = _apply_kalman_1d(tide_out, only_on_mask=interp_mask_only)
    x["조위_보간"] = _mask_to_col(interp_mask_only)

    # (존재 시) 기압/풍속/유의파고
    if "기압" in x.columns:
        val, m = _interp_pressure_fft(x["기압"].astype(float), max_gap_min=360)
        x["기압"] = val; x["기압_보간"] = m
    if "풍속" in x.columns:
        val, m = _interp_wind(x["풍속"].astype(float), max_gap_min=360)
        x["풍속"] = val; x["풍속_보간"] = m
    if "유의파고" in x.columns:
        val, m = _interp_wave(x["유의파고"].astype(float), max_gap_min=360)
        x["유의파고"] = val; x["유의파고_보간"] = m

    return x.reset_index()

def interp_asos(df: pd.DataFrame) -> pd.DataFrame:
    """
    ASOS:
      - 강수량: 미보간
      - 풍속: 안전 보간(6h)+clip+상한15 → 칼만(보간 지점)
      - 기압: FFT→잔차 안전 보간(6h)+clip→복원 → 칼만(보간 지점)
      - 풍향: 기준 없음(원본 유지)
    """
    required = ["시간"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"[ASOS] 필수 컬럼 누락: {c}")
    x = _ensure_datetime_index(df, "시간")

    if "풍속" in x.columns:
        val, m = _interp_wind(x["풍속"].astype(float), max_gap_min=360)
        x["풍속"] = val; x["풍속_보간"] = m
    if "기압" in x.columns:
        val, m = _interp_pressure_fft(x["기압"].astype(float), max_gap_min=360)
        x["기압"] = val; x["기압_보간"] = m
    # 강수량/풍향: 원본 유지
    return x.reset_index()

def interp_marine_buoy(df: pd.DataFrame) -> pd.DataFrame:
    """
    해양관측부이 (marine_buoy):
      - 풍속: 안전 보간(6h)+clip+상한15 → 칼만
      - 유의파고: 안전 보간(6h)+clip+상한3 → 칼만
      - 기압: FFT→잔차 안전 보간(6h)+clip→복원 → 칼만
      - 풍향: 기준 없음(원본 유지)
    """
    required = ["시간"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"[해양관측부이] 필수 컬럼 누락: {c}")
    x = _ensure_datetime_index(df, "시간")

    if "풍속" in x.columns:
        val, m = _interp_wind(x["풍속"].astype(float), max_gap_min=360)
        x["풍속"] = val; x["풍속_보간"] = m
    if "유의파고" in x.columns:
        val, m = _interp_wave(x["유의파고"].astype(float), max_gap_min=360)
        x["유의파고"] = val; x["유의파고_보간"] = m
    if "기압" in x.columns:
        val, m = _interp_pressure_fft(x["기압"].astype(float), max_gap_min=360)
        x["기압"] = val; x["기압_보간"] = m
    return x.reset_index()

def interp_ocean_buoy(df: pd.DataFrame) -> pd.DataFrame:
    """
    해양기상부이 (ocean_buoy):
      - 풍속: 안전 보간(6h)+clip+상한15 → 칼만
      - 유의파고: 안전 보간(6h)+clip+상한3 → 칼만
      - 기압: FFT→잔차 안전 보간(6h)+clip→복원 → 칼만
      - 풍향: 기준 없음(원본 유지)
    """
    required = ["시간"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"[해양기상부이] 필수 컬럼 누락: {c}")
    x = _ensure_datetime_index(df, "시간")

    if "풍속" in x.columns:
        val, m = _interp_wind(x["풍속"].astype(float), max_gap_min=360)
        x["풍속"] = val; x["풍속_보간"] = m
    if "유의파고" in x.columns:
        val, m = _interp_wave(x["유의파고"].astype(float), max_gap_min=360)
        x["유의파고"] = val; x["유의파고_보간"] = m
    if "기압" in x.columns:
        val, m = _interp_pressure_fft(x["기압"].astype(float), max_gap_min=360)
        x["기압"] = val; x["기압_보간"] = m
    return x.reset_index()

def interp_water_station(df: pd.DataFrame) -> pd.DataFrame:
    """
    홍수통제소:
      - 유량: FFT→잔차 안전 보간(6h)+clip→복원 → 칼만
      - 수위: 기준 없음(원본 유지)
      - 관측소코드, *_flag 값은 무시(열은 유지 가능)
    """
    required = ["시간"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"[홍수통제소] 필수 컬럼 누락: {c}")
    x = _ensure_datetime_index(df, "시간")

    if "유량" in x.columns:
        val, m = _interp_flow_fft(x["유량"].astype(float), max_gap_min=360)
        x["유량"] = val
        x["유량_보간"] = m
    return x.reset_index()

# --------------------------- 처리 루틴 ---------------------------

def process_type(data_type: str) -> None:
    if data_type not in INPUT_BASES:
        raise ValueError(f"지원하지 않는 타입: {data_type}")

    base_in = INPUT_BASES[data_type]
    base_out = os.path.join(OUTPUT_BASE, data_type)

    if not os.path.isdir(base_in):
        raise FileNotFoundError(f"입력 루트가 존재하지 않습니다: {base_in}")

    # station = 하위 디렉터리(폴더 이름이 관측소/지점명)
    station_dirs = sorted([d for d in glob.glob(os.path.join(base_in, "*")) if os.path.isdir(d)])
    if not station_dirs:
        print(f"[{data_type}] 하위 station 디렉터리가 없습니다: {base_in}")
        return

    print(f"[{data_type}] {len(station_dirs)}개 station 처리 시작")
    for s_idx, st_dir in enumerate(station_dirs, 1):
        st_name = os.path.basename(st_dir.rstrip(os.sep))
        in_dir = st_dir
        out_dir = os.path.join(base_out, st_name)

        csv_list = sorted(glob.glob(os.path.join(in_dir, "*.csv")))
        if not csv_list:
            print(f"  - [{s_idx}/{len(station_dirs)}] '{st_name}': 처리할 CSV 없음")
            continue

        print(f"  - [{s_idx}/{len(station_dirs)}] '{st_name}': {len(csv_list)}개 파일")
        for i, path in enumerate(csv_list, 1):
            try:
                df = _read_csv_robust(path)
                # *_flag 컬럼 제거(무시 지시사항 반영)
                drop_cols = [c for c in df.columns if c.endswith("_flag")]
                if drop_cols:
                    df = df.drop(columns=drop_cols)

                # 타입별 파이프라인
                if data_type == "조위관측소":
                    out_df = interp_tide(df)
                elif data_type == "ASOS":
                    out_df = interp_asos(df)
                elif data_type == "해양관측부이":
                    out_df = interp_marine_buoy(df)
                elif data_type == "해양기상부이":
                    out_df = interp_ocean_buoy(df)
                elif data_type == "홍수통제소":
                    out_df = interp_water_station(df)
                else:
                    raise ValueError(f"알 수 없는 타입: {data_type}")

                # 저장 전: 수치형 컬럼 소수점 2자리 반올림
                num_cols = out_df.select_dtypes(include=[np.number]).columns
                out_df[num_cols] = out_df[num_cols].round(2)

                # 출력 경로: 동일 파일명
                fname = os.path.basename(path)
                out_path = os.path.join(out_dir, fname)
                _write_csv_robust(out_df, out_path)
                print(f"      ({i}/{len(csv_list)}) 저장 완료: {out_path}")
            except Exception as e:
                print(f"      ({i}/{len(csv_list)}) 오류: {path}")
                print("       ", e)
                traceback.print_exc(limit=1)

    print(f"[{data_type}] 전체 처리 완료. 출력 루트: {base_out}")

# --------------------------- CLI ---------------------------

def main():
    parser = argparse.ArgumentParser(description="총해수위 예측 입력자료 결측 보간 통합 스크립트(안전 보간/클리핑)")
    parser.add_argument("--type", required=True, choices=list(INPUT_BASES.keys()),
                        help="처리할 자료 타입 선택 (ASOS/해양관측부이/해양기상부이/조위관측소/홍수통제소)")
    args = parser.parse_args()
    process_type(args.type)

if __name__ == "__main__":
    main()
