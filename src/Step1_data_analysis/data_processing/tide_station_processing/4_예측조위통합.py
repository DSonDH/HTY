# -*- coding: utf-8 -*-
"""
예측조위(cm) -> 예측조위< 덮어쓰기 (시간 매칭)
- 소스: Q:\...\영어변경\<station>\*.csv   (열: 시간, 실측조위(cm), 예측조위(cm))
- 기준: X:\time_QC\tidestation\<station>\*.csv (열: 시간, ..., 예측조위<)
- 출력: X:\time_QC\interpolation\조위관측소\<station>\*.csv
  ※ 현재는 DRY_RUN=True 이므로 실제 저장하지 않고 시뮬레이션만 수행합니다.
"""
from pathlib import Path
from typing import Tuple
import pandas as pd
#포항은 자료가 많이 없음.
# ===================== 설정 =====================
# 소스/기준/출력 루트
SRC_ROOT = Path(r"Q:\1.사업관리\2025년\07.2025년_KHOA_해양예측정보 종합분석 및 특화 해양예보\05.납품자료\총해수위예측\01.원시자료\조사원\예측조위\영어변경")
BASE_ROOT = Path(r"X:\time_QC\tidestation")
OUT_ROOT  = Path(r"X:\time_QC\조위관측소_예측조위추가")

# 드라이런: True면 저장하지 않고 콘솔에 결과만 출력
DRY_RUN = False

# 인코딩 우선순위
PREFERRED_ENCODINGS = ["utf-8-sig", "cp949", "euc-kr"]

# 열 이름 정의(고정)
COL_TIME = "시간"
SRC_PRED_COL_CANON = "예측조위"          # 소스에서 내부 표준명
SRC_PRED_COL_RAW   = "예측조위(cm)"      # 소스 실제 명칭(요구사항)
BASE_PRED_COL      = "예측조위"         # 타깃에서 덮어쓸 정확한 열명(요구사항)
# ==============================================


def read_csv_with_enc(path: Path) -> Tuple[pd.DataFrame, str]:
    """
    여러 인코딩을 시도하여 CSV를 읽고, 사용한 인코딩을 반환.
    dtype=str, low_memory=False 로 혼합 타입 경고 방지. (필요 열만 나중에 가공)
    """
    last_err = None
    for enc in PREFERRED_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str, low_memory=False)
            return df, enc
        except Exception as e:
            last_err = e
    raise RuntimeError(f"파일 읽기 실패: {path} (마지막 오류: {last_err})")


def write_csv_with_enc(df: pd.DataFrame, path: Path, enc: str):
    """DRY_RUN에 따라 저장하거나, 저장 시뮬레이션 메시지 출력"""
    if DRY_RUN:
        print(f"[DRY-RUN] 저장 시뮬레이션: {path} (행 수: {len(df)})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    out_enc = enc if enc in PREFERRED_ENCODINGS else "utf-8-sig"
    df.to_csv(path, index=False, encoding=out_enc)


def normalize_headers_source(df: pd.DataFrame) -> pd.DataFrame:
    """
    소스 CSV 헤더 정규화
    - '시간'은 그대로 유지
    - '예측조위(cm)' -> '예측조위' 로만 통일(내부 처리 편의)
    """
    mapping = {}
    for c in df.columns:
        name = str(c).strip()
        if name.replace(" ", "") == COL_TIME:
            mapping[c] = COL_TIME
        elif name == SRC_PRED_COL_RAW:
            mapping[c] = SRC_PRED_COL_CANON
    if mapping:
        df = df.rename(columns=mapping)
    return df


def normalize_headers_base(df: pd.DataFrame) -> pd.DataFrame:
    """
    기준(타깃) CSV 헤더 정규화
    - '시간'은 그대로 유지
    - 덮어쓸 열은 정확히 '예측조위<' 이어야 함. 없으면 새로 생성함(모두 NA).
    (다른 열명은 건드리지 않음)
    """
    # 시간 컬럼 표준화(공백만 제거; 이름은 '시간'으로 가정)
    if COL_TIME not in df.columns:
        # ' 시간 ' 같은 변형이 있을 수 있으므로 완전 일치가 아니면 못 찾음
        # 필요시 여기에 추가 규칙을 넣을 수 있음.
        pass

    if BASE_PRED_COL not in df.columns:
        df[BASE_PRED_COL] = pd.NA
    return df


def tidy_time_as_str(df: pd.DataFrame):
    """시간 열 공백 제거 (문자열 매칭)"""
    if COL_TIME in df.columns:
        df[COL_TIME] = df[COL_TIME].astype(str).str.strip()


def overwrite_pred_for_one(src_csv: Path, base_csv: Path, out_csv: Path) -> str:
    """
    src_csv(소스)의 '예측조위(cm)' 값을 base_csv(기준)의 '예측조위<' 에,
    '시간'이 동일한 행에 한해서만 덮어씌움. 결과는 out_csv로 저장/시뮬.
    """
    src_df, src_enc = read_csv_with_enc(src_csv)
    base_df, base_enc = read_csv_with_enc(base_csv)

    # 헤더 정규화
    src_df = normalize_headers_source(src_df)
    base_df = normalize_headers_base(base_df)

    # 필수 열 검사
    if COL_TIME not in src_df.columns or COL_TIME not in base_df.columns:
        return f"건너뜀(시간 열 없음): src={src_csv.name}, base={base_csv.name}"
    if SRC_PRED_COL_CANON not in src_df.columns:
        return f"건너뜀(소스에 '{SRC_PRED_COL_RAW}' 없음): {src_csv.name}"

    # 공백 정리
    tidy_time_as_str(src_df)
    tidy_time_as_str(base_df)

    # 소스: 시간-예측 값 테이블
    src_small = (
        src_df[[COL_TIME, SRC_PRED_COL_CANON]]
        .dropna(subset=[COL_TIME])
        .copy()
    )
    src_small[COL_TIME] = src_small[COL_TIME].astype(str).str.strip()
    src_small[SRC_PRED_COL_CANON] = src_small[SRC_PRED_COL_CANON].astype(str)

    # 중복 시간은 마지막 값 사용
    src_small = src_small.drop_duplicates(subset=[COL_TIME], keep="last")

    # 매핑(dict) 생성
    time_to_pred = dict(zip(src_small[COL_TIME], src_small[SRC_PRED_COL_CANON]))

    # 기준의 시간에 매핑 적용
    new_vals = base_df[COL_TIME].astype(str).str.strip().map(time_to_pred)

    # 실제로 덮어쓸 행: 매칭되어 값이 존재하고(비어있지 않고) 문자열이 공백이 아님
    mask = new_vals.notna() & (new_vals.astype(str).str.strip() != "")
    overwrite_count = int(mask.sum())

    # 덮어쓰기 전/후 채워진 개수(정보용)
    before_nonnull = base_df[BASE_PRED_COL].notna().sum()
    base_df.loc[mask, BASE_PRED_COL] = new_vals[mask]
    after_nonnull = base_df[BASE_PRED_COL].notna().sum()
    increased = int(max(after_nonnull - before_nonnull, 0))

    # 저장(또는 드라이런 출력)
    write_csv_with_enc(base_df, out_csv, base_enc)

    if DRY_RUN:
        return f"OK | 덮어쓸 행 수: {overwrite_count}, 채워진 값 증가(시뮬): {increased}"
    else:
        return f"OK | 덮어쓴 행 수: {overwrite_count}, 채워진 값 증가: {increased}, 저장: {out_csv}"


def main():
    stations = [p for p in SRC_ROOT.iterdir() if p.is_dir()]
    if not stations:
        print(f"[알림] 소스 station 폴더 미발견: {SRC_ROOT}")
        return

    total_ok = 0
    total_skip = 0

    for sdir in sorted(stations):
        station = sdir.name
        base_sdir = BASE_ROOT / station
        out_sdir  = OUT_ROOT / station

        if not base_sdir.exists():
            print(f"[건너뜀] 기준 경로에 동일 station 없음: {station}")
            total_skip += 1
            continue

        for src_csv in sorted(sdir.glob("*.csv")):
            base_csv = base_sdir / src_csv.name
            if not base_csv.exists():
                print(f"[건너뜀] 기준 파일 없음: {station}/{src_csv.name}")
                total_skip += 1
                continue

            out_csv = out_sdir / src_csv.name
            msg = overwrite_pred_for_one(src_csv, base_csv, out_csv)
            if msg.startswith("OK"):
                total_ok += 1
            else:
                total_skip += 1
            print(f"[{station}] {src_csv.name} -> {msg}")

    print(f"\n=== 완료(드라이런={DRY_RUN}) ===\n성공: {total_ok} / 실패·건너뜀: {total_skip}\n출력 경로(실제 저장은 안 함): {OUT_ROOT}")


if __name__ == "__main__":
    main()
