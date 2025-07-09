import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib as mpl
from matplotlib import font_manager, rc
import platform
from datetime import datetime

# -----------------------------------------
# 한글 폰트 설정 (운영체제별)
# -----------------------------------------
if platform.system() == "Windows":
    font_path = "c:/Windows/Fonts/malgun.ttf"
else:
    font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

if os.path.exists(font_path):
    font_name = font_manager.FontProperties(fname=font_path).get_name()
    rc("font", family=font_name)
    mpl.rcParams["axes.unicode_minus"] = False

# -----------------------------------------
# QC 기준 정의
# -----------------------------------------
qc_criteria = {
    "풍속": {"physical_range": (0, 75), "climate_range": (0, 75), "spike_threshold": 20},
    "기압": {"physical_range": (300, 1200), "climate_range": (800, 1120), "spike_threshold": 5},
    "조위": {"physical_range": (), "climate_range": (), "spike_threshold": None},
}

consistence_thresholds = {
    "기압": 0.1,
    "풍속": 0.2,
    "조위": 1,
}

norm_variable_list = ["기압", "조위"]

# -----------------------------------------
# CSV 읽기 (다양한 인코딩 시도)
# -----------------------------------------
def try_read_csv_encodings(file_path, encodings=["cp949", "utf-8", "utf-8-sig"]):
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc, dtype=str, low_memory=False)
        except Exception:
            continue
    raise UnicodeDecodeError("파일 인코딩 오류: cp949, utf-8, utf-8-sig로 열 수 없습니다.")

# -----------------------------------------
# QC 함수 정의
# -----------------------------------------
def add_flag_column(df, exported_col):
    for col in exported_col:
        df[col + "_flag"] = ""
    return df

def physical_range_check(df, exported_col, qc_criteria, t_interval):
    for col in exported_col:
        if col in qc_criteria and qc_criteria[col]["physical_range"]:
            min_val, max_val = qc_criteria[col]["physical_range"]
            df[col + "_flag"] = np.where(
                (df[col] < min_val) | (df[col] > max_val * t_interval),
                df[col + "_flag"].apply(lambda x: x + ",P" if x else "P"),
                df[col + "_flag"],
            )
    return df

def climate_range_check(df, exported_col, qc_criteria, t_interval):
    for col in exported_col:
        if col in qc_criteria and qc_criteria[col]["climate_range"]:
            min_val, max_val = qc_criteria[col]["climate_range"]
            df[col + "_flag"] = np.where(
                (df[col] < min_val) | (df[col] > max_val * t_interval),
                df[col + "_flag"].apply(lambda x: x + ",G" if x else "G"),
                df[col + "_flag"],
            )
    return df

def extreme_outliers_check(df, exported_col, norm_variable_list):
    for col in exported_col:
        if col in norm_variable_list and df[col].notna().sum() > 0:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 3 * IQR
            upper = Q3 + 3 * IQR
            df[col + "_flag"] = np.where(
                (df[col] < lower) | (df[col] > upper),
                df[col + "_flag"].apply(lambda x: x + ",I" if x else "I"),
                df[col + "_flag"],
            )
    return df

def step_check(df, exported_col, t_interval, qc_criteria):
    if t_interval > 30:
        return df
    for col in exported_col:
        if col in qc_criteria and qc_criteria[col]["spike_threshold"] is not None:
            threshold = qc_criteria[col]["spike_threshold"]
            df[col + "_diff"] = df[col].diff().abs()
            df[col + "_flag"] = np.where(
                df[col + "_diff"] > threshold * t_interval,
                df[col + "_flag"].apply(lambda x: x + ",S" if x else "S"),
                df[col + "_flag"],
            )
            df.drop(columns=[col + "_diff"], inplace=True)
    return df

def internal_consistency_check(df, consistence_thresholds, col_time, t_interval, exported_col):
    df[col_time] = pd.to_datetime(df[col_time], errors="coerce")
    df = df[df[col_time].notna()]
    df.set_index(df[col_time], inplace=True)

    if t_interval <= 30:
        for col in exported_col:
            if col in consistence_thresholds:
                threshold = consistence_thresholds[col]
                df[f"{col}_diff"] = df[col].diff().abs()
                df[f"{col}_sum_diff"] = df[f"{col}_diff"].rolling("1h", min_periods=1).sum()
                mask = df[f"{col}_sum_diff"] < threshold
                df.loc[mask, col + "_flag"] = df[col + "_flag"].apply(lambda x: x + ",F" if x else "F")
                df.drop(columns=[f"{col}_diff", f"{col}_sum_diff"], inplace=True)

    df.reset_index(drop=True, inplace=True)
    return df

def comprehensive_qc_process(df_raw, col_time, t_interval, exported_col):
    df = df_raw.copy()
    df[col_time] = pd.to_datetime(df[col_time], errors="coerce")
    df = df[df[col_time].notna()]
    df = df.drop_duplicates(subset=[col_time])
    df = df.sort_values(by=col_time).reset_index(drop=True)

    for col in exported_col:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = add_flag_column(df, exported_col)
    df = physical_range_check(df, exported_col, qc_criteria, t_interval)
    df = climate_range_check(df, exported_col, qc_criteria, t_interval)
    df = step_check(df, exported_col, t_interval, qc_criteria)
    df = internal_consistency_check(df, consistence_thresholds, col_time, t_interval, exported_col)
    df = extreme_outliers_check(df, exported_col, norm_variable_list)

    for col in exported_col:
        flag_col = col + "_flag"
        if flag_col in df.columns:
            df.loc[df[flag_col].str.contains("[A-Z]", na=False), col] = np.nan
            df.drop(columns=[flag_col], inplace=True)

    return df

# -----------------------------------------
# 모든 파일 일괄 QC 처리
# -----------------------------------------
def run_qc_all_files(base_dir, qc_base_dir):
    col_time = "시간"
    exported_col = ["조위", "풍속", "기압"]

    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if not file.lower().endswith(".csv"):
                continue

            input_path = os.path.join(root, file)
            relative_path = os.path.relpath(root, base_dir)
            output_folder = os.path.join(qc_base_dir, relative_path)

            os.makedirs(output_folder, exist_ok=True)
            output_path = os.path.join(output_folder, file)
            log_file = os.path.join(output_folder, f"qc_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

            try:
                df_raw = try_read_csv_encodings(input_path)
                df_raw[col_time] = pd.to_datetime(df_raw[col_time], errors="coerce")
                df_sorted = df_raw.sort_values(by=col_time)
                delta = df_sorted[col_time].diff().median()
                t_interval = int(delta.total_seconds() // 60) if pd.notnull(delta) else 1

                df_qc = comprehensive_qc_process(df_raw, col_time, t_interval, exported_col)
                df_qc.to_csv(output_path, index=False, encoding="cp949")
                print(f"[✔ 저장 완료] {output_path} (행 수: {len(df_qc)})")
            except Exception as e:
                error_msg = f"[⚠ 오류] {input_path} → {repr(e)}"
                print(error_msg)
                with open(log_file, "w", encoding="utf-8") as log:
                    log.write(error_msg + "\n")

# -----------------------------------------
# 실행
# -----------------------------------------
if __name__ == "__main__":
    base_dir = r"Q:\1.사업관리\2025년\07.2025년_KHOA_해양예측정보 종합분석 및 특화 해양예보\05.납품자료\총해수위예측\01.원시자료\조사원\조위관측소"
    qc_base_dir = r"Q:\1.사업관리\2025년\07.2025년_KHOA_해양예측정보 종합분석 및 특화 해양예보\05.납품자료\총해수위예측\02.가공자료\QC수행\조위관측소"
    run_qc_all_files(base_dir, qc_base_dir)
