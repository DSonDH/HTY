# %% 임포트


# 데이터 처리 및 분석
import numpy as np
import pandas as pd

# 시각화
import matplotlib.pyplot as plt

# 그래프 한글화 처리
import matplotlib as mpl
from matplotlib import font_manager, rc

font_name = font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name()
rc("font", family=font_name)  # plot내 한글 깨지는 문제 해결
mpl.rcParams["axes.unicode_minus"] = False  # 마이너스 부호 깨지는 문제 해결


# QC 기준 정의
"""
* 1분 자료 기준임

* reference

1. 오구필 외, 2015, 기상청 수원기상대 농업기상 관측요소의 품질관리
https://koreascience.kr/article/JAKO201510763641481.pdf
    - 물리적 범위

2. 채정훈 외, 2014, WISE 복합기상센서 관측 자료 품질관리시스템
https://j-komes.or.kr/xml/02638/02638.pdf
    - 물리적 범위
    - 단계 검사(spike)
    - 기후 범위
    
3. 민용침 외, 2020, 해양과학기지 시계열 관측 자료 품질관리 시스템 구축: 국제 관측자료 품질관리 방안 수온 관측 자료 시범적용과 문제점
https://e-opr.org/articles/xml/rQWX/#idm527204488x
    - 기후 범위

4. NDBC, 2009, Handbook of Automated Data Quality Control Checks and Procedures 
https://www.ndbc.noaa.gov/publications/NDBCHandbookofAutomatedDataQualityControl2009.pdf
    - 기후 범위
    - 시간 지속성 검사
    
5. 기상청, 2018, 기상청관측자료 품질관리기술연구 최종보고서
https://scienceon.kisti.re.kr/commons/util/originalView.do?cn=TRKO202200010141&dbt=TRKO&rn=
    - 물리적 범위
    - 기후 범위

5. IOOS, Recommendations for in-situ data Real Time Quality Control
https://cdn.ioos.noaa.gov/media/2017/12/recommendations_in_situ_data_real_time_qc.pdf
     - 물리적 및 기후 범위
     
6. 기상청, 2022, 기상관측자료의 품질등급 기준 및 절차
https://law.go.kr/LSW/admRulLsInfoP.do?admRulId=2075325&efYd=0#AJAX
    - 단계 검사
    
"""

# %% qc 기준값 정의

# =============================================================================
# qc 기준값 정의
# =============================================================================

# QC 기준값 정의
qc_criteria = {
    "풍속": {  # m/s
        "physical_range": (0, 75),
        "climate_range": (0, 75),
        "spike_threshold": 20,
    },
    "풍향": {  # °
        "physical_range": (0, 360),
        "climate_range": (0, 360),
        "spike_threshold": None,
    },
    "기압": {  # hPa
        "physical_range": (300, 1200),
        "climate_range": (800, 1120),
        "spike_threshold": 5,
    },
    "유의파고": {  # Significant Wave Height
        "physical_range": (),
        "climate_range": (),
        "spike_threshold": None,
    },
    "조위": {  # Tidal Level cm
        "physical_range": (),
        "climate_range": (),
        "spike_threshold": None,
    },
    "강수량": {  # Rainfall mm
        "physical_range": (0, 50),
        "climate_range": (0, 40),
        "spike_threshold": None,
    },
    "강수위": {"physical_range": (), "climate_range": (), "spike_threshold": None},
}

# =============================================================================
# # 지속성 QC 문턱값 기준 설정 (WMO 2004 기준 사용)
# =============================================================================
consistence_thresholds = {
    "기압": 0.1,
    "풍속": 0.2,
    "풍향": 0.1,
    "조위": 1,
}

# 정규분포 변수 리스트
norm_variable_list = ["기온", "수온", "기압", "수위", "습도", "조위", "염분"]

# %% qc 함수 정의
import numpy as np
import pandas as pd


# 0. flag 열 추가
def add_flag_column(df, exported_col):
    """
    이 함수는 exported_col에 있는 각 열에 대해 '_flag' 빈 열을 추가합니다.

    매개변수:
    df (pandas.DataFrame): 플래그 열이 추가될 데이터프레임.
    exported_col (list): '_flag' 열이 추가될 열 이름의 리스트.

    반환값:
    pandas.DataFrame: '_flag' 열이 추가된 업데이트된 데이터프레임.
    """
    for col in exported_col:
        df[col + "_flag"] = ""  # 빈 플래그 열 생성
    return df


# 1. 물리적 범위 검사
def physical_range_check(df, exported_col, qc_criteria, t_interval):
    for col in exported_col:
        if col == "강수량":
            weight = t_interval
        else:
            weight = 1
        if col in qc_criteria:
            criteria = qc_criteria[col]
            if "physical_range" in criteria and criteria["physical_range"]:
                df[col + "_flag"] = np.where(
                    (df[col] < criteria["physical_range"][0])
                    | (df[col] > criteria["physical_range"][1] * weight),
                    df[col + "_flag"].apply(lambda x: x + ",P" if x else "P"),
                    df[col + "_flag"],
                )
    return df


# 2. 기후 범위 검사 - G Flag
def climate_range_check(df, exported_col, qc_criteria, t_interval):
    for col in exported_col:
        if col == "강수량":
            weight = t_interval
        else:
            weight = 1
        if col in qc_criteria:
            criteria = qc_criteria[col]
            if "climate_range" in criteria and criteria["climate_range"]:
                df[col + "_flag"] = np.where(
                    (df[col] < criteria["climate_range"][0])
                    | (df[col] > criteria["climate_range"][1] * weight),
                    df[col + "_flag"].apply(lambda x: x + ",G" if x else "G"),
                    df[col + "_flag"],
                )
    return df


# 3-1. 분포 검사 - IQR 3배수를 이용한 전 범위 검사 - I Flag
def extreme_outliers_check(df, exported_col, norm_variable_list):
    for col in exported_col:
        if col in norm_variable_list:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR

            df[col + "_flag"] = np.where(
                (df[col] < lower_bound) | (df[col] > upper_bound),
                df[col + "_flag"].apply(lambda x: x + ",I" if x else "I"),
                df[col + "_flag"],
            )
    return df


# 4. 단계 검사 (스파이크 테스트) - S Flag
def step_check(df, exported_col, t_interval, qc_criteria):
    if t_interval > 30:
        return df
    else:
        for col in exported_col:
            if col in qc_criteria:
                criteria = qc_criteria[col]
                if (
                    "spike_threshold" in criteria
                    and criteria["spike_threshold"] is not None
                ):
                    if col not in df.columns:
                        continue

                    if col + "_flag" not in df.columns:
                        df[col + "_flag"] = ""  # 플래그 열 초기화

                    spike_threshold = criteria["spike_threshold"]
                    df[col + "_diff"] = df[col].diff().abs()

                    df[col + "_flag"] = np.where(
                        df[col + "_diff"] > spike_threshold * t_interval,
                        df[col + "_flag"].apply(lambda x: x + ",S" if x else "S"),
                        df[col + "_flag"],
                    )
                    df.drop(columns=[col + "_diff"], inplace=True)
    return df


# 5. 내적 일치성 검사 - F Flag
def internal_consistency_check(
    df, consistence_thresholds, col_time, t_interval, exported_col
):
    df[col_time] = pd.to_datetime(df[col_time])
    df.set_index(df[col_time], inplace=True)

    if not t_interval > 30:
        for column in exported_col:
            if column in consistence_thresholds:
                threshold = consistence_thresholds[column]
                diff_col = f"{column}_diff"
                df[diff_col] = df[column].diff().abs()
                df[f"{column}_sum_diff"] = (
                    df[diff_col].rolling(window="1h", min_periods=1).sum()
                )

                if column == "습도":
                    df.loc[
                        (df["습도"] <= 95) & (df[f"{column}_sum_diff"] < threshold),
                        column + "_flag",
                    ] = df[column + "_flag"].apply(lambda x: x + ",F" if x else "F")
                elif column in ["풍속", "풍향"]:
                    df.loc[
                        (df["풍속"].rolling(window="1h", min_periods=1).mean() >= 0.1)
                        & (df[f"{column}_sum_diff"] < threshold),
                        column + "_flag",
                    ] = df[column + "_flag"].apply(lambda x: x + ",F" if x else "F")
                else:
                    df.loc[df[f"{column}_sum_diff"] < threshold, column + "_flag"] = df[
                        column + "_flag"
                    ].apply(lambda x: x + ",F" if x else "F")

                df.drop(columns=[diff_col, f"{column}_sum_diff"], inplace=True)

        df.reset_index(drop=True, inplace=True)

    return df


# 종합 QC 프로세스 함수
def comprehensive_qc_process(
    df_raw,
    col_time,
    t_interval,
    exported_col,
    norm_variable_list=norm_variable_list,
    qc_criteria=qc_criteria,
    consistence_thresholds=consistence_thresholds,
):
    df = df_raw.copy()
    df = add_flag_column(df, exported_col)  # 플래그 열 생성
    df = physical_range_check(
        df, exported_col, qc_criteria, t_interval
    )  # 물리한계 검사
    df = climate_range_check(df, exported_col, qc_criteria, t_interval)  # 기후범위 검사
    df = step_check(df, exported_col, t_interval, qc_criteria)  # 스파이크 검사
    df = internal_consistency_check(
        df, consistence_thresholds, col_time, t_interval, exported_col
    )  # 플랫 검사
    df = extreme_outliers_check(df, exported_col, norm_variable_list)  # IQR 검사

    # 시간열과 export_col 및 그에 대한 flag 열만 남기기
    flag_cols = [col + "_flag" for col in exported_col]
    df = df[[col_time] + exported_col + flag_cols]

    return df


# %% qc 프로세스 예시

import pandas as pd
import numpy as np

# =============================================================================
# 예시데이터 생성
# =============================================================================
# df_raw = pd.read_csv(r"./예시데이터.csv", encoding='cp949')
df_raw = pd.read_csv(
    r"D:\업무정리\인수인계\2024특화해양\코드\QC\예시데이터.csv", encoding="cp949"
)

df_raw["시간"] = pd.to_datetime(df_raw["시간"])

# 2024년 1월 13일 14시 00분의 '조위' 값을 구하기
target_time = pd.Timestamp("2013-01-13 14:00")
target_value = df_raw.loc[df_raw["시간"] == target_time, "조위"].values[0]

# 14시부터 17시까지 해당 값을 동일하게 채우기
start_time = pd.Timestamp("2013-01-13 14:00")
end_time = pd.Timestamp("2013-01-13 17:00")

df_raw.loc[(df_raw["시간"] >= start_time) & (df_raw["시간"] <= end_time), "조위"] = (
    target_value
)


# 14시부터 17시까지 해당 값을 동일하게 채우기
start_time = pd.Timestamp("2013-01-03 15:00")
end_time = pd.Timestamp("2013-01-03 15:02")

df_raw.loc[(df_raw["시간"] >= start_time) & (df_raw["시간"] <= end_time), "풍속"] = 90


# 14시부터 17시까지 해당 값을 동일하게 채우기
start_time = pd.Timestamp("2013-01-22 22:00")
end_time = pd.Timestamp("2013-01-22 22:03")

df_raw.loc[(df_raw["시간"] >= start_time) & (df_raw["시간"] <= end_time), "기압"] = 20


# =============================================================================
# 종합 QC 적용
# =============================================================================
t_interval = 1  # 1분 간격
exported_col = ["조위", "풍속", "기압", "유의파고", "강수량", "강수위"]
col_time = "시간"

df_qc = comprehensive_qc_process(df_raw, col_time, t_interval, exported_col)


# =============================================================================
# # 변수별로 QC 플래그가 있으면 삭제
# =============================================================================
for col in exported_col:
    flag_col = col + "_flag"
    if flag_col in df_qc.columns:
        df_qc.loc[df_qc[flag_col].str.contains("[A-Z]", na=False), col] = (
            np.nan
        )  # QC 플래그가 있는 값만 NaN 처리

# 삭제된 플래그 기반 데이터 확인
df_cleaned = df_qc.copy()  # 모든 데이터 유지, 단 플래그된 값은 NaN 처리


# %% QC 현황 시계열 가시화

# 그래프 한글화 처리
import matplotlib as mpl
from matplotlib import font_manager, rc

font_name = font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name()
rc("font", family=font_name)  # plot내 한글 깨지는 문제 해결
mpl.rcParams["axes.unicode_minus"] = False  # 마이너스 부호 깨지는 문제 해결


import matplotlib.pyplot as plt


# 시계열 비교를 위한 함수
def plot_comparison(df_raw, df_cleaned, exported_col, time_col="시간"):
    for col in exported_col:
        plt.figure(figsize=(12, 6))

        # 원본 데이터 플롯
        plt.plot(
            df_raw[time_col], df_raw[col], label=f"Raw {col}", alpha=0.7, color="blue"
        )

        # QC로 삭제된 데이터만 선택 (NaN 처리된 데이터)
        deleted_data = df_cleaned[df_cleaned[col].isna()]
        plt.scatter(
            deleted_data[time_col],
            df_raw.loc[deleted_data.index, col],
            color="red",
            label="QC Deleted",
            marker="x",
            zorder=5,
        )

        # 플롯 설정
        plt.title(f"Comparison of Raw and QC Deleted Data: {col}", fontsize=16)
        plt.xlabel("Time", fontsize=14)
        plt.ylabel(col, fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(alpha=0.5)
        plt.show()


# Call the function to plot
plot_comparison(df_raw, df_cleaned, exported_col)
