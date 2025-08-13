# -*- coding: utf-8 -*-
import pandas as pd
import getKhoa
import time
from requests.exceptions import ReadTimeout

# 인증키 및 설정
# basic_key = 'key'
basic_key = "xNAVVwgQvVuKaZv/VRqZOA=="
start_date = "20250101"
end_date = "20250630"
time_type = "H"  # 시간 간격: 1시간

# 조위관측소 목록 (우선순위 포함-> 지금은 인천, 장항, 통영 먼저 뽑기)로.

station_info = {
    "DT_0001": "인천",
    "DT_0016": "여수",
    "DT_0010": "서귀포",
    "DT_0012": "속초",
    # "DT_0024": "장항",
    # "DT_0014": "통영",
    # "DT_0007": "목포",
    # "DT_0025": "보령",
    # "DT_0005": "부산",
    # "DT_0022": "성산포",
    # "DT_0003": "영광",
    # "DT_0027": "완도",
    # "DT_0004": "제주",
    # "DT_0028": "진도",
    # "DT_0035": "흑산도",
    # "DT_0031": "거문도",
    # "DT_0029": "거제도",
    # "DT_0026": "고흥발포",
    # "DT_0018": "군산",
    # "DT_0017": "대산",
    # "DT_0062": "마산",
    # "DT_0023": "모슬포",
    # "DT_0006": "묵호",
    # "DT_0008": "안산",
    # "DT_0067": "안흥",
    # "DT_0037": "어청도",
    # "DT_0013": "울릉도",
    # "DT_0020": "울산",
    # "DT_0068": "위도",
    # "DT_0021": "추자도",
    # "DT_0002": "평택",
    # "DT_0091": "포항",
    # "DT_0011": "후포",
}


# 수집 조위관측소로 type만 바꾸면 다른 데이터도 다운이 가능함. 부이는 아마 조위관측소 list를 변경해줘야함. ['해양관측부이'] 이렇게
def fetch_tide_data(station_id, station_name, max_retries=3, wait_seconds=5):
    gk = getKhoa.GetData(key=basic_key, station_type_list=["조위관측소"])

    for attempt in range(max_retries):
        try:
            df, err = gk.downloadApi(
                start_date=start_date,
                end_date=end_date,
                station_list=[station_id],
                data_type_list=["tideCurPre"],
                time_type=time_type,
            )
            if not isinstance(df, pd.DataFrame):
                print(f"[{station_name}] 반환 타입 오류 ->>>빈 DataFrame 처리")
                return pd.DataFrame()

            if not df.empty and "record_time" in df.columns:
                df = df[["record_time", "real_value", "pre_value"]]
                return df
            else:
                print(f"[{station_name}] 데이터 없음 또는 'record_time' 없음.")
                return pd.DataFrame()
        except ReadTimeout:
            print(
                f"[{station_name}] ReadTimeout 발생, 재시도 {attempt + 1}/{max_retries}..."
            )
            time.sleep(wait_seconds)
        except Exception as e:
            print(f"[{station_name}] 예외 발생: {e}")
            return pd.DataFrame()

    print(f"[{station_name}] 최대 재시도 초과. 수집 실패.")
    return pd.DataFrame()


# 기준 시간대 생성 (1시간 데이터이므로 'H' 기준)
start_dt = pd.to_datetime(start_date, format="%Y%m%d")
end_dt = pd.to_datetime(end_date, format="%Y%m%d") + pd.Timedelta(days=1)

base_time_index = pd.date_range(
    start=start_dt, end=end_dt - pd.Timedelta(hours=1), freq="H"
)
base_df = pd.DataFrame({"record_time": base_time_index})

# 각 관측소별로 수집 및 저장
for station_id, station_name in station_info.items():
    print(f"📡 [{station_name}] 데이터 수집 중")

    df_tide = fetch_tide_data(station_id, station_name)

    if df_tide.empty:
        print(f" [{station_name}] 데이터 수집 실패 또는 없음.\n")
        continue

    df_merged = pd.merge(base_df, df_tide, on="record_time", how="left")
    df_merged = df_merged.rename(
        columns={"record_time": "시간", "real_value": "조위", "pre_value": "예측조위"}
    ).sort_values("시간")

    output_filename = f"{station_name}_조위관측_{start_date}_{end_date}.csv"
    df_merged.to_csv(output_filename, index=False, encoding="cp949")
    print(f"[{station_name}] CSV 저장 완료: {output_filename}\n")

print(" 전체 관측소 데이터 수집 및 저장 완료")
