import requests
import pandas as pd
import time
from datetime import datetime, timedelta

# API 공통 설정
SERVICE_KEY = "xNAVVwgQvVuKaZv/VRqZOA=="
START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2025, 6, 30)
RESULT_TYPE = "json"

# API 엔드포인트
URL_REAL = "https://www.khoa.go.kr/api/oceangrid/tideObs/search.do"
URL_PRE = "https://www.khoa.go.kr/api/oceangrid/tideObsPre/search.do"

# 관측소 목록
station_info = {
    "DT_0001": "인천",
    "DT_0016": "여수",
    # "DT_0010": "서귀포",
    # "DT_0012": "속초"
}


def fetch_khoa_data(api_url, station_id, date_str):
    params = {
        "ServiceKey": SERVICE_KEY,
        "ObsCode": station_id,
        "Date": date_str,
        "ResultType": RESULT_TYPE,
    }

    try:
        response = requests.get(api_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        records = data.get("result", {}).get("data", [])
        return pd.DataFrame(records)
    except Exception as e:
        print(f"❌ API 호출 오류 ({api_url.split('/')[-2]}): {date_str} → {e}")
        return pd.DataFrame()


# 📦 각 관측소 반복
for station_id, station_name in station_info.items():
    print(f"\n📡 [{station_name}] 실측+예측 조위 데이터 수집 시작")

    combined_data = []
    current_date = START_DATE

    while current_date <= END_DATE:
        date_str = current_date.strftime("%Y%m%d")

        df_real = fetch_khoa_data(URL_REAL, station_id, date_str)
        df_pre = fetch_khoa_data(URL_PRE, station_id, date_str)

        if not df_real.empty:
            df_real = df_real[["record_time", "tide_level"]]
            df_real = df_real.rename(columns={"tide_level": "실측조위(cm)"})
        if not df_pre.empty:
            df_pre = df_pre[["record_time", "tide_level"]]
            df_pre = df_pre.rename(columns={"tide_level": "예측조위(cm)"})

        # 시간 기준 병합
        df_merged = pd.merge(
            df_real, df_pre, on="record_time", how="outer"
        ).sort_values("record_time")
        combined_data.append(df_merged)

        print(f"✅ [{station_name}] 수집 완료: {date_str}")
        time.sleep(0.3)
        current_date += timedelta(days=1)

    # 날짜별 DataFrame 합치기
    df_all = pd.concat(combined_data, ignore_index=True)
    df_all = df_all.rename(columns={"record_time": "시간"})
    df_all = df_all.sort_values("시간")

    # CSV 저장
    filename = f"{station_name}_실측_예측조위_20250101_20250630.csv"
    df_all.to_csv(filename, index=False, encoding="cp949")
    print(f"💾 [{station_name}] CSV 저장 완료: {filename}")
