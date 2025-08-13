# Code execution environment has been reset. Re-importing packages and rerunning the air pressure data extraction and visualization process
# 특정 날짜에 대한 KHOA 기압 데이터를 다운로드하고 시각화하는 코드입니다.
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
from datetime import datetime, timedelta

# 한글 폰트 설정
plt.rcParams["font.family"] = "NanumGothic"

# 공유 디렉토리 경로
output_base = "/home/kjh/share/HTY/outputs/2025_airpressure_vis"
os.makedirs(output_base, exist_ok=True)

# KHOA 기압 API 기본 설정
base_url = "http://www.khoa.go.kr/api/oceangrid/tideObsAirPres/search.do"
api_key = "xNAVVwgQvVuKaZv/VRqZOA=="
station_codes = {
    "인천": "DT_0001",
    "여수": "DT_0016",
    "서귀포": "DT_0010",
    "속초": "DT_0012",
}
date_mapping = {
    "인천": ["2025-03-25", "2025-06-20"],
    "여수": ["2025-03-03", "2025-03-28", "2025-04-14", "2025-06-16"],
    "속초": ["2025-03-25", "2025-06-16"],
    "서귀포": ["2025-03-27", "2025-04-12", "2025-04-22"],
}

# 각 지역 및 날짜별 API 호출 및 시각화
for region, dates in date_mapping.items():
    for date_str in dates:
        params = {
            "ServiceKey": api_key,
            "ObsCode": station_codes[region],
            "Date": date_str.replace("-", ""),  # YYYYMMDD
            "ResultType": "json",
        }

        response = requests.get(base_url, params=params)
        if response.status_code != 200:
            print(f"❌ {region} {date_str} 응답 실패")
            continue

        try:
            items = response.json()["result"]["data"]
        except Exception as e:
            print(f"❌ JSON 파싱 오류: {region} {date_str} - {e}")
            continue

        # 데이터프레임으로 변환
        df = pd.DataFrame(items)
        df["record_time"] = pd.to_datetime(df["record_time"])
        df["airpres"] = pd.to_numeric(df["air_pres"], errors="coerce")
        df.dropna(subset=["airpres"], inplace=True)
        df.set_index("record_time", inplace=True)

        # 시각화
        plt.figure(figsize=(15, 4))
        plt.plot(df.index, df["airpres"], label="기압(hPa)", color="tab:green")
        plt.title(f"{region} - {date_str} 기압 변화 (1분 간격)", fontsize=13)
        plt.xlabel("시간")
        plt.ylabel("기압 (hPa)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(mdates.HourLocator(interval=1))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # 저장
        save_dir = os.path.join(output_base, region)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{region}_{date_str}_airpres_raw.png")
        plt.savefig(save_path, dpi=300)
        plt.close()

        print(f"✅ 저장 완료: {save_path}")
