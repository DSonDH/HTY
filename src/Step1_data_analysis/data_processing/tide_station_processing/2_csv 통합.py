import os
import csv
import re
from collections import defaultdict

# 기준 열 정의
TARGET_COLUMNS = [
    "관측시간", "조위(cm)", "수온(℃)", "염분(PSU)",
    "유의파고(m)", "유의파주기(sec)", "최대파고(m)", "최대파주기(sec)",
    "풍속(m/s)", "풍향(16points)", "풍향(deg)", "기온(℃)", "기압(hPa)", "시정(m)"
]
NUM_COLUMNS = len(TARGET_COLUMNS)

# 경로 설정
input_base = r"C:\Users\ust21\Downloads\조위2\조위관측_csv"
output_base = r"C:\Users\ust21\Downloads\조위2\조위관측_csv_전처리완료"
os.makedirs(output_base, exist_ok=True)

# 관측소별 디렉터리 순회
for station_name in os.listdir(input_base):
    station_path = os.path.join(input_base, station_name)
    if not os.path.isdir(station_path):
        continue

    year_rows = defaultdict(list)

    for file_name in sorted(os.listdir(station_path)):
        if not file_name.endswith(".csv"):
            continue

        file_path = os.path.join(station_path, file_name)

        # 연도 추출 (e.g. "2014년 08월 위도 조위관측소.csv")
        match = re.search(r'(\d{4})년', file_name)
        if not match:
            print(f"⚠️ 연도 추출 실패: {file_name}")
            continue

        year = match.group(1)

        with open(file_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            try:
                next(reader)  # 헤더 건너뛰기
            except StopIteration:
                continue

            for row in reader:
                if not row:
                    continue
                if len(row) < NUM_COLUMNS:
                    row += [''] * (NUM_COLUMNS - len(row))
                year_rows[year].append(row)

    # 연도별 저장
    for year, rows in year_rows.items():
        output_file = os.path.join(output_base, f"{station_name}_조위관측소_통합_{year}.csv")
        with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(TARGET_COLUMNS)
            writer.writerows(rows)
        print(f"✅ 저장 완료: {output_file}")

print("🎉 연도별 통합 CSV 저장 완료")
