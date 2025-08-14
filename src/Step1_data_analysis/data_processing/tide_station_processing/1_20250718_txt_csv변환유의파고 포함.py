import os
import csv

# 열 이름 정의
column_names = [
    "관측시간", "조위(cm)", "수온(℃)", "염분(PSU)",
    "유의파고(m)", "유의파주기(sec)", "최대파고(m)", "최대파주기(sec)",
    "풍속(m/s)", "풍향(16points)", "풍향(deg)", "기온(℃)", "기압(hPa)", "시정(m)"
]

# TXT → CSV 변환 함수
def convert_txt_to_csv(txt_path, csv_path):
    with open(txt_path, 'r', encoding='utf-8') as txt_file:
        lines = txt_file.readlines()

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(column_names)
        for line in lines:
            line = line.strip()
            if line and not line.startswith("관측시간"):
                writer.writerow(line.split('\t'))

# 기본 경로 설정
base_dir = r"C:\Users\ust21\Downloads\조위2"
output_base = os.path.join(base_dir, "조위관측_csv")
os.makedirs(output_base, exist_ok=True)

# 모든 하위 디렉터리 순회
for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.endswith(".txt"):
            txt_path = os.path.join(root, file)

            # 상대 경로 유지한 출력 폴더 만들기
            relative_path = os.path.relpath(root, base_dir)
            output_dir = os.path.join(output_base, relative_path)
            os.makedirs(output_dir, exist_ok=True)

            # csv 경로 설정
            csv_name = file.replace(".txt", ".csv")
            csv_path = os.path.join(output_dir, csv_name)

            convert_txt_to_csv(txt_path, csv_path)
            print(f"✅ 변환 완료: {csv_path}")

print("🎉 모든 파일 변환 완료 (조위관측_csv 폴더에 저장됨)")
