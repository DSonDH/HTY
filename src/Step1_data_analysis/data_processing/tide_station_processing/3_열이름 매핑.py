import os
import csv

# 열 이름 매핑 정의 (원본 → 새 이름)
column_rename_map = {
    "관측시간": "시간",
    "조위(cm)": "조위",
    "유의파고(m)": "유의파고",
    "풍속(m/s)": "풍속",
    "기압(hPa)": "기압"
}

# 원본 및 최종 저장 경로
# 원본 및 최종 저장 경로
input_dir = r"C:\Users\ust21\Downloads\조위2\조위관측_csv_전처리완료"
output_dir = r"C:\Users\ust21\Downloads\조위2\조위관측_csv_전처리완료\최종"
os.makedirs(output_dir, exist_ok=True)
# 모든 파일 순회
for file_name in os.listdir(input_dir):
    if file_name.endswith(".csv"):
        input_path = os.path.join(input_dir, file_name)
        output_path = os.path.join(output_dir, file_name)

        with open(input_path, 'r', encoding='utf-8-sig') as f_in:
            reader = csv.reader(f_in)
            headers = next(reader)

            # 선택한 열의 인덱스 및 새 이름 구하기
            selected_indices = []
            new_headers = []
            for i, col in enumerate(headers):
                if col in column_rename_map:
                    selected_indices.append(i)
                    new_headers.append(column_rename_map[col])

            filtered_rows = []
            for row in reader:
                if not row:
                    continue
                filtered_rows.append([row[i] if i < len(row) else '' for i in selected_indices])

        with open(output_path, 'w', newline='', encoding='utf-8-sig') as f_out:
            writer = csv.writer(f_out)
            writer.writerow(new_headers)
            writer.writerows(filtered_rows)

        print(f"✅ 최종 저장 완료: {output_path}")

print("🎉 최종 열 추출 및 저장 완료 (최종 디렉터리)")
