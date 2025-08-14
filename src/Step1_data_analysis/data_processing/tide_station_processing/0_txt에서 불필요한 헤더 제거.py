import os

# 경로 설정
base_dir = r"Q:\1.사업관리\2025년\07.2025년_KHOA_해양예측정보 종합분석 및 특화 해양예보\05.납품자료\총해수위예측\01.원시자료\조사원\원본자료\전처리_전\전처리전\종합"

# 모든 station 디렉터리 순회
for station_name in os.listdir(base_dir):
    station_path = os.path.join(base_dir, station_name)
    if not os.path.isdir(station_path):
        continue

    for file_name in os.listdir(station_path):
        if not file_name.endswith(".txt"):
            continue

        file_path = os.path.join(station_path, file_name)

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # "관측시간"이 포함된 줄 찾기 (3줄 이상 제거 보장 + 유연성)
            data_start_idx = next(i for i, line in enumerate(lines) if "관측시간" in line)

            # 그 줄부터 나머지로 파일 덮어쓰기
            cleaned_lines = lines[data_start_idx:]
            with open(file_path, 'w', encoding='utf-8') as f:
                f.writelines(cleaned_lines)

            print(f"[완료] {station_name}/{file_name} → 앞 줄 제거 완료")

        except Exception as e:
            print(f"[오류] {station_name}/{file_name} 처리 중 오류 발생: {e}")
