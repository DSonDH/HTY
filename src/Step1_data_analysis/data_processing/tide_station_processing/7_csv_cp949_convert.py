import os
import pandas as pd

# 변환 대상 하위 디렉터리
target_dirs = ['마산', '안흥', '위도']
base_path = r'C:\Users\ust21\Downloads\조위2\조위관측_csv_전처리완료\최종'

for folder in target_dirs:
    folder_path = os.path.join(base_path, folder)

    for file_name in os.listdir(folder_path):
        if file_name.endswith('.csv'):
            file_path = os.path.join(folder_path, file_name)

            try:
                # 인코딩 자동 감지를 위해 먼저 읽기 (cp949, utf-8-sig 등 대응)
                try:
                    df = pd.read_csv(file_path, encoding='cp949')
                except UnicodeDecodeError:
                    df = pd.read_csv(file_path, encoding='utf-8-sig')

                # 덮어쓰기 저장 (cp949)
                df.to_csv(file_path, index=False, encoding='cp949')
                print(f"[✓] 변환 및 덮어쓰기 완료: {file_path}")

            except Exception as e:
                print(f"[X] 변환 실패: {file_path} -> {e}")
