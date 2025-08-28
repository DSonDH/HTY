import os
import pandas as pd
from pathlib import Path

# 대상 디렉터리
csv_dir = Path(r"C:\Users\ust21\Downloads\조위2\조위관측_csv_전처리완료\최종\위도")

# 인코딩 리스트
encodings_to_try = ["utf-8", "utf-8-sig", "cp949", "euc-kr"]

# 디렉터리 내 CSV 파일 순회
for file_path in csv_dir.glob("*.csv"):
    df = None
    successful_encoding = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            successful_encoding = enc
            print(f"[불러옴] {file_path.name} ({enc})")
            break
        except Exception:
            continue

    if df is None:
        print(f"[실패] {file_path.name}: 인코딩 불가")
        continue

    # "-<" 값을 빈 문자열로 대체
    df.replace("-", "", inplace=True)

    # 성공한 인코딩으로 덮어쓰기 저장
    df.to_csv(file_path, index=False, encoding=successful_encoding)
    print(f"[저장 완료] {file_path.name} (빈칸 정리 완료, {successful_encoding}로 저장)")
