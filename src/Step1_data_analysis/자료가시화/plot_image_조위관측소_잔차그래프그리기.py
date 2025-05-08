import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import rc
from datetime import datetime
import os
import glob

# 한글 폰트 설정-> 마음에 드는걸로 바꿔도될듯. 
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 기호 깨짐 방지

# 디렉터리 내의 파일에서 관측소 이름과 경로 자동 추출
base_path = r"D:\특화해양\code\조위관측소_조위csv\backup"
csv_files = glob.glob(os.path.join(base_path, "*_조위관측_*.csv"))

for file_path in csv_files:
    filename = os.path.basename(file_path)
    station_name = filename.split('_')[0]  # ex: "인천"

    df = pd.read_csv(file_path, encoding='utf-8-sig') #cp949라면 , 아래 변환코드이용하여 변경 후 사용. 주석으로 첨부.
    df['시간'] = pd.to_datetime(df['시간'])
    df['년월'] = df['시간'].dt.to_period('M') # 1시간 간격의 데이터이므로 1시간 간격으로 그림x2.

    save_dir = os.path.join(base_path, f"{station_name}_plots")
    os.makedirs(save_dir, exist_ok=True)

    for ym in df['년월'].unique():
        month_df = df[df['년월'] == ym].copy()
        if month_df.empty:
            continue

        month_df['잔차'] = month_df['조위'] - month_df['예측조위']

        fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 6), sharex=True)

        axes[0].plot(month_df['시간'], month_df['조위'], label='tide', color='black', linewidth=1)
        axes[0].plot(month_df['시간'], month_df['예측조위'], label='prediction', color='gray', linewidth=1)
        axes[0].set_ylabel("Tide (cm)", fontsize=12)
        axes[0].legend(loc='upper left', fontsize=10)
        axes[0].grid(True, linestyle='--', alpha=0.5)

        axes[1].plot(month_df['시간'], month_df['잔차'], label='tidal residual', color='red', linewidth=1)
        axes[1].set_ylabel("residual (cm)", fontsize=12)
        axes[1].legend(loc='upper left', fontsize=10)
        axes[1].grid(True, linestyle='--', alpha=0.5)

        # 제목 크게, 굵게 설정
        fig.suptitle(f"{station_name} - {ym.strftime('%Y-%m')}\nWater level and Tide prediction",
                     fontsize=18, fontweight='bold')

        axes[1].set_xlabel("Date", fontsize=12)
        axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.xticks(rotation=0, fontsize=10)

        plt.tight_layout(rect=[0, 0, 1, 0.93])

        save_path = os.path.join(save_dir, f"{station_name}_{ym.strftime('%Y%m')}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
        
'''
import os
import pandas as pd

# 변환할 폴더 경로
folder_path = "D:/특화해양/code/조위관측소_조위csv"

# 폴더 내 CSV 파일 목록 수집
csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]

# 결과 출력용
converted = []
failed = []

# 변환 처리
for file_name in csv_files:
    file_path = os.path.join(folder_path, file_name)
    try:
        # 기존 cp949 인코딩으로 읽기
        df = pd.read_csv(file_path, encoding='cp949')
        
        # utf-8-sig 인코딩으로 덮어쓰기 저장
        df.to_csv(file_path, encoding='utf-8-sig', index=False)
        
        print(f" 변환 완료: {file_name}")
        converted.append(file_name)
    except Exception as e:
        print(f" 변환 실패: {file_name} → {e}")
        failed.append((file_name, str(e)))

# 요약 출력
print("\n=== 변환 완료 파일 ===")
for f in converted:
    print(f)

if failed:
    print("\n=== 변환 실패 파일 ===")
    for f, err in failed:
        print(f"{f}: {err}")
'''