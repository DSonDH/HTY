import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# 한글 폰트 설정
plt.rcParams["font.family"] = "NanumGothic"

# 경로 설정
base_path = "/home/kjh/share/HTY/data/model_input/2025"  # 사용자 환경에서는 "/home/kjh/share/HTY/data/model_input/2025"
output_base = "/home/kjh/share/HTY/outputs/2025_residual_vis"  # 사용자 환경에서는 "/home/kjh/share/HTY/outputs/2025_residual_vis"
os.makedirs(output_base, exist_ok=True)

# 파일 이름 매핑
file_names = {
    "인천": "khoa_Incheon_tide.csv",
    "여수": "khoa_Yeosu_tide.csv",
    "서귀포": "khoa_Seogwipo_tide.csv",
    "속초": "khoa_Sokcho_tide.csv",
}

# 지역별 시각화 대상 날짜 매핑
date_mapping = {
    "인천": ["2025-03-25", "2025-06-20"],
    "여수": ["2025-03-03", "2025-03-28", "2025-04-14", "2025-06-16"],
    "속초": ["2025-03-25", "2025-06-16"],
    "서귀포": ["2025-03-27", "2025-04-12", "2025-04-22"],
}

# 전체 지역 반복
for region, file_name in file_names.items():
    full_path = os.path.join(base_path, file_name)
    if not os.path.exists(full_path):
        continue  # 해당 파일이 없으면 skip

    # CSV 불러오기
    df = pd.read_csv(full_path, encoding="cp949")
    df["시간"] = pd.to_datetime(df["시간"])
    df["residual"] = df["실측조위(cm)"] - df["예측조위(cm)"]
    df.set_index("시간", inplace=True)

    # 저장 폴더 생성
    region_output_dir = os.path.join(output_base, region)
    os.makedirs(region_output_dir, exist_ok=True)

    # 날짜별 시각화
    for date_str in date_mapping[region]:
        day = pd.to_datetime(date_str)
        df_day = df[(df.index >= day) & (df.index < day + pd.Timedelta(days=1))]

        if df_day.empty:
            continue

        # 시각화
        plt.figure(figsize=(15, 4))
        plt.plot(df_day.index, df_day["residual"], label="Residual", color="tab:blue")
        plt.title(f"{region} - {date_str} Residual (1분 간격)", fontsize=13)
        plt.xlabel("시간")
        plt.ylabel("Residual (cm)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(mdates.HourLocator(interval=1))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # 저장
        save_path = os.path.join(
            region_output_dir, f"{region}_{date_str}_residual_raw.png"
        )
        plt.savefig(save_path, dpi=300)
        plt.close()

save_path  # 확인용 출력 경로 중 마지막 경로
