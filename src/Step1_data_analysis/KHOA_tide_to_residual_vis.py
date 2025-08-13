import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

plt.rcParams["font.family"] = "NanumGothic"  # 한글 폰트 설정

# 경로 설정
base_path = r"/home/kjh/share/HTY/data/model_input/2025"
output_base = r"/home/kjh/share/HTY/outputs/2025_residual_vis"
os.makedirs(output_base, exist_ok=True)

file_names = {
    "인천": "khoa_Incheon_tide.csv",
    "여수": "khoa_Yeosu_tide.csv",
    "서귀포": "khoa_Seogwipo_tide.csv",
    "속초": "khoa_Sokcho_tide.csv",
}

for region, file_name in file_names.items():
    # 📥 원본 데이터 로드
    full_path = os.path.join(base_path, file_name)
    df = pd.read_csv(full_path, encoding="cp949")
    df["시간"] = pd.to_datetime(df["시간"])

    # ⏱ 정시(00분)만 추출
    df_on_hour = df[df["시간"].dt.minute == 0].copy()
    df_on_hour.set_index("시간", inplace=True)

    # ✅ residual 계산
    df_on_hour["residual"] = df_on_hour["실측조위(cm)"] - df_on_hour["예측조위(cm)"]

    # 📁 저장 폴더
    region_output_dir = os.path.join(output_base, region)
    os.makedirs(region_output_dir, exist_ok=True)

    # 💾 정시 데이터 CSV 저장
    output_csv_path = os.path.join(
        region_output_dir, f"{region}_residual_hourly_only.csv"
    )
    df_on_hour[["실측조위(cm)", "예측조위(cm)", "residual"]].reset_index().to_csv(
        output_csv_path, index=False, encoding="cp949"
    )
    print(f"💾 저장 완료: {output_csv_path}")

    # 📈 월별 시각화
    df = df_on_hour  # 정시 데이터만 사용
    months = df.resample("M").mean().index.strftime("%Y-%m").tolist()

    for month in months:
        start = pd.to_datetime(f"{month}-01")
        end = start + pd.offsets.MonthEnd(0)
        df_month = df[start:end]

        if df_month.empty:
            continue

        # 2σ 계산 (선택)
        mean_val = df_month["residual"].mean()
        std_val = df_month["residual"].std()
        upper_2sigma = mean_val + 2 * std_val

        plt.figure(figsize=(15, 4))
        plt.plot(
            df_month.index,
            df_month["residual"],
            label=f"{region} Residual",
            color="tab:blue",
        )
        plt.axhline(upper_2sigma, color="red", linestyle="--", label="+2σ")
        plt.title(f"{region} - {month} Residual", fontsize=13)
        plt.xlabel("날짜")
        plt.ylabel("Residual (cm)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=3))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

        # 그래프 저장
        save_path = os.path.join(region_output_dir, f"{region}_{month}_residual_.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"✅ 그래프 저장 완료: {save_path}")
