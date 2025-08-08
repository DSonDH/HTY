import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import platform
import os

# 📌 한글 폰트 설정
if platform.system() == "Windows":
    plt.rcParams["font.family"] = "Malgun Gothic"
elif platform.system() == "Darwin":  # macOS
    plt.rcParams["font.family"] = "AppleGothic"
else:  # Linux (NanumGothic이 설치되어 있어야 함)
    plt.rcParams["font.family"] = "NanumGothic"

plt.rcParams["axes.unicode_minus"] = False  # 마이너스 깨짐 방지
matplotlib.use("Agg")  # 서버/터미널 환경에서 GUI 백엔드 비활성화

# 📁 파일 경로 정의
obs_path = "/home/kjh/share/HTY/outputs/수치모델/compare/조사원_인천_2022_1시간간격.csv"
model_path = (
    "/home/kjh/share/HTY/outputs/수치모델/output_csv/individual_points/Incheon.csv"
)

# 📥 CSV 읽기 (한글 깨짐 방지 인코딩 설정)
try:
    df_obs = pd.read_csv(obs_path, encoding="utf-8-sig")
except UnicodeDecodeError:
    df_obs = pd.read_csv(obs_path, encoding="cp949")

try:
    df_model = pd.read_csv(model_path, encoding="utf-8-sig")
except UnicodeDecodeError:
    df_model = pd.read_csv(model_path, encoding="cp949")

# 🕒 시간 컬럼 변환
df_obs["datetime"] = pd.to_datetime(df_obs["datetime"])
df_model["Time"] = pd.to_datetime(df_model["Time"])

# 🏷️ 컬럼명 변경 (조위 및 예측조위)
df_obs = df_obs.rename(columns={"조위": "조위_obs", "예측조위": "예측조위_obs"})[
    ["datetime", "조위_obs", "예측조위_obs"]
]

df_model = df_model.rename(columns={"Zeta_cm": "조위_model"})[["Time", "조위_model"]]
df_model = df_model.rename(columns={"Time": "datetime"})

# 🔗 시간 기준 병합
df_merged = pd.merge(df_obs, df_model, on="datetime", how="inner")

# 2022년 데이터만 필터링 (혹시 다른 년도 데이터가 있을 경우)
# 2022년 데이터만 필터링 (혹시 다른 년도 데이터가 있을 경우)
df_merged = df_merged[df_merged["datetime"].dt.year == 2022]

# 1월 데이터 중 자정(00:00)마다 그래프 생성
month_num = 1
month_data = df_merged[df_merged["datetime"].dt.month == month_num]
if len(month_data) == 0:
    print(f"⚠️ {month_num}월 데이터 없음")
else:
    # 자정(00:00) 시각 추출
    midnight_times = month_data[month_data["datetime"].dt.hour == 0]
    for dt in midnight_times["datetime"]:
        # 해당 자정부터 24시간(하루) 데이터 추출
        day_start = dt
        day_end = dt + pd.Timedelta(days=1)
        day_data = month_data[
            (month_data["datetime"] >= day_start) & (month_data["datetime"] < day_end)
        ]
        if len(day_data) == 0:
            continue
        day = dt.day
        print(
            f"📊 1월 {day}일(자정 기준) 그래프 생성 중... (데이터 개수: {len(day_data)}개)"
        )
        plt.figure(figsize=(16, 8))

        plt.plot(
            day_data["datetime"],
            day_data["조위_obs"],
            label="조사원 조위 (실측)",
            color="blue",
            linewidth=1.5,
        )
        plt.plot(
            day_data["datetime"],
            day_data["예측조위_obs"],
            label="조사원 예측조위",
            linestyle="--",
            color="skyblue",
            linewidth=1.5,
            alpha=0.8,
        )
        plt.plot(
            day_data["datetime"],
            day_data["조위_model"],
            label="MOHID 모델 조위",
            color="red",
            linewidth=1.5,
            alpha=0.9,
        )

        plt.xlabel("시간", fontsize=12)
        plt.ylabel("조위 (cm)", fontsize=12)
        plt.title(
            f"인천 조위 비교 - 2022년 1월 {day}일 자정~24시 (조사원 vs MOHID)",
            fontsize=14,
            fontweight="bold",
        )
        plt.legend(fontsize=11, loc="upper right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        stats_text = f"""데이터 개수: {len(day_data)}개
조사원 조위 범위: {day_data['조위_obs'].min():.1f} ~ {day_data['조위_obs'].max():.1f} cm
MOHID 조위 범위: {day_data['조위_model'].min():.1f} ~ {day_data['조위_model'].max():.1f} cm
RMSE: {((day_data['조위_obs'] - day_data['조위_model'])**2).mean()**0.5:.2f} cm"""

        plt.text(
            0.02,
            0.98,
            stats_text,
            transform=plt.gca().transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )
        save_dir = f"outputs/수치모델/compare/monthly_plots/{month_num}월"
        os.makedirs(save_dir, exist_ok=True)
        day_save_path = f"{save_dir}/인천_조위_비교_2022_01월_{day:02d}일_자정.png"
        plt.savefig(day_save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  ✅ 1월 {day}일(자정 기준) 그래프 저장: {day_save_path}")


# months = [
#     "1월",
#     "2월",
#     "3월",
#     "4월",
#     "5월",
#     "6월",
#     "7월",
#     "8월",
#     "9월",
#     "10월",
#     "11월",
#     "12월",
# ]

# for month_num in range(1, 13):
#     # 해당 월 데이터 필터링
#     month_data = df_merged[df_merged["datetime"].dt.month == month_num]

#     if len(month_data) == 0:
#         print(f"⚠️ {months[month_num-1]} 데이터 없음")
#         continue

#     print(
#         f"📊 {months[month_num-1]} 그래프 생성 중... (데이터 개수: {len(month_data)}개)"
#     )

#     # 그래프 생성
#     plt.figure(figsize=(16, 8))

#     # 조사원 조위 (실측)
#     plt.plot(
#         month_data["datetime"],
#         month_data["조위_obs"],
#         label="조사원 조위 (실측)",
#         color="blue",
#         linewidth=1.5,
#     )

#     # 조사원 예측조위
#     plt.plot(
#         month_data["datetime"],
#         month_data["예측조위_obs"],
#         label="조사원 예측조위",
#         linestyle="--",
#         color="skyblue",
#         linewidth=1.5,
#         alpha=0.8,
#     )

#     # 모델 조위
#     plt.plot(
#         month_data["datetime"],
#         month_data["조위_model"],
#         label="MOHID 모델 조위",
#         color="red",
#         linewidth=1.5,
#         alpha=0.9,
#     )

#     # 그래프 설정
#     plt.xlabel("시간", fontsize=12)
#     plt.ylabel("조위 (cm)", fontsize=12)
#     plt.title(
#         f"인천 조위 비교 - 2022년 {months[month_num-1]} (조사원 vs MOHID)",
#         fontsize=14,
#         fontweight="bold",
#     )
#     plt.legend(fontsize=11, loc="upper right")
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()

#     # 통계 정보 텍스트 추가
#     stats_text = f"""데이터 개수: {len(month_data)}개
# 조사원 조위 범위: {month_data['조위_obs'].min():.1f} ~ {month_data['조위_obs'].max():.1f} cm
# MOHID 조위 범위: {month_data['조위_model'].min():.1f} ~ {month_data['조위_model'].max():.1f} cm
# RMSE: {((month_data['조위_obs'] - month_data['조위_model'])**2).mean()**0.5:.2f} cm"""

#     plt.text(
#         0.02,
#         0.98,
#         stats_text,
#         transform=plt.gca().transAxes,
#         fontsize=9,
#         verticalalignment="top",
#         bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
#     )

#     # 💾 월별 이미지 저장
#     month_save_path = f"{save_dir}/인천_조위_비교_2022_{month_num:02d}월.png"
#     plt.savefig(month_save_path, dpi=300, bbox_inches="tight")
#     plt.close()

#     print(f"  ✅ {months[month_num-1]} 그래프 저장: {month_save_path}")

# # 📊 전체 년도 요약 그래프도 생성
# plt.figure(figsize=(20, 10))

# # 모든 데이터 플롯 (다운샘플링으로 가독성 향상)
# sample_interval = max(1, len(df_merged) // 2000)  # 최대 2000개 포인트로 제한
# df_sampled = df_merged.iloc[::sample_interval]

# plt.plot(
#     df_sampled["datetime"],
#     df_sampled["조위_obs"],
#     label="조사원 조위 (실측)",
#     color="blue",
#     linewidth=1,
#     alpha=0.8,
# )

# plt.plot(
#     df_sampled["datetime"],
#     df_sampled["예측조위_obs"],
#     label="조사원 예측조위",
#     linestyle="--",
#     color="skyblue",
#     linewidth=1,
#     alpha=0.6,
# )

# plt.plot(
#     df_sampled["datetime"],
#     df_sampled["조위_model"],
#     label="MOHID 모델 조위",
#     color="red",
#     linewidth=1,
#     alpha=0.8,
# )

# plt.xlabel("시간", fontsize=14)
# plt.ylabel("조위 (cm)", fontsize=14)
# plt.title(
#     "인천 조위 비교 - 2022년 전체 (조사원 vs MOHID)", fontsize=16, fontweight="bold"
# )
# plt.legend(fontsize=12)
# plt.grid(True, alpha=0.3)
# plt.tight_layout()

# # 전체 통계 정보
# annual_rmse = ((df_merged["조위_obs"] - df_merged["조위_model"]) ** 2).mean() ** 0.5
# annual_mae = abs(df_merged["조위_obs"] - df_merged["조위_model"]).mean()
# correlation = df_merged["조위_obs"].corr(df_merged["조위_model"])

# annual_stats = f"""2022년 전체 통계
# 데이터 개수: {len(df_merged):,}개
# RMSE: {annual_rmse:.2f} cm
# MAE: {annual_mae:.2f} cm
# 상관계수: {correlation:.3f}
# 조사원 조위 범위: {df_merged['조위_obs'].min():.1f} ~ {df_merged['조위_obs'].max():.1f} cm
# MOHID 조위 범위: {df_merged['조위_model'].min():.1f} ~ {df_merged['조위_model'].max():.1f} cm"""

# plt.text(
#     0.02,
#     0.98,
#     annual_stats,
#     transform=plt.gca().transAxes,
#     fontsize=11,
#     verticalalignment="top",
#     bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.8),
# )

# # 💾 전체 년도 이미지 저장
# annual_save_path = f"{save_dir}/인천_조위_비교_2022_전체.png"
# plt.savefig(annual_save_path, dpi=300, bbox_inches="tight")
# plt.close()

# print(f"✅ 2022년 전체 그래프 저장: {annual_save_path}")

# # 📈 월별 통계 요약 출력
# print(f"\n📈 월별 통계 요약:")
# print("=" * 80)
# print(f"{'월':<4} {'데이터수':<8} {'RMSE(cm)':<10} {'MAE(cm)':<10} {'상관계수':<8}")
# print("-" * 80)

# for month_num in range(1, 13):
#     month_data = df_merged[df_merged["datetime"].dt.month == month_num]
#     if len(month_data) > 0:
#         rmse = ((month_data["조위_obs"] - month_data["조위_model"]) ** 2).mean() ** 0.5
#         mae = abs(month_data["조위_obs"] - month_data["조위_model"]).mean()
#         corr = month_data["조위_obs"].corr(month_data["조위_model"])
#         print(
#             f"{month_num:2d}월  {len(month_data):6,}개   {rmse:8.2f}   {mae:8.2f}   {corr:6.3f}"
#         )

# print(
#     f"\n🎯 총 {len([i for i in range(1,13) if len(df_merged[df_merged['datetime'].dt.month == i]) > 0])}개월 그래프 생성 완료!"
# )
# print(f"📁 저장 위치: {save_dir}")
