import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import pandas as pd
import platform
import os

# 📌 한글 폰트 설정
if platform.system() == "Windows":
    plt.rcParams["font.family"] = "Malgun Gothic"
elif platform.system() == "Darwin":  # macOS
    plt.rcParams["font.family"] = "AppleGothic"
else:  # Linux
    plt.rcParams["font.family"] = "NanumGothic"

plt.rcParams["axes.unicode_minus"] = False
matplotlib.use("Agg")

# === 데이터 정의 ===
# 2022년
# data = {
#     "인천": {
#         "TYPHOON": {
#             "AI_RMSE": 25.68111,
#             "MOHID_RMSE": 42.96513,
#             "Astro_RMSE": 28.95576,
#         },
#         "TOHT": {"AI_RMSE": 9.004914, "MOHID_RMSE": 77.6508, "Astro_RMSE": 10.20451},
#         "Normal": {"AI_RMSE": 16.8, "MOHID_RMSE": 48.2, "Astro_RMSE": 18.5},
#     },
#     "속초": {
#         "TYPHOON": {
#             "AI_RMSE": 15.57511,
#             "MOHID_RMSE": 8.696074,
#             "Astro_RMSE": 22.78286,
#         },
#         "TOHT": {"AI_RMSE": 2.083663, "MOHID_RMSE": 14.1041, "Astro_RMSE": 16.42707},
#         "Normal": {"AI_RMSE": 5.7, "MOHID_RMSE": 10.4, "Astro_RMSE": 14.8},
#     },
#     "서귀포": {
#         "TYPHOON": {
#             "AI_RMSE": 12.48074,
#             "MOHID_RMSE": 30.37922,
#             "Astro_RMSE": 16.32749,
#         },
#         "TOHT": None,
#         "Normal": {"AI_RMSE": 6.4, "MOHID_RMSE": 30.1, "Astro_RMSE": 10.6},
#     },
#     "여수": {
#         "TYPHOON": {
#             "AI_RMSE": 16.42601,
#             "MOHID_RMSE": 22.97725,
#             "Astro_RMSE": 25.95732,
#         },
#         "TOHT": {"AI_RMSE": 4.928856, "MOHID_RMSE": 39.0883, "Astro_RMSE": 6.650106},
#         "Normal": {"AI_RMSE": 6.7, "MOHID_RMSE": 24.7, "Astro_RMSE": 11.4},
#     },
# }

# 2025년 3월기상해일
data = {
    "인천": {
        "METEO": {
            "AI_RMSE": 16.943,
            "MOHID_RMSE": 71.993,
            "Astro_RMSE": 23.509,
        },
    },
    "속초": {
        "METEO": {
            "AI_RMSE": 6.104,
            "MOHID_RMSE": 8.577,
            "Astro_RMSE": 17.671,
        },
    },
    "서귀포": {
        "METEO": {
            "AI_RMSE": 9.137,
            "MOHID_RMSE": 13.141,
            "Astro_RMSE": 11.874,
        },
    },
    "여수": {
        "METEO": {
            "AI_RMSE": 11.705,
            "MOHID_RMSE": 15.364,
            "Astro_RMSE": 16.906,
        },
    },
}

# === 시각화용 데이터 변환 ===
df_plot = pd.DataFrame(columns=["Region", "Category", "Model", "RMSE"])
for region, categories in data.items():
    for cat, values in categories.items():
        if values is not None:
            for model, rmse in values.items():
                df_plot = pd.concat(
                    [
                        df_plot,
                        pd.DataFrame(
                            [
                                {
                                    "Region": region,
                                    "Category": cat,
                                    "Model": model,
                                    "RMSE": rmse,
                                }
                            ]
                        ),
                    ],
                    ignore_index=True,
                )


# === 공통 시각화 함수 정의 ===


# bar_label의 폰트 크기와 굵기 조정 함수
# def set_bar_label_font(ax, fontsize=20, fontweight="bold"):
#     for container in ax.containers:
#         for label in container.datavalues:
#             pass  # 호환성용, 실제 label 객체는 아래에서 접근
#         for txt in container._label_artists:
#             txt.set_fontsize(20ntsize)20             txt.set_fontweight(fontweight)


def plot_rmse_by_region(df, category, save_path, title):
    region_order = ["인천", "속초", "서귀포", "여수"]
    model_order = ["AI_RMSE", "MOHID_RMSE", "Astro_RMSE"]
    palette = sns.color_palette("Set2", n_colors=3)

    plt.figure(figsize=(12, 6))
    ax = sns.barplot(
        data=df[df["Category"] == category],
        x="Region",
        y="RMSE",
        hue="Model",
        hue_order=model_order,
        palette=palette,
        order=region_order,
    )

    # 수치 표시
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", label_type="edge", padding=2, fontsize=20)

    plt.title(title, fontsize=20)
    plt.ylabel("RMSE (cm)", fontsize=20)
    plt.xlabel("지역", fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(fontsize=20, title_fontsize=20)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


# === 시각화 실행 ===
# typhoon_path = (
#     "/home/kjh/share/HTY/results/RMSE_Category_vis/typhoon_rmse_by_region.png"
# )
# toht_path = "/home/kjh/share/HTY/results/RMSE_Category_vis/toht_rmse_by_region.png"
# normal_path = "/home/kjh/share/HTY/results/RMSE_Category_vis/normal_rmse_by_region.png"
meteo_path = (
    "./results/RMSE_Category_vis/meteo_rmse_by_region_2025.png"
)


# df_plot을 csv로 저장
df_plot.to_csv(
    "./results/RMSE_Category_vis/rmse_by_region_2025.csv",
    index=False,
    encoding="cp949",
)
# plot_rmse_by_region(df_plot, "TYPHOON", typhoon_path, "폭풍해일 기간 지역별 RMSE")
# plot_rmse_by_region(df_plot, "TOHT", toht_path, "백중사리 기간 지역별 RMSE")
# plot_rmse_by_region(df_plot, "Normal", normal_path, "평상시 기간 지역별 RMSE")
plot_rmse_by_region(df_plot, "METEO", meteo_path, "기상해일 기간 지역별 RMSE")

# print("저장 경로:", typhoon_path, toht_path)
# print("저장 경로:", normal_path)
