import os
import glob
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# 1. 관측 지점 정의 (lat, lon)
points = {
    "Incheon": (37.451, 126.592),
    # "Janghang": (36.006, 126.687),
    # "Tongyeong": (34.827, 128.434),
    "Sokcho": (38.207, 128.594),
    "Seogwipo": (
        33.202,
        126.541,
    ),  # 기존 :33.240, 126.560. 바다쪽인 위치로 변경 :33.202, 126.541
    "Yeosu": (34.747, 127.765),
}

# 2. 관측소 메타데이터에서 MSL 불러오기
meta_path = "data/수치모델/khoa_tide_obs_meta.xlsx"  # ← 실제 경로로 변경
meta_df = pd.read_excel(meta_path, header=None).iloc[3:]
# meta_df.columns = [
#     "No",
#     "Station",
#     "Latitude",
#     "Longitude",
#     "MSL_cm",
#     "Other1",
#     "Other2",
#     "Other3",
#     "Other4",
#     "Other5",
#     "Other6",
# ]
# meta_df = meta_df[["관측소번호", "관측소명", "위도", "경도", "MSL(cm)"]]
meta_df = meta_df.rename(
    columns={
        0: "Station_No",
        1: "Station",
        2: "Latitude",
        3: "Longitude",
        4: "MSL_cm",
    }
)
meta_df = meta_df.dropna(subset=["Latitude", "Longitude", "MSL_cm"])  # nan값 열 삭제
meta_df["Latitude"] = pd.to_numeric(meta_df["Latitude"])
meta_df["Longitude"] = pd.to_numeric(meta_df["Longitude"])
meta_df["MSL_cm"] = pd.to_numeric(meta_df["MSL_cm"])

# 관측소별 MSL 딕셔너리 생성
msl_dict = {}
for name, (lat_pt, lon_pt) in points.items():
    meta_df["dist"] = (meta_df["Latitude"] - lat_pt) ** 2 + (
        meta_df["Longitude"] - lon_pt
    ) ** 2
    nearest = meta_df.loc[meta_df["dist"].idxmin()]
    msl_dict[name] = nearest["MSL_cm"]

# 3. 수치모델 데이터 경로 설정
base_dir = "data/수치모델/2025"
# base_dir = "data/수치모델/2022"
output_dir = "outputs/수치모델/output_csv"
individual_dir = os.path.join(output_dir, "individual_points")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(individual_dir, exist_ok=True)
file_list = sorted(glob.glob(os.path.join(base_dir, "*.hdf5")))

# 4. 데이터 저장용
zeta_data = {name: [] for name in points}
time_list = []

# 5. 파일 반복
for filepath in file_list:
    with h5py.File(filepath, "r") as f:
        print(filepath)

        def print_structure(name, obj):
            print(name)

        # `# f.visititems(print_structure)` is a commented-out line of code in the provided Python
        # script. This line is a call to the `visititems` method of the `h5py.File` object `f`.

        f.visititems(print_structure)
        lat = f["Grid/Latitude"][:][:-1, :-1]
        lon = f["Grid/Longitude"][:][:-1, :-1]

        raw_time = f["Time/Time_00001"][:]
        time_base = datetime(*map(int, raw_time))  # UTC 기준

        zeta_path = "Results/water level"
        time_steps = len(f[zeta_path])

        for t in range(time_steps):
            dataset_name = f"{zeta_path}/water level_{t+1:05d}"
            zeta = f[dataset_name][:]

            # zeta = np.where(zeta < -1e10, np.nan, -zeta * 100)  # m → cm, 부호 반전
            zeta = np.where(zeta < -1e10, np.nan, zeta * 100)  # m → cm, 부호 반전

            timestamp = time_base + timedelta(hours=t + 9)  # KST 보정
            time_list.append(timestamp)

            for name, (target_lat, target_lon) in points.items():
                dist = (lat - target_lat) ** 2 + (lon - target_lon) ** 2
                y, x = np.unravel_index(np.argmin(dist), lat.shape)
                val = zeta[y, x]
                # MSL 보정
                if not np.isnan(val):
                    val += msl_dict[name]
                zeta_data[name].append(val if not np.isnan(val) else np.nan)

# 6. 결과 저장
# ✅ 한글 폰트 설정 (시스템에 따라 변경)
# 예: 나눔고딕 설치 후
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import os

font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"  # Ubuntu 예시
font_name = fm.FontProperties(fname=font_path).get_name()
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False  # 마이너스 깨짐 방지

# ✅ 데이터 저장
df = pd.DataFrame({"Time": time_list})
for name in points:
    df[name] = zeta_data[name]
df.to_csv(os.path.join(output_dir, "zeta_timeseries_with_MSL_2025.csv"), index=False)

# ✅ 시각화
plt.figure(figsize=(16, 6))
for name in points:
    if df[name].notna().sum() == 0:
        continue
    plt.plot(df["Time"], df[name], label=name)

plt.title("Zeta (조위, cm) Time Series [MSL + KST 보정]")
plt.xlabel("시간")
plt.ylabel("조위 (cm)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "zeta_plot_with_MSL_2025.png"))
print("Plot saved to:", os.path.join(output_dir, "zeta_plot_with_MSL_2025.png"))
plt.close()

# 8. 개별 저장
for name in points:
    point_df = df[["Time", name]].copy()
    point_df.columns = ["Time", "Zeta_cm"]
    point_df.to_csv(os.path.join(individual_dir, f"{name}.csv"), index=False)
