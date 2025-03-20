import pandas as pd
import numpy as np


if __name__ == "__main__":
    nm_path = "data/수치모델"
    site_name_to_code_dict = {
        "Incheon": "DT_0001",
        "Janghang": "DT_0024",
        "Tongyeong": "DT_0014",
    }

    columns = [f"month{i + 1}" for i in range(12)]
    data = {
        "Incheon": [
            444.1,
            446.0,
            450.0,
            459.2,
            467.5,
            474.6,
            481.1,
            485.9,
            479.5,
            470.5,
            460.2,
            448.5,
        ],
        "Tongyeong": [
            138.4,
            137.6,
            138.0,
            143.1,
            149.7,
            156.2,
            158.0,
            164.6,
            164.7,
            157.6,
            148.8,
            142.0,
        ],
        "Janghang": [
            355.2,
            356.4,
            360.3,
            368.5,
            376.4,
            382.1,
            390.8,
            395.3,
            389.1,
            378.6,
            369.1,
            359.8,
        ],
    }

    all_times = pd.date_range(
        "2013-01-01 00:00", "2023-01-01 00:00", freq="60T", inclusive="both"
    )  # FIXME 얘는 +9시간 안해도 됨 .. ? 일단 값 차이는 거의 없을것임 나중에 1/100하니 0.001 정도
    df_a0Total = pd.DataFrame(index=all_times, columns=data.keys())

    for station in list(data.keys()):
        for i, month in enumerate(range(1, 13)):
            df_a0Total.loc[
                (df_a0Total.index.month == month)
                & (df_a0Total.index.day == 1)
                & (df_a0Total.index.hour == 0),
                station,
            ] = data[station][i]

    df_a0Total = df_a0Total.astype(float)
    df_a0Total.interpolate("linear", axis=0, inplace=True)
    df_a0Total.drop(index="2023-01-01", inplace=True)


    mohid_time_load = np.load("data/수치모델/MOHID_time2.npy")
    mohid_times = [
        pd.to_datetime("1900-01-01 00:00") + pd.Timedelta(hours=item + 9)
        for item in mohid_time_load
    ]  # 2019-09-03 12:00 ~ 2023-09-14 11:00


    mohid_zeta = np.load("data/수치모델/MOHID_zeta2.npy")
    df_zeta = pd.DataFrame(
        index=mohid_times, columns=["Incheon", "Janghang", "Tongyeong"], data=mohid_zeta
    )

    intersection = df_a0Total.index.intersection(df_zeta.index)
    df_a0Total = df_a0Total.loc[intersection]
    df_zeta = df_zeta.loc[intersection]

    # FIXME: 미터단위 말고 cm단위로 변경했으니까 아래 코드 수정해야될지도?
    df_merged = df_a0Total / 100 + df_zeta  # column 알아서 매칭해서 더해줌
    # df_merged = df_merged
    df_merged.to_csv("data/수치모델/processed_NM.csv")
