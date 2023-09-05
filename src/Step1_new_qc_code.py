import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from omegaconf import OmegaConf
from Step1_data_analysis.Draw_histogram import draw_histogram_base


LAT_LON_DICT = {
    "Namhae": (34.41, 127.59),
    "Geoje": (34.46, 128.54),
    "Tongyeong": (34.23, 128.13),
}


def preprocess(cfg: OmegaConf) -> None:
    if not os.path.exists(f"data/Raw_data_{cfg.station}.csv"):
        return

    csv = pd.read_csv(f"data/Raw_data_{cfg.station}.csv", encoding="euc-kr")
    assert len(csv) > 0, "recorded csv has no informations !"

    renamer = {
        "일시": "일시",
        "풍속(m/s)": "풍속",
        "현지기압(hPa)": "기압",
        "유의파고(m)": "파고",  # FIXME: 단위 체크
        "파주기(sec)": "파주기",
    }

    csv = csv.rename(columns=renamer)[renamer.values()]
    csv = csv.set_index(pd.to_datetime(csv.일시))
    csv = csv.drop(columns=["일시"])
    csv = csv.sort_index()

    new_index = pd.date_range("2013-01-01 00:00:00", "2022-12-31 23:59:00", freq="60T")

    csv_final = pd.DataFrame(index=new_index)

    # 기압 튀는값 제거
    csv.기압[csv.기압.diff().abs() >= 20] = np.nan

    # 풍속 0값 제거
    csv.기압[csv.풍속 == 0] = np.nan

    # # csv 간격이 일정하지 않음 !!
    # (csv.index[1:] - csv.index[:-1]).unique()

    for column in csv.columns:
        csv_final.loc[csv.index, column] = csv[column]

    assert len(csv_final) == len(new_index), "csv time index has stange time values"
    # 아래 merging 방법은 인덱스가 이상하게 합쳐짐 ... 왜지
    # csv_final2 = pd.merge(csv_final, csv, left_index=True, right_index=True, how="outer")
    # csv_final3 = csv_final.join(csv)
    # csv_final.index = new_index

    csv_final = csv_final.reset_index()
    csv_final = csv_final.rename(columns={"index": "일시"})

    csv_final.to_csv("data/csv_qc_ver2/Tongyeong.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY tuning code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg = OmegaConf.load(f"./conf/{args.config_name}")

    for station in cfg.stations:
        cfg.station = station

        preprocess(cfg)
