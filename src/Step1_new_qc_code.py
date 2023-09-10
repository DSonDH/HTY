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
    # read all related raw csvs
    csv_list = os.listdir("data/")
    csv_list = [item for item in csv_list if cfg.station in item]

    csv = pd.DataFrame()
    if cfg.station == "Janghang":
        # for csv_name in csv_list:
        #     csv_tmp = pd.read_csv(f"data/{csv_name}", encoding="euc-kr")
        #     csv = pd.merge(csv, csv_tmp)
        # FIXME: ml modeling에서 iter / chain 방법으로 여러 군데 합치기 불가능함.
        # FIXME: 직접 코드를 짜는것도 안됨. 원리상 불가능. 딥러닝도 안됨.
        # FIXME: 단순 each방식으로만 가능함
        # 일단 한지점 아무거나 골라서 학습해봄.
        csv_tmp0 = pd.read_csv(f"data/{csv_list[2]}", encoding="euc-kr", index_col="일시")
        csv_tmp0.index = pd.to_datetime(csv_tmp0.index)
        csv_tmp1 = pd.read_csv(f"data/{csv_list[1]}", encoding="euc-kr", index_col="시간")
        csv_tmp1.index = pd.to_datetime(csv_tmp1.index)

        # 아래 둘 단위는 ... 그냥 쓰도록 함. 어차피 해양 부이랑 다른 속성의 정보니까.
        
        csv_tmp1 = csv_tmp1.replace(" ", np.nan)
        csv_tmp0["수위"] = csv_tmp1.수위
        # 유량은 전부다 0이라 안넣음
        # csv_tmp0["유량"] = csv_tmp1.유량

        csv = csv_tmp0.copy()
        csv = csv.reset_index()

    else:
        # FIXME: 다른 위치 합치는 코드... 물론 iter / chain 방식 학습은 안되겠지만
        csv = pd.read_csv(f"data/{csv_list[0]}", encoding="euc-kr")

    assert len(csv) > 0, "recorded csv has no informations !"

    renamer = {
        "일시": "일시",
        "풍속(m/s)": "풍속",
        "현지기압(hPa)": "기압",
        "유의파고(m)": "파고",  # FIXME: 단위 체크
        "파주기(sec)": "파주기",
    }

    if cfg.station == "Janghang":
        renamer.update({"수위": "riverHeight"})
        # renamer.update({"수위": "riverHeight", "유량": "flowAmount"})

    csv = csv.rename(columns=renamer)[renamer.values()]
    csv = csv.set_index(pd.to_datetime(csv.일시))
    csv = csv.drop(columns=["일시"])
    csv = csv.sort_index()

    new_index = pd.date_range("2013-01-01 00:00:00", "2022-12-31 23:59:00", freq="60T")

    csv_final = pd.DataFrame(index=new_index)

    # =========== qc ===========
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

    csv_final.to_csv(f"data/csv_qc_ver2/{cfg.station}.csv")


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
