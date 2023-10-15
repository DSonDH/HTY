import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from omegaconf import OmegaConf
from utils import is_equivalent_time_interval

LAT_LON_DICT = {
    "Namhae": (34.41, 127.59),
    "Geoje": (34.46, 128.54),
    "Tongyeong": (34.23, 128.13),
}

RENAMER_KMA = {
    "일시": "datetime",
    "풍속(m/s)": "ws",
    "현지기압(hPa)": "ap",
    "유의파고(m)": "wh",  # 단위 체크
    "파주기(sec)": "wp",
}

RENAMER_KHOA = {
    # "관측시간": "datetime",
    "풍속(m/s)": "ws",
    "기압(hPa)": "ap",
    "유의파고(MOSE.HF)(m)": "wh",
    "유의파주기(MOSE.HF)(sec)": "wp",
}


def merge_observatories_and_qc(cfg: OmegaConf) -> pd.DataFrame:
    """자료 합치고, qc할거 하고 중간과정 저장하기"""
    # Incheon : 해양기상
    # Janghang : 해양기상, 홍수통제
    # Tongyeong : 해양기상, 해양관측

    # buoyKMA
    csv = pd.DataFrame(
        index=pd.date_range(
            "2013-01-01 00:00",
            "2023-01-01 00:00",
            freq="60T",
            inclusive="left",
        )
    )
    csv_buoyKMA_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
    for i, csv_buoyKMA in enumerate(csv_buoyKMA_dirs):
        csv_buoyKMA_tmp = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/해양기상부이/{csv_buoyKMA}",
            encoding="euc-kr",
        )
        new_name_buoyKMA = [
            item + "-buoyKMA" if item != "datetime" else item
            for item in RENAMER_KMA.values()
        ]
        new_name_buoyKMA_dict = {
            item: value
            for item, value in zip(RENAMER_KMA.values(), new_name_buoyKMA)
        }
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.rename(columns=RENAMER_KMA)[
            RENAMER_KMA.values()
        ]
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.rename(columns=new_name_buoyKMA_dict)
        csv_buoyKMA_tmp.datetime = pd.to_datetime(csv_buoyKMA_tmp.datetime)
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.set_index("datetime")
        csv_buoyKMA_tmp.sort_index(inplace=True)
        csv_buoyKMA_tmp.drop_duplicates(keep="last", inplace=True)

        # column 별로 이름 다르게 csv에 합치기
        for feat in new_name_buoyKMA[1:]:
            csv[f"{feat}{i + 1}"] = csv_buoyKMA_tmp[feat]

    # ASOS
    csv_asos_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/종관기상관측")
    if len(csv_asos_dirs) == 0:
        csv[f"rain"] = -1
        csv[f"solarRadiation"] = -1
    else:
        for i, csv_asos in enumerate(csv_asos_dirs):
            csv_asos_tmp = pd.read_csv(
                f"{cfg.data_path}/{cfg.station}/종관기상관측/{csv_asos}",
                encoding="euc_kr",
            )
            # csv_hongsu.index = pd.to_datetime(csv_hongsu.index)
            csv_asos_tmp = csv_asos_tmp.replace(" ", np.nan)
            csv_asos_tmp.일시 = pd.to_datetime(csv_asos_tmp.일시)
            csv_asos_tmp = csv_asos_tmp.set_index("일시")
            csv_asos_tmp.sort_index(inplace=True)

            if "강수량(mm)" in csv_asos_tmp.columns:
                # matching index에만 강수량 추가되는거 확인함
                csv[f"rain{i + 1}"] = csv_asos_tmp["강수량(mm)"]
                csv[f"rain{i + 1}"].fillna(0.0, inplace=True)
            else:
                csv[f"rain{i + 1}"] = 0

            if "일사량" in csv_asos_tmp.columns:
                csv[f"solarRadiation{i + 1}"] = csv_asos_tmp["일사량"]
                # matching index에만 강수량 추가되는거 확인함
            else:
                csv[f"solarRadiation{i + 1}"] = 0

    # 해양관측부이 자료 읽기
    if cfg.station == "Tongyeong":
        csv_buoyKHOA = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/해양관측부이/해양관측부이_남해동부.csv",
            encoding="euc_kr",
            low_memory=False,
        )

        csv_buoyKHOA.관측시간 = pd.to_datetime(csv_buoyKHOA.관측시간)
        csv_buoyKHOA = csv_buoyKHOA.set_index("관측시간")
        csv_buoyKHOA.index = csv_buoyKHOA.index.rename("datetime")
        csv_buoyKHOA.sort_index(inplace=True)
        # 210901 00:00부터 염분이 사라지고 칼럼인덱스가 하나씩 줄어들어서, 예외처리해야함.
        index_debug = csv_buoyKHOA.index.get_loc("2021-09-01 00:00:00")

        # new_name_buoyKHOA = [
        #     item + "-buoyKHOA" if item != "datetime" else item
        #     for item in RENAMER_KHOA.values()
        # ]

        csv_buoyKHOA_normal = csv_buoyKHOA.iloc[:index_debug]
        csv_buoyKHOA_error = csv_buoyKHOA[index_debug:]

        errorFix_column_index = [
            csv_buoyKHOA_normal.columns.get_loc(item) - 1
            for item in list(RENAMER_KHOA.keys())
        ]

        columns_after = csv_buoyKHOA_error.columns[errorFix_column_index]
        # columns_before = csv_buoyKHOA_error.columns[
        #     [item + 1 for item in errorFix_column_index]
        # ]
        csv_buoyKHOA_error = csv_buoyKHOA_error.loc[:, columns_after]

        RENAMER_KHOA_error = {
            columns_after[i]: list(RENAMER_KHOA.values())[i]
            for i in range(len(RENAMER_KHOA))
        }

        csv_buoyKHOA_normal = csv_buoyKHOA_normal.rename(columns=RENAMER_KHOA)[
            RENAMER_KHOA.values()
        ]
        csv_buoyKHOA_error = csv_buoyKHOA_error.rename(
            columns=RENAMER_KHOA_error
        )[RENAMER_KHOA_error.values()]

        csv_buoyKHOA_refined = pd.concat(
            [csv_buoyKHOA_normal, csv_buoyKHOA_error], axis=0
        )

        csv_buoyKHOA_refined.drop_duplicates(keep="last", inplace=True)

        # 여기서 30분 간격 -> 1시간 간격으로 변경됨
        csv_buoyKHOA_refined_resampleAvg = (
            csv_buoyKHOA_refined.replace("-", np.nan)
            .astype(float)
            .resample("60T")
            .mean()
        )

        intersection = csv.index.intersection(
            csv_buoyKHOA_refined_resampleAvg.index
        )

        for feature in ["ap", "wh", "ws", "wp"]:
            csv[f"{feature}-buoyKHOA"] = np.nan
            csv.loc[
                intersection, f"{feature}-buoyKHOA"
            ] = csv_buoyKHOA_refined_resampleAvg.loc[intersection, f"{feature}"]

            # 통영 ws가 이상한 값이므로, -1 값으로 채우기
            if "ws" in feature:
                csv[f"{feature}-buoyKHOA"] = -1

    # 홍수통제소 자료 읽기
    csv_hongsu_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
    if len(csv_hongsu_dirs) > 0:
        for i, csv_hongsu in enumerate(csv_hongsu_dirs):
            csv_hongsu_tmp = pd.read_csv(
                f"{cfg.data_path}/{cfg.station}/홍수통제소/{csv_hongsu}",
                encoding="euc_kr",
                index_col="시간",
            )
            csv_hongsu_tmp.index = pd.to_datetime(csv_hongsu_tmp.index)
            csv_hongsu_tmp.sort_index(inplace=True)
            csv_hongsu_tmp = csv_hongsu_tmp.replace(" ", np.nan)
            csv[f"riverHeight{i + 1}"] = csv_hongsu_tmp.수위
    else:
        csv[f"riverHeight"] = 1

    assert len(csv) > 0, "recorded csv has no informations !"

    # =========== qc ===========
    # 기압 튀는값 제거
    csv = csv.replace("-", np.nan)
    csv = csv.astype(float)

    assert is_equivalent_time_interval(
        csv.index, pd.Timedelta("60T")
    ), "There is missing timepoint. diff method will lead to nonsensical value!"


    for feat in csv.filter(like="ap").columns:
        csv.loc[csv[feat].diff().abs() >= 20, feat] = np.nan

    # 풍속 0값 제거
    for feat in csv.filter(like="ws").columns:
        csv.loc[csv[feat] == 0, feat] = np.nan

    # wh 0값 제거
    for feat in csv.filter(like="wh").columns:
        csv.loc[csv[feat] == 0, feat] = np.nan

    return csv


def preprocess(cfg: OmegaConf) -> None:
    """read all related raw csvs and qc and save as pd.DataFrame format
    : 각각의 지점을 합치지 않고, 따로 qc완료 됬다고 반환함

    여러 site 합쳐서 input 만드는 방법 고찰
    방법1 : 같은 시간에 한번에 합치기 (column 늘어남)
        ml modeling에서 iter / chain 방법으로 여러 군데 합치기 불가능함.
        직접 코드를 짜는것도 안됨. 원리상 불가능. 딥러닝도 안됨.
        단순 each방식으로만 가능함

    방법2 : 같은시간이어도 무시하고, row wise하게 합치기
        각 지점별로 동일한 시간대라도 각각의 학습 instance로 만들려고 하면
        자료 갯수도 더 많이 가져갈 수 있음.
        다만, TWH예측의 경우 동일한 residual_TWH를 다른 site가 공유하므로
        label 하나에 대해 여러 X가 있게되긴 하지만 구현은 가능함.

    일단은 방법 2를 선택함 !
    """
    csv_list = os.listdir(cfg.raw_csv_path)
    csv_list = [item for item in csv_list if cfg.station in item]

    csv_buoy_list = [item for item in csv_list if "buoy" in item]

    assert len(csv_buoy_list) > 0, "no raw file available !"

    all_sites = [item.split("_")[-1][:-4] for item in csv_buoy_list]
    # for i, tmp_site in enumerate(all_sites):
    #     csv_final = merge_observatories_and_qc(csv_buoy_list, csv_list)

    #     csv_final.to_csv(f"{cfg.qc_csv_path}/{cfg.station}_{tmp_site}.csv")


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
