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
    """read all related raw csvs and qc and save as pd.DataFrame format
    : 각각의 지점을 합치지 않고, 따로 qc완료 됬다고 반환함

    여러 site 합쳐서 input 만드는 방법 고찰
    방법1 : 같은 시간에 한번에 합치기 (column 늘어남)
        ml modeling에서 iter / chain 방법으로 여러 군데 합치기 불가능함.
        직접 코드를 짜는것도 안됨. 원리상 불가능. 딥러닝도 안됨.
        단순 each방식으로만 가능함
        일단 한지점 아무거나 골라서 학습해봄.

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
    for i, tmp_site in enumerate(all_sites):
        csv = pd.DataFrame()

        if cfg.station == "Janghang":
            # buoy 자료 읽기
            csv_buoy = pd.read_csv(
                f"{cfg.raw_csv_path}/{csv_buoy_list[i]}",
                encoding="euc-kr",
                index_col="일시",
            )
            csv_buoy.index = pd.to_datetime(csv_buoy.index)

            # 홍수통제소 자료 읽기
            # TODO 서천군이 그나마 쓸만한 자료같고, 청양군은 장항 두 지점과 너무 멀어보여서 뺌.
            idx_hongsu = [i for i in range(len(csv_list)) if "서천군" in csv_list[i]][0]

            csv_hongsu = pd.read_csv(
                f"{cfg.raw_csv_path}/{csv_list[idx_hongsu]}",
                encoding="euc-kr",
                index_col="시간",
            )
            csv_hongsu.index = pd.to_datetime(csv_hongsu.index)
            csv_hongsu = csv_hongsu.replace(" ", np.nan)

            # 아래 둘 단위는 ... 그냥 쓰도록 함. 어차피 해양 부이랑 다른 속성의 정보니까.
            # 부이, 홍수통제소 정보 합침
            csv_buoy["수위"] = csv_hongsu.수위
            # 유량은 전부다 0이라 안넣음
            # csv_tmp0["유량"] = csv_tmp1.유량

            csv = csv_buoy.copy()
            csv = csv.reset_index()

        else:
            csv = pd.read_csv(
                f"{cfg.raw_csv_path}/{csv_buoy_list[i]}", encoding="euc-kr"
            )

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

        new_index = pd.date_range(
            "2013-01-01 00:00:00", "2022-12-31 23:59:00", freq="60T"
        )

        # =========== qc ===========
        # 기압 튀는값 제거
        csv.loc[csv.기압.diff().abs() >= 20, "기압"] = np.nan

        # 풍속 0값 제거
        csv.loc[csv.풍속 == 0, "풍속"] = np.nan

        # # csv 간격이 일정하지 않음 !!
        # (csv.index[1:] - csv.index[:-1]).unique()

        csv_final = pd.DataFrame(index=new_index)

        for column in csv.columns:
            csv_final.loc[csv.index, column] = csv[column]

        assert len(csv_final) == len(new_index), "csv time index has stange time values"
        # 아래 merging 방법은 인덱스가 이상하게 합쳐짐 ... 왜지
        # csv_final2 = pd.merge(csv_final, csv, left_index=True, right_index=True, how="outer")
        # csv_final3 = csv_final.join(csv)
        # csv_final.index = new_index

        csv_final = csv_final.reset_index()
        csv_final = csv_final.rename(columns={"index": "일시"})

        csv_final.to_csv(f"{cfg.qc_csv_path}/{cfg.station}_{tmp_site}.csv")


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
