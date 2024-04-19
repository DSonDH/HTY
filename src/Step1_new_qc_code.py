import os
import argparse
from omegaconf import OmegaConf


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

    일단은 방법1으로 과업 진행함 .. 방법2는 index중복처리가 헬이더라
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
