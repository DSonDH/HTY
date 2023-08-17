import argparse
from omegaconf import OmegaConf

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import PowerTransformer, QuantileTransformer

# global variables; accepting import from other scripts

old_port_kor_names = [
    "인천항",
    "평택당진항",
    "목포항",
    "군산항",
    "부산항(북항)",
    "부산항신항",
    "대산항",
    "여수광양항",
    "해운대",
    "울산항",
    "포항항",
]
new_port_kor_names = [
    "인천항",
    "평택당진항",
    "목포항",
    "군산항",
    "부산항(북항)",
    "부산항(부산신항)",
    "대산항",
    "여수항",
    "해운대",
    "울산항",
    "포항항",
]

ports_code2en_dict = {
    "SF_0001": "Busan",
    "SF_0002": "NBusan",
    "SF_0003": "Incheon",
    "SF_0004": "PTDJ",
    "SF_0005": "Gunsan",
    "SF_0006": "Daesan",
    "SF_0007": "Mokpo",
    "SF_0008": "Yeosu",
    "SF_0009": "Haeundae",
    "SF_0010": "Ulsan",
    "SF_0011": "Pohang",
}
ports_code2kor_dict = {
    "SF_0001": "부산항(북항)",
    "SF_0002": "부산항(신항)",
    "SF_0003": "인천항",
    "SF_0004": "평택당진항",
    "SF_0005": "군산항",
    "SF_0006": "대산항",
    "SF_0007": "목포항",
    "SF_0008": "여수항",
    "SF_0009": "해운대",
    "SF_0010": "울산항",
    "SF_0011": "포항항",
}
ports_kor2code_dict = {
    "부산항(북항)": "SF_0001",
    "부산항(부산신항)": "SF_0002",
    "부산항신항": "SF_0002",
    "인천항": "SF_0003",
    "평택당진항": "SF_0004",
    "군산항": "SF_0005",
    "대산항": "SF_0006",
    "목포항": "SF_0007",
    "여수항": "SF_0008",
    "여수광양항": "SF_0008",
    "해운대": "SF_0009",
    "울산항": "SF_0010",
    "포항항": "SF_0011",
}
dtypes = {
    "항": str,
    "풍향(수치)": float,
    "풍속(m/s)": float,
    "기온(℃)": float,
    "수온(℃)": float,
    "기압(hPa)": float,
    "습도(%)": float,
    "시정(3km)": float,
    "시정(20km)": float,
    "source": str,
}
renamer = {
    "항": "station",
    "풍향(수치)": "wd",
    "풍속(m/s)": "ws",
    "기온(℃)": "temp",
    "수온(℃)": "sst",
    "기압(hPa)": "qff",
    "습도(%)": "rh",
    "강수량(mm)": "precipitation",
    "시정(3km)": "vis3",
    "시정(20km)": "vis20",
}


def get_dist_transformer(X_train, dist_transform_fn: str) -> object:
    """With sklearn preprocessing, convert to normal distribution"""
    if dist_transform_fn == "box-cox":
        dist_transformer = PowerTransformer(method="box-cox")
    elif dist_transform_fn == "yeo-johnson":
        dist_transformer = PowerTransformer(method="yeo-johnson")
    elif dist_transform_fn == "quantile":
        dist_transformer = QuantileTransformer(
            n_quantiles=500, output_distribution="normal"
        )
    else:
        raise NameError

    return dist_transformer.fit(X_train)


def apply_dist_transformer(
    fn: object, d_tr: np.ndarray, d_val: np.ndarray, d_te: np.ndarray
) -> tuple:
    """Apply distribution transformer for each feature
    왜 design matrix 통째로 안하냐고?
        train, test time 기간이 달라서 각각 만드는 non-sensical한 상황을 피하고,
        나중에 시계열3d자료나 여러 feature 동시에 사용할 때에도 쓸 수 있게
        확장 가능성 열어놓을려고.
    """
    for i in range(d_tr.shape[1]):
        d_tr[:, i] = fn.transform(np.expand_dims(d_tr[:, i], axis=1)).squeeze()
        d_val[:, i] = fn.transform(np.expand_dims(d_val[:, i], axis=1)).squeeze()
        d_te[:, i] = fn.transform(np.expand_dims(d_te[:, i], axis=1)).squeeze()

    return d_tr, d_val, d_te


def preprocess(cfg: OmegaConf) -> None:
    _csv = pd.read_csv(f"./data/csv_merged/merged_data_{cfg.station}.csv")
    _csv = _csv.rename(columns={"일시": "time"})
    _csv = _csv.set_index("time")
    _csv.index = pd.to_datetime(_csv.index)

    df = pd.DataFrame(index=_csv.index)

    renamer = cfg.features
    for i, feature in enumerate(["기압", "풍속", "파고", "파주기"]):
        csv_dummy = _csv.filter(like=feature)
        csv_dummy = csv_dummy.rename(columns={csv_dummy.columns[0]: renamer[i]})
        df = pd.concat([df, csv_dummy], axis=1)

    df = df.sort_index()

    # do pre-processing if you need it
    df = df.fillna(method="ffill", limit=2).fillna(method="bfill", limit=2)

    # instance extraction
    x = pd.concat(
        [
            df.shift(lag).add_prefix(f"lag_{lag:02d}_")
            for lag in range(0, cfg.lagging_duration + 1)
        ],
        axis=1,  # column이 늘어남
    )

    if isinstance(cfg.pred_hours[0], str):
        values = cfg.pred_hours[0][6:-1]
        from_ = int(values.split("_")[0])
        to_ = int(values.split("_")[1])
        interval_ = int(values.split("_")[2])
        pred_hours = np.arange(from_, to_ + 1, interval_)
    else:
        pred_hours = cfg.pred_hours
    y = pd.concat(
        [df.shift(-1 * pred).add_prefix(f"pred_{pred:02d}_") for pred in pred_hours],
        axis=1,  # column이 늘어남
    )

    x.index.name = "datetime"
    y.index.name = "datetime"

    index = [(i.split("_")[0] + i.split("_")[1], i.split("_")[2]) for i in x.columns]
    col1 = [index[i][1] for i in range(len(index))]
    col2 = [index[i][0] for i in range(len(index))]
    x.columns = [col1, col2]  # 2중 column

    save_fullPath = f"{cfg.processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"

    joblib.dump({"x": x, "y": y}, save_fullPath)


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
