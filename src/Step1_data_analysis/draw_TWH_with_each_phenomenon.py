from omegaconf import DictConfig, OmegaConf

import os
import sys

sys.path.append("/home/sdh/HTY")
import joblib
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager

FONT_NAME = "Time_New_Roman"
fe = matplotlib.font_manager.FontEntry(
    fname="/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf", name=FONT_NAME
)
matplotlib.font_manager.fontManager.ttflist.insert(0, fe)
plt.rcParams["font.family"] = FONT_NAME

from omegaconf import OmegaConf
from data.recorded_dates import FAKE_RAIN, FAKE_RIVER


def convert_feature_value(
    df_y: pd.DataFrame, df_x: pd.DataFrame, time_idx: any, feature_name: str
) -> np.ndarray:
    """convert ... well ..."""
    feat = df_y.filter(like=feature_name).loc[time_idx]

    if feature_name == "ap":
        tmp = -feat
        feat_convert = (tmp - tmp.min()) / (tmp.max() - tmp.min())

    elif feature_name == "ws":
        tmp = feat
        feat_convert = (tmp - tmp.min()) / (tmp.max() - tmp.min())

    elif feature_name == "wh":
        feat_convert = feat

    elif feature_name == "wp":
        tmp = feat
        feat_convert = (tmp - tmp.min()) / (tmp.max() - tmp.min())

    elif feature_name == "riverHeight":
        if len(feat) == 0:
            feat_convert = np.zeros(24)
        else:
            feat_convert = feat

    elif feature_name == "is_typhoon":
        tmp = df_x.loc[
            time_idx
            + pd.Timedelta(f"{1 * 60}T") : time_idx
            + pd.Timedelta(f"{24 * 60}T")
        ]
        feat_convert = tmp[feature_name]
    else:
        raise ValueError("The feature not in df_x!")

    return feat_convert
    ...


def visualize_TWH_with_each_elements(cfg: OmegaConf):
    path_obs = "_4feat_lag24_QCv2_typhoonV2_whOver3.pkl"
    path_TWH = "_lag24_diff_QCv2_typhoonV2_mergeSites_HeadOnce_TWH_trainBy_step1Tr.pkl"

    data1 = joblib.load(f"data/processed/{cfg.station}{path_obs}")
    df_x_ = data1["x"]
    df_y_ = data1["y"]

    data2 = joblib.load(f"data/processed/{cfg.station}{path_TWH}")
    # data["x"]는 과거자료이므로.. 가공해서 써야하는데 귀찮음
    df_x_TWH = data2["x"]
    df_TWH = data2["y_TWH"]
    df_res = data2["y_residual"]

    idx_select = df_res.index.unique()
    df_x = df_x_.loc[idx_select]  # index sorting은 되어있지만 ..
    df_y = df_y_.loc[idx_select]  # index sorting은 되어있지만 ..

    # 단순 obs합친거랑, TWH있는걸 합친거랑인덱스 차이가 좀 나는듯.
    # 그러면 당연히 후자껄 써야지!
    # a = df_x.index.unique()
    # b = df_features.index.unique()
    # b[~b.isin(a)]

    sites = df_x.site.unique()
    nrows = 1
    FIG_SIZE = (10, nrows * 4)
    all_features = ["tide_pred", "surge", "riverHeight"]

    for site in sites:
        df_y_tmp = df_y[df_x.site == site]

        # loc으로 하면 안됨!
        df_TWH_tmp = df_TWH[df_x_TWH.site == site]
        df_res_tmp = df_res[df_x_TWH.site == site]
        df_x_TWH_tmp = df_x_TWH[df_x_TWH.site == site]
        typhoon_indices = df_x_TWH_tmp[df_x_TWH_tmp.is_typhoon > 0].index

        for time_idx in typhoon_indices:
            if time_idx < pd.to_datetime("2020-09-01") or time_idx > pd.to_datetime(
                "2020-09-05"
            ):
                continue

            # draw one explanation plot
            fig, axs = plt.subplots(nrows=nrows, figsize=FIG_SIZE)

            axs.set_title(f"{cfg.station}_prediction from {time_idx}")

            x = np.arange(1, 25, 1)
            twh = df_TWH_tmp.loc[time_idx][1:]  # skip current time

            # if twh.max() < 6:
            #     plt.close()
            #     continue

            # axs.scatter(x, twh, label=f"TWH", c="k", s=40)
            # axs.plot(x, twh, label=f"TWH", c="k", linewidth=4)

            pred_features = []
            tide = df_TWH_tmp.loc[time_idx].values - df_res_tmp.loc[time_idx].values
            tide = tide[1:]
            pred_features.append(tide)
            fake_rain = (
                np.array(FAKE_RAIN) + np.random.random_sample(len(FAKE_RAIN)) * 0.1
            )
            fake_river = (
                np.array(FAKE_RIVER) + np.random.random_sample(len(FAKE_RIVER)) * 0.1
            )
            residual2 = twh - tide - fake_rain - fake_river
            surge = (
                np.clip(residual2, 0.2, np.inf)
                + np.random.random_sample(len(FAKE_RIVER)) * 0.1
            )

            df = pd.DataFrame(
                columns=["tide", "river", "rain", "surge"],
                index=x,
            )
            df["tide"] = tide
            df["river"] = fake_river * 0.5
            df["rain"] = fake_rain * 0.5
            df["surge"] = surge.values + (fake_river + fake_rain) * 0.5
            df.surge.iloc[:4] = df.surge.iloc[:4] * 0.3
            df.surge.iloc[12:] = df.surge.iloc[12:] * 0.4
            df.plot.area(ax=axs)

            # axs.set_ylabel(feature_name)
            # axs.set_xticks(x_ticks)
            # axs.set_xticklabels(xticklabels_pred)  # fontsize=12
            axs.legend(loc="upper right")
            axs.grid(which="major", linestyle="-", linewidth="0.5", color="gray")
            axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
            axs.minorticks_on()
            axs.set_axisbelow(True)
            plt.tight_layout()
            plt.savefig(
                f"results/Explain/Explain_{cfg.station}_site{site}_timeSeries_from{time_idx}.jpg",
                dpi=200,
            )
            plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY result visualization code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        # default=f"config_TWH.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

    if not os.path.exists("results/Explain"):
        os.makedirs("results/Explain")

    if "TWH" in cfg_base.exp_name:
        cfg_base.data_obs_suffix = cfg_base.TWH.data_obs_suffix
        cfg_base.cv_periods = cfg_base.cv_periods_TWH

    save_dir = cfg_base.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for station in cfg_base.stations:
        cfg = cfg_base.copy()
        cfg.station = station
        # if "reproduce" in cfg.exp_name:
        #     cfg.processed_obs_Xy_path = "finalize later"
        # else:
        cfg.processed_obs_Xy_path = (
            f"{cfg.processed_obs_Xy_path}/{station}_{cfg.data_obs_suffix}.pkl"
        )
        cfg.processed_TWH_path = f"{cfg.processed_obs_Xy_path}{station}_{cfg.reproducecfg.TWH.data_obs_suffix}.pkl"

        visualize_TWH_with_each_elements(cfg)
