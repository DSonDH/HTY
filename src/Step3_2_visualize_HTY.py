import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf


typhoon_times = {  # 상륙 전후 3일로 보는게 좋음
    "BAVI": ["20200825", "20200828"],
    "CHABA": ["20160927", "20161007"],
    "CHAN-HOM": ["20150629", "20150714"],
    "DANAS": ["20131003", "20131010"],
    "HAISHEN": ["20200905", "20200908"],
    "MAYSAK": ["20200901", "20200904"],
    "HINNAMNOR": ["20220903", "20220907"],
    "KONG-REY": ["20180928", "20181008"],
    "LINGLING": ["20190904", "20190909"],
    "MITAG": ["20190929", "20191004"],
    "NAKRI": ["20140729", "20140804"],
    "OMAIS": ["20210821", "20210825"],
    "SOULIK": ["20180815", "20180826"],
    "TAPAH": ["20190921", "20190924"],
}


def plot_and_save_scatterPlot(
    feature_name: str,
    port_name: str,
    df: pd.DataFrame,
    cfg: OmegaConf,
):
    n_rows = 4
    n_cols = (len(df.columns) // 2) // n_rows

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(42, 21))  # figsize(width, height)

    idx = 1
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            x = np.arange(0, len(df.index))
            obs = df.filter(like=f"obs_{idx:02d}")
            pred = df.filter(like=f"pred_{idx:02d}")

            axes[row_idx, col_idx].scatter(
                obs, pred, color="gray", s=10, alpha=1.0, zorder=10
            )

            # x, y label setting
            axes[row_idx, col_idx].set_ylabel(df.columns[idx - 1], fontsize=13)

        idx += 1

    plt.suptitle(f"{port_name}_{feature_name}_pred[{cfg.pred_hours[0]}]", fontsize=60)
    fig.tight_layout()
    plt.savefig(
        f"{cfg.save_dir}/{port_name}_{feature_name}_pred[{cfg.pred_hours[0]}].jpg",
        dpi=200,
    )
    plt.close()


def plot_and_save_timeseries(
    port_name: str,
    df: pd.DataFrame,
    cfg: OmegaConf,
) -> None:
    time_indices = df.index
    feature_name = df.columns[0].split("_")[-1]

    x = np.arange(len(df.filter(like="obs").columns))

    for idx in time_indices:
        obs = df.filter(like="obs").loc[idx, :]
        pred = df.filter(like="pred").loc[idx, :]

        # draw time series
        fig, axs = plt.subplots(nrows=1, sharex=True)
        
        plt.title(f"prediction from {idx}")

        plt.scatter(x, pred, label=f"{feature_name}_pred", c="k")
        plt.plot(x, obs, label=f"{feature_name}_obs", c="b")

        plt.ylabel(feature_name)
        plt.legend(loc="lower left")
        plt.grid(which="major", linestyle="-", linewidth="0.5", color="gray")
        plt.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        plt.minorticks_on()

        plt.tight_layout()
        plt.savefig(
            f"{cfg.save_dir}/{port_name}_{feature_name}_timeSeries_from{idx}_pred[{cfg.pred_hours[0]}].jpg",
            dpi=200,
        )
        plt.close()
