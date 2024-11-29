import os
import sys

sys.path.append("/home/sdh/HTY")
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader


"""
read files from 'results/cumulative_shap/csvs' 
for each site in ["Incheon", "Janghang", "Tongyeong"] 
    read files only that contains "df_drwaing" string.
    if "METEO" or "TOHT" or "TYPHOON" is in fname, the flag should be that.
    other wise, flag = "NORMAL". 

    for each flag, summarize each dataframes.
"""


def summarize_dataframes():
    sites = ["Incheon", "Janghang", "Tongyeong"]
    flags = ["METEO", "TOHT", "TYPHOON"]
    base_path = Path("results/cumulative_shap/csvs")

    summary = {}

    for site in sites:
        site_files = [f for f in base_path.glob(f"{site}_*df_drawing.csv")]

        for file in site_files:
            flag = "NORMAL"
            for f in flags:
                if f in file.name:
                    flag = f
                    break

            if flag not in summary:
                summary[flag] = []

            df = pd.read_csv(file, index_col="Unnamed: 0")
            if "wp" in df.index:
                df.loc["astro"] += df.loc["wp"]
                df.drop(index=["wp"], inplace=True)
            summary[flag].append(df)

    for flag, dfs in summary.items():
        combined_df = pd.concat(dfs).groupby(level=0).mean()
        summary[flag] = combined_df.describe()

    return summary


summarized_data = summarize_dataframes()
for flag, summary in summarized_data.items():
    print(f"Summary for {flag}:")
    print(summary)
