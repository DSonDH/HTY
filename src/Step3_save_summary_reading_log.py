from typing import Union

import os
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf


def record_results_using_log(cfg: Union[DictConfig, OmegaConf]) -> None:
    pred_hours = cfg.pred_hours
    models = cfg.models
    ports = cfg.stations
    metrics = cfg.metrics

    df = pd.DataFrame(
        columns=metrics + ["model"],
    )
    df_summary = pd.DataFrame(
        columns=cfg.summary_columns
    ).T

    save_dir = cfg.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    with pd.ExcelWriter(f"{save_dir}/all_port_bestScore.xlsx") as excel_writer:

        for port in ports:

            for pred_hour in pred_hours:
                cfg.pred_hour = pred_hour
                cfg.station_code = port

                best_f1 = -np.inf
                best_model_name = None
                best_metrics = None
                for model in models:
                    
                    target = f"./outputs/log_{cfg.exp_name}/{port}/{pred_hour}/{model}"
                    all_metric_yamls = list(
                        (Path(target)).glob('**/metrics.yaml')
                    )
                    
                    # TODO best model, best param 존재하면 그거 읽고 넘기기.

                    f1_all_trials = []
                    for metric_file in all_metric_yamls:
                        f1 = OmegaConf.load(metric_file)[cfg.best_criteria]
                        f1_all_trials.append(f1)

                    if np.max(f1_all_trials) > best_f1:
                        best_model_name = model
                        best_trial = np.argmax(f1_all_trials)
                        best_metric_yaml = all_metric_yamls[best_trial]
                        best_f1 = np.max(f1_all_trials)
                        best_metrics = OmegaConf.load(best_metric_yaml)

                assert best_f1 > 0, "f1 score is strange T_T"
                assert best_model_name is not None, \
                    'best model name is strange !!!'
                assert best_metrics is not None, \
                    'best model metrics is strange !!!'

                # filter metrics with metrics specified on configure file
                selected_metrics = [best_metrics[item] for item in cfg.metrics]
                
                df.loc[str(pred_hour), :] = selected_metrics + [best_model_name]
                df.to_excel(
                    excel_writer, sheet_name=port, index_label=port, header=True
                )
                df_summary.loc[f"acc_{pred_hour}", port] = best_metrics['ACC']
                df_summary.loc[f"f1_macro_{pred_hour}",
                               port] = best_metrics['F1_macro']
                
            # show one port-result
            print(f'\n---- {port} ----')
            print(df)

        df_summary.to_csv(f"{save_dir}/summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KHOA tuning code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

    record_results_using_log(cfg_base)
