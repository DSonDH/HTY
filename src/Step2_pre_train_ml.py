from typing import Union
import os

import joblib
import numpy as np
import pandas as pd

from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedGroupKFold
from Step1_preprocessing_columnWise import (
    ports_code2en_dict,
    preprocess_pipeline_HTY_columnWise,
)
from Step1_preprocessing_rowWise import preprocess_pipeline_HTY_rowWise
from Step1_preprocessing_utils import get_Xlag_Xfuture
from utils import (
    get_singleColName_from_multiCol,
    is_df_column_sorted_in_timeOrder,
)
from utils_visualize_HTY import (
    draw_time_series_input_and_save,
)


class Custom_kfold_CV:
    """Define 3fold evaluation split points using StratifiedGroupKFold

    Args:
        ? (dtype, Optional): Number of splits.
            Default: ?
    Method:
        split
    """

    def __init__(self, cfg: OmegaConf):
        self.cfg = cfg
        self.cv_periods = cfg.cv_periods
        self.SGKFold = StratifiedGroupKFold(n_splits=cfg.val_split_ratio)
        # for validation set extraction
        # StratifiedGroupKFold attempts to create folds which preserve
        # the percentage of samples for each class as much as possible
        # given the constraint of non-overlapping groups between splits.

    def split(self, X: Union[np.ndarray, dict], y: pd.DataFrame) -> tuple:
        """Drop nan values and get index of each split
        X, y가 같은 길이 가진다는 가정 하에 y의 datetime index가지고 split
        Args:
            X (Union[np.ndarray, dict]): design matrix.
                when 2d, ndarray
                when 3d, dict["X_obs":ndarray, "X_img":list]
            y (pd.Dataframe): label with time information columns.
        """
        if isinstance(X, dict):
            X = X["X_obs"]

        assert len(X) == len(y), "X and y have different length !"

        for period in self.cv_periods:
            test_mask = np.logical_and(period[0] < y.index, y.index <= period[1])
            X_train = X[~test_mask]
            y_train = y[~test_mask]

            test_idx = np.flatnonzero(test_mask)
            trVal_idx = np.flatnonzero(~test_mask)

            # FIXME 그룹설정은 하고싶고, 클래스 비율은 따질 게 없으니까 .. dummy y만들어서 줌.
            y_dummy = np.random.randint(0, 4, len(y_train))
            groups = y_train.index.year * 366 + y_train.index.dayofyear

            train_idx, valid_idx = list(
                self.SGKFold.split(X_train, y_dummy, groups=groups)
            )[0]

            train_idx = trVal_idx[train_idx]
            valid_idx = trVal_idx[valid_idx]

            assert len(set(train_idx) & set(valid_idx)) == 0
            assert len(set(train_idx) & set(test_idx)) == 0
            assert len(set(valid_idx) & set(test_idx)) == 0
            assert len(test_mask) == len(set(valid_idx)) + len(set(train_idx)) + len(
                set(test_idx)
            )

            yield train_idx, valid_idx, test_idx


def load_obs_data(cfg: OmegaConf) -> tuple:
    """load preprocessed observation data, remove nan instances and return cv object
    # FIXME cfg.input_features으로 필터링 안한걸 받아야 함. 나중에 cv split 내부에서 필터링 함
    # TODO: 이런 세세한 구현은 일반화 함수에는 적합하지 않은 코드임. 나중에 모두 삭제할 것.
    # TODO: 나중에 사용자가 알아서 원하는 위치에 구현하도록 하는게 맞다...
    Args:

    """
    # FIXME time-series forecasting이고, len(pred_h) > 1이고, num_output도 여러개인 3d 데이터가
    # 출력되어야 한다면, 이 코드 수정해야하고,
    # config validity check assert문 추가되야하고,
    # scaler 적용 방식도 바껴야하고
    # iteration 도는 fitting 함수도 로직이 조금 바껴야하고
    if cfg.is_timeseries_forecast and cfg.num_outputs > 1:
        assert False, "Write your elegant code here!"

    # y = _y.filter(regex=r"(ws|ap)")  # multiple regular expression

    if cfg.model_name in cfg.model_using_3d_obs and not cfg.is_lag_used:
        assert 0, (
            "model and input processing description does not match !!! \n "
            "Example : time series 3D data 뽑아야 하는데 lagging 날리는 옵션 넣는 경우"
        )

    meta = {}  # accessory informations for miscellaneous processing.

    if not os.path.exists(cfg.processed_obs_path):
        print("Dataset do not exist. Preprocess first!")
        if cfg.merging_each_site_fashion == "column":
            preprocess_pipeline_HTY_columnWise(cfg)

        elif cfg.merging_each_site_fashion == "row":
            preprocess_pipeline_HTY_rowWise(cfg)

        else:
            raise ValueError("site merging fashion unrecognizable!")

    X = joblib.load(cfg.processed_obs_path)["x"]

    if (not "reproduce" in cfg.exp_name) or cfg.reproduce.train_with == "step1Tr":
        # 이중 column 처리

        names = get_singleColName_from_multiCol(X.columns)
        X = X.set_axis(names, axis=1)

    # # 원하는 지점 X의 meta를 추출한다
    # if not "reproduce" in cfg.exp_name:
    #     site_boundary = get_column_siteBoundary(cfg, X.columns)

    #     # multi-index를 쓰는 경우 어떻게 활용하는지 테스트 잠깐 ...
    #     # test1 = X.loc["2013-01-01 02:00:00" : "2013-01-01 04:00:00"]
    #     # test1 = X.xs("2013-01-01 02:00:00", level=1)
    #     # test2 = X.xs("외연도", level=0)

    #     for site_idx in range(len(site_boundary) - 1):
    #         X_tmp = X.iloc[
    #             :, site_boundary[0 + site_idx] : site_boundary[1 + site_idx]
    #         ]
    #         if X_tmp.site[0] == cfg.site:
    #             break

    if "reproduce" in cfg.exp_name:
        _y = joblib.load(cfg.processed_obs_path)["y_residual"]
    else:
        _y = joblib.load(cfg.processed_obs_path)["y"]
        _y = _y[_y.columns.drop(list(_y.filter(regex="00")))]

    idx = cfg.sites.index(cfg.site) + 1

    # feature prediction 단계에서는 어려 KMAbuoy 중에 한 지점 골라야 함.
    # residual은 station안에 sites마다 동일하므로 다르게 처리
    if "predict" in cfg.exp_name:
        if cfg.pred_feature != "residual":
            if cfg.pred_feature == "riverHeight":
                y = _y.filter(like=f"{cfg.pred_feature}{idx}")
            else:
                y = _y.filter(like=cfg.pred_feature).filter(
                    like=f"{cfg.y_keyword}{idx}"
                )
        else:
            y = _y.filter(like=cfg.pred_feature)
    else:
        # 조위는 site별로 동일하므로
        y = _y.filter(like=cfg.pred_feature)

    if cfg.is_timeseries_forecast:
        """
        exp_name : predict_HeadOnce
        pred_feature : riverHeight
        model_version : both_version
        model : lgb
        pred_hour : range(1_24_1)
        site : 신안
        """
        if not is_df_column_sorted_in_timeOrder(cfg, y, is_future=True):
            y = y.iloc[:, ::-1]

    # # draw residual histogram
    # from Step1_data_analysis.Draw_histogram import draw_histogram_base

    # data = y.values.squeeze()
    # data2 = data[~np.isnan(data)]
    # data3 = y.diff()
    # draw_histogram_base(
    #     cfg.pred_feature,
    #     data3,
    #     cfg.station,
    #     f"results/residual_histogram/diff_{cfg.station}_QCversion.jpg",
    #     bins_list=np.arange(data2.min(), data2.max(), 0.1),
    #     is_log_scale=True,
    # )

    # 원하는 지점의 datetime, weight_by~~, is_typhoon을 뽑는다
    for item in cfg.meta_types:
        # if not "reproduce" in cfg.exp_name:
        #     meta[item] = X_tmp[item]
        # else:
        meta[item] = X[item]

        if "reproduce" in cfg.exp_name and "weight_by" in item:
            # weight기준이 계속 바뀌고 있으니
            # weight를 X에 저장해놓지 말고 나중에 계산하는게 맞을듯.
            # add weight indicator
            if cfg.give_weight_by is not None:
                dummy = cfg.give_weight_by.criteria
                criteria = dummy.split("_")[0]
                threshold = float(dummy.split("_")[-1])

                boolean = y.filter(like=cfg.pred_feature).values >= threshold
                weight_values = [1 if boolean[i] else 0 for i in range(len(X))]
                meta[f"weight_by_{criteria}"] = pd.Series(
                    data=weight_values, index=X.index
                )

    # remove meta from X
    # 다른지점의 lagging 변수는 살린다
    X = X.drop(columns=list(meta.keys()))
    if len(X.filter(like="weight").columns) > 0:
        X = X[X.columns.drop(list(X.filter(regex="weight_by")))]

    if "obsNMresidual" in cfg.exp_name and cfg.pred_feature in ["ap", "ws", "wh"]:
        # load Numerical Model data and make it as residual
        nm_ap = pd.read_csv(
            f"data/수치모델/processed/WRF_{cfg.station}_{cfg.site}_ap.csv",
            index_col="Unnamed: 0",
        )
        nm_ap.index = pd.to_datetime(nm_ap.index)
        nm_ws = pd.read_csv(
            f"data/수치모델/processed/WRF_{cfg.station}_{cfg.site}_ws.csv",
            index_col="Unnamed: 0",
        )
        nm_ws.index = pd.to_datetime(nm_ws.index)
        nm_wh = pd.read_csv(
            f"data/수치모델/processed/CWW3_{cfg.station}_{cfg.site}_wh.csv",
            index_col="Unnamed: 0",
        )
        nm_wh.index = pd.to_datetime(nm_wh.index)
        new_idx = pd.date_range(nm_wh.index[0], nm_wh.index[-1], freq="60T")
        nm_wh_interp = pd.DataFrame(index=new_idx, columns=nm_wh.columns)
        nm_wh_interp.loc[nm_wh.index] = nm_wh.values
        nm_wh_interp = nm_wh_interp.astype(float)
        nm_wh_interp.interpolate("linear", axis=0, inplace=True, limit=3)

        # ap, ws, wh, X의 intersection
        intersection_tmp = nm_wh_interp.index.intersection(nm_ap.index)
        intersection = X.index.intersection(intersection_tmp)

        nm_ap_selected = nm_ap.loc[intersection]
        nm_ws_selected = nm_ws.loc[intersection]
        nm_wh_selected = nm_wh_interp.loc[intersection]
        X_selected = X.loc[intersection]
        y_selected = y.loc[intersection]

        # X, y를 residual로 하자. 관심있는 특징만 그렇게 하는게 나을거 같음.
        # 각 residual을 예측하는데 그 자료만 수치모델이면 또 말이 안되는게
        # 대체할거면 싹 대체해야지 ...
        # ap, ws, wh모두 수치모델로 대체하되, 예측하려는 특징이랑 같은 특징만 입력도 residual인걸로 하자.

        df_nm_residual = pd.DataFrame(
            columns=[f"{cfg.pred_feature}-residual"], index=intersection
        )
        site_idx = cfg.sites.index(cfg.site) + 1
        if cfg.pred_feature == "ap":
            df_nm_residual.iloc[:, 0] = (
                X_selected.filter(
                    like=f"{cfg.pred_feature}-{cfg.y_keyword}{site_idx}_lag00"
                ).values.squeeze()
                - nm_ap_selected.values.squeeze()
            )
            nm_wh_lagg, _ = get_Xlag_Xfuture(cfg, nm_wh_selected)
            nm_ws_lagg, _ = get_Xlag_Xfuture(cfg, nm_ws_selected)

        elif cfg.pred_feature == "ws":
            df_nm_residual.iloc[:, 0] = (
                X_selected.filter(
                    like=f"{cfg.pred_feature}-{cfg.y_keyword}{site_idx}_lag00"
                ).values.squeeze()
                - nm_ws_selected.values.squeeze()
            )
            nm_wh_lagg, _ = get_Xlag_Xfuture(cfg, nm_wh_selected)
            nm_ap_lagg, _ = get_Xlag_Xfuture(cfg, nm_ap_selected)

        elif cfg.pred_feature == "wh":
            df_nm_residual.iloc[:, 0] = (
                X_selected.filter(
                    like=f"{cfg.pred_feature}-{cfg.y_keyword}{site_idx}_lag00"
                ).values.squeeze()
                - nm_wh_selected.values.squeeze()
            )
            nm_ws_lagg, _ = get_Xlag_Xfuture(cfg, nm_ws_selected)
            nm_ap_lagg, _ = get_Xlag_Xfuture(cfg, nm_ap_selected)

        nm_data_lagg, nm_data_future = get_Xlag_Xfuture(cfg, df_nm_residual)

        # 새로뽑은 residual을 원본 자료에 교체
        cols_X = X_selected.filter(
            like=f"{cfg.pred_feature}-{cfg.y_keyword}{site_idx}"
        ).columns
        new_X_columns = {col: col.replace("_lag", "-NMresidual_lag") for col in cols_X}

        cols_y = y_selected.filter(
            like=f"{cfg.pred_feature}-{cfg.y_keyword}{site_idx}"
        ).columns
        new_y_columns = {
            col: col.replace("_future", "-NMresidual_future") for col in cols_y
        }

        X_selected[cols_X] = nm_data_lagg
        X_selected.rename(columns=new_X_columns, inplace=True)

        y_selected[cols_y] = nm_data_future
        y_selected.rename(columns=new_y_columns, inplace=True)

        # target은 아닌데 수치모델인 다른 두개 feature도 lagging해서 대체해야함 !!
        if cfg.pred_feature == "ap":
            # FIXME: 추가하려는 사이트여러개 별로 다시 MM csv읽어서 채워넣어야함 ..!!
            ...
        elif cfg.pred_feature == "ws":
            ...
        elif cfg.pred_feature == "wh":
            ...

        print("Save the processed X and y !!!  -> 나중에 Step3가시화 부분에서 불러쓰기")

    if cfg.each_input_feature:
        # target과 동일한 feature만 입력으로 사용
        X = X.filter(like=cfg.pred_feature)

    if not cfg.is_lag_used:
        X = X.filter(like="lag00")

    # FIXME 여기서 필터링 하지 않고 cv split이후에 필터링 하기로 약속함.
    # column_select = []
    # for col in X.columns:
    #     for item in cfg.input_features:
    #         if item in col:
    #             column_select.append(col)
    #             break
    # X2 = X[column_select]

    # remove nan for X and y
    bool1 = X.isna().any(axis=1) if X.ndim > 1 else X.isna()
    bool2 = y.isna().any(axis=1) if y.ndim > 1 else y.isna()
    drop_mask = bool1 | bool2
    X_nonan = X.iloc[np.flatnonzero(~drop_mask)]
    y_nonan = y.iloc[np.flatnonzero(~drop_mask)]

    if cfg.check_obs_missing_ratio:
        print(f"missing ratio of X : {sum(drop_mask) / len(X) * 100 :.2f}")
        for col in X.columns:
            feat_tmp = X[col]
            missing_one_feat = sum(feat_tmp.isna()) / len(feat_tmp) * 100
            print(f"missing ratio of {col} : {missing_one_feat :.2f}")
        print()
        # FIXME 갯수확인  ==> dataFrame으로 바꾸기
        # meta["is_typhoon"].sum()
        # meta["weight_by_wh"].sum()
        # (X_nonan.wh_lag00 >= 3).sum()

        # X_nonan[X_nonan.site == "덕적도"]["weight_by_wh"].sum()
        # X_nonan[X_nonan.site == "외연도"]["weight_by_wh"].sum()

    # 태풍, 기압점프 시기 잔차 시계열 그림 -> 최대, 최소 파악하기위함이래
    if cfg.check_y_by_drawing:
        if not os.path.exists(f"results/input_residual_visualization_{cfg.station}"):
            os.makedirs(f"results/input_residual_visualization_{cfg.station}")

        for col in y_nonan.filter(like=cfg.pred_feature).columns:
            y_tmp = y_nonan[col]

            indices = y_tmp.index[:: 24 * 30].to_list()
            indices.append(y_tmp.index[-1])
            for i, time in enumerate(indices[:-1]):
                save_path = f"results/input_residual_visualization_{cfg.station}/{col}_{time}.jpg"
                data = y.loc[time : indices[i + 1], col]
                x_index = np.arange(len(data))
                x_ticks = x_index[:: 24 * 11]
                xticklabels = data.iloc[x_ticks].index

                draw_time_series_input_and_save(
                    cfg,
                    data,
                    x=x_index,
                    label_name=col,
                    save_path=save_path,
                    x_ticks=x_ticks,
                    xticklabels=xticklabels,
                    dpi=100,
                    dot_size=10,
                )

    if cfg.check_obs_by_drawing:
        if not os.path.exists(f"results/input_visualization_{cfg.station}"):
            os.makedirs(f"results/input_visualization_{cfg.station}")

        for col in X.filter(like="lag00").columns:
            X_tmp = X[col]

            indices = X_tmp.index[:: 24 * 60].to_list()
            indices.append(X_tmp.index[-1])
            for i, time in enumerate(indices[:-1]):
                save_path = (
                    f"results/input_visualization_{cfg.station}/{col}_{time}.jpg"
                )
                data = X.loc[time : indices[i + 1], col]
                x_index = np.arange(len(data))
                x_ticks = x_index[:: 24 * 11]
                xticklabels = data.iloc[x_ticks].index

                # if cfg.station == "Tongyeong" and "ws" in col:
                #     data = X.loc[time : indices[i + 1], "ws-buoyKHOA_lag00"]
                #     data2 = X.loc[time : indices[i + 1], "ws-buoyKMA1_lag00"]
                #     data3 = X.loc[time : indices[i + 1], "ws-buoyKMA2_lag00"]

                #     draw_ourlier_check_time_series_input_and_save(
                #         cfg,
                #         data,
                #         data2,
                #         data3,
                #         x=np.arange(len(data)),
                #         label_name="ws-buoyKHOA_lag00",
                #         save_path=f"results/input_visualization_{cfg.station}/outlier_check_{col}_{time}.jpg",
                #         x_ticks=x_ticks,
                #         xticklabels=xticklabels,
                #         dpi=100,
                #         dot_size=10,
                #     )

                # draw_time_series_input_and_save(
                #     cfg,
                #     data,
                #     x=x_index,
                #     label_name=col,
                #     save_path=save_path,
                #     x_ticks=x_ticks,
                #     xticklabels=xticklabels,
                #     dpi=100,
                #     dot_size=10,
                # )

    if y_nonan.ndim == 1:
        y_nonan = pd.DataFrame(y_nonan)

    # apply to meta typhoon informations
    for key in meta.keys():
        meta[key] = meta[key][~drop_mask]

    assert not X_nonan.isna().sum().sum()

    cv = Custom_kfold_CV(cfg)

    return X_nonan, y_nonan, cv, meta


def load_img_data(cfg: OmegaConf) -> tuple:
    """laod image data list
    이미지만 쓸 때 kfold cv를 적용할 수 있을까 ... ?
    multimodal에서는 obs, img 교집합 timepoint를 선택하는 방법을 사용 중.
    """
    station = cfg.station
    port_name = ports_code2en_dict[station]
    # if cfg.catalogue.processed_img != None:
    #     # laod processed image data
    #     assert 0, "write your elegant code here !"
    #     return 0, 0, 0

    img_path = cfg.data_img_path

    # CCTV 이미지 경로는 나중에 잘 합쳐놔야함 !
    # 일단 4년치 합쳐지기 전에는 하드코딩 해놓겠음

    full_names = []
    full_labels = []
    for label in [0, 1, 2]:
        path_2021 = f"{img_path}/cctv_test/seafog_{port_name}/{label}"
        path_2022 = f"{img_path}/cctv_train/seafog_{port_name}/{label}"
        img_names_2021 = os.listdir(path_2021)
        img_names_2022 = os.listdir(path_2022)

        # 이미지 이름에 full_path 더함
        img_names_2021 = list(map(lambda x: f"{path_2021}/{x}", img_names_2021))
        img_names_2022 = list(map(lambda x: f"{path_2022}/{x}", img_names_2022))
        full_names.extend(img_names_2021)
        full_names.extend(img_names_2022)
        full_labels.extend([label] * len(img_names_2021))
        full_labels.extend([label] * len(img_names_2022))

    cctv_times = pd.to_datetime(
        [item.split("_")[-1][:-4] for item in full_names],
        format="%Y%m%d%H%M%S",
    )
    X_img = pd.DataFrame(
        data={"cctv_path": full_names},
        index=cctv_times,
    )
    y_img = pd.DataFrame(
        data={"cctv_gt": full_labels},
        index=cctv_times,
    )

    # test = y_img.index + pd.Timedelta(hours=cfg.pred_hour)
    # 현재 cctv를 보고 미래 cctv가 있어서 라벨링 된 라벨값을 예측
    # 각 timepoint별로, 미래 예측시간이 있으면 그 timepoint select.
    select_idx = []
    new_labels = []
    for i in range(len(y_img)):
        future = y_img.index[i] + pd.Timedelta(hours=cfg.pred_hour)
        if future in y_img.index:
            select_idx.append(i)
            idx = y_img.index.get_loc(future)
            new_labels.append(y_img.iloc[idx]["cctv_gt"])

    # 현재 CCTV와 미래 CCTV 모두 있는 timepoint만 선택함
    # 미래껀 label을 위해 존재해야함.
    # TODO label 없어도 학습되도록 하려면 코드 수정 필요
    X_img2 = X_img.iloc[select_idx]
    y_img2 = y_img.iloc[select_idx].copy()
    y_img2["cctv_gt"] = new_labels

    cv = Custom_kfold_CV(cfg)

    return X_img2, y_img2, cv
