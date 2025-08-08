import pandas as pd
import shap
import joblib
import numpy as np

# load tr, val, te meta as pkl
exp_name = "log_predict_end2end_patchTST_aug0.5_PEsincos_weightedLoss2"
site = "Tongyeong"

meta = joblib.load(f"./data/Step3/{exp_name}_Step3Meta_{site}.pkl")
dataset_tr = meta["dataset_tr"]
dataset_val = meta["dataset_val"]
dataset_te = meta["dataset_te"]

df_X_whole = pd.concat([dataset_tr.df, dataset_val.df, dataset_te.df])
df_X_whole[:] = dataset_tr.scaler.inverse_transform(df_X_whole.values)
df_X_whole_rain = df_X_whole.filter(like="rain")
index_rain = df_X_whole_rain.index[(df_X_whole_rain.values > 0.1).any(axis=1)]


# Load reproduction data and prediction output
# future 24개 데이터를 고려한 feature 개수 37x 개
# TODO 로드할 파일의 경로와 이름(포맷) 지정해야함

data_ml_train = joblib.load(
    f"./data/processed/step2_meta_model_input/predict_{site}_allSite_XYTrainVal.pkl"
)
data_ml_test = joblib.load(
    f"/home/sdh/HTY/data/processed/step2_meta_model_input/predict_{site}_allSite_XYTest.pkl"
)

data = pd.concat([data_ml_train["x"], data_ml_test["x"]])

# Load reproduction model
# TODO 로드할 모델의 경로와 이름 지정
model_path = f"outputs/log_predict_HeadOnce_noWP_weightThresh30_typhoonV2/{site}/allSite/range(1_24_1)/residual/lgb_rgrs/multirun/2023-11-24/21-05-38/model_allSite.h5"
model = joblib.load(model_path)


# 해당 기간 결측값 여부를 status로 표시
# TODO Reproduction data 와 Prediction output에서 결측값을 빼지 않았다면 어떻게 처리할 것인지 정해야 함

# data_X의 Timestamp 리스트 가져오기
list_X = data.index.tolist()

# SHAP 뽑아내기 위해 np array로 변환
whole_pred_hour_scores = []
for idx_model in range(24):
    explainer = shap.TreeExplainer(model.estimators_[idx_model])
    shap_value = explainer(data.values)

    # shap_value를 feature별 1차 가공
    # ws1, ap1, wh1, ws2, ap2, wh2, rain1, solar1, rain2, solar2, river, residual, typhoon
    temp_result = np.zeros((len(data), 16), dtype=float)

    # shap_value를 feature별 2차 가공
    # TODO 그래서 shap value중 어떤걸 표출할지 결정해야 함
    # 일단은 ws, ap, wh, rain, typhoon
    shap_result = np.zeros((len(data), 5), dtype=float)

    rain_colIdx = [i for i, col in enumerate(data.columns) if "rain" in col]
    ws_colIdx = [i for i, col in enumerate(data.columns) if "ws" in col]
    ap_colIdx = [i for i, col in enumerate(data.columns) if "ap" in col]
    wh_colIdx = [i for i, col in enumerate(data.columns) if "wh" in col]
    solar_colIdx = [i for i, col in enumerate(data.columns) if "solar" in col]
    river_colIdx = [i for i, col in enumerate(data.columns) if "river" in col]
    residual_colIdx = [i for i, col in enumerate(data.columns) if "residual" in col]
    typhoon_colIdx = [i for i, col in enumerate(data.columns) if "typhoon" in col]

    categories = {
        "rain": rain_colIdx,
        "ws": ws_colIdx,
        "ap": ap_colIdx,
        "wh": wh_colIdx,
        "solar": solar_colIdx,
        "river": river_colIdx,
        "residual": residual_colIdx,
        "typhoon": typhoon_colIdx,
    }

    dict = {}
    for name, indices in categories.items():

        values = []
        for i in range(len(data)):  # ROWs
            values.append(shap_value.values[i, indices].mean())

        dict[name] = np.mean(values)

    shap_result = pd.DataFrame(dict, index=[0])

    # shap value minmax scaling
    abs_result = abs(shap_result)
    shap_result_scaled = abs_result / abs_result.sum(axis=1)[0] * 100

    print(shap_result_scaled["rain"])
    whole_pred_hour_scores.append(shap_result_scaled["rain"])

print(np.mean(whole_pred_hour_scores))
