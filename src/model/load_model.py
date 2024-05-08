from typing import Optional, Dict, Callable
import lightgbm
import xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from utils_ml import (
    MyMultiOutputRegressor,
    MyIterativeML,
    MyRegressorChain,
    MyClassifierChain,
)
from model import (
    dnn,
    lstm,
    multimodal_fusion,
    ImageNetwork_using_torch_vision_backbone,
    Xception,
    patchTST,
)
from utils import DotDict


def get_estimator(model_name: str, model_params: Dict = None) -> Callable:
    """
    !!!!! 각 알고리즘의 document를 잘 읽어보고 (특히 class imbalance 부분의 옵션)
    weight 조절하는 argument를 잘 주어야지 예상치 못한 버그를 예방할 수 있음.
    """

    if model_params is None:
        model_params = {}

    if model_name == "rf":
        if model_params["is_regressor"]:
            ...
        else:
            return lightgbm.LGBMClassifier(
                #  gbdt, traditional Gradient Boosting Decision Tree.
                #  dart, Dropouts meet Multiple Additive Regression Trees.
                #  goss, Gradient-based One-Side Sampling.
                #  rf, Random Forest.
                # is_unbalance = True,
                # scale_pos_weight = weight,
                **model_params,
            )

    elif model_name == "lgb":
        if model_params["is_regressor"]:
            return lightgbm.LGBMRegressor(
                # is_unbalance = True,
                # scale_pos_weight = weight,
                **model_params
            )
        else:
            return lightgbm.LGBMClassifier(
                # is_unbalance = True,
                # scale_pos_weight = weight,
                **model_params
            )

    # elif model_name == "cb":
    #     return catboost.CatBoostClassifier(
    #         # class_weights = [1, weight],
    #         **model_params,
    #     )

    elif model_name == "xgb":
        if model_params["is_regressor"]:
            return xgb.XGBRegressor(
                # scale_pos_weight = weight,
                **model_params,
            )
        else:
            return xgb.XGBClassifier(
                # scale_pos_weight = weight,
                **model_params,
            )

    elif model_name == "dnn":
        if model_params["is_regressor"]:
            assert False, "Write your elegant code here!"
        else:
            return dnn.DNN_Model(model_params)

    elif model_name == "vision_backbone":
        if model_params["is_regressor"]:
            assert False, "Write your elegant code here!"
        else:
            return ImageNetwork_using_torch_vision_backbone.ImageNetwork(
                model_params, is_multimodal=False
            )

    elif model_name == "Xception":
        if model_params["is_regressor"]:
            assert False, "Write your elegant code here!"
        else:
            return Xception.Xception(model_params, init_weights=True)

    elif model_name == "multimodal":
        if model_params["is_regressor"]:
            assert False, "Write your elegant code here!"
        else:
            param_lstm = model_params.copy()
            param_lstm.pop("fusion")
            param_lstm.pop("image")
            param_lstm.update({**param_lstm["time_series"]})
            param_lstm = DotDict(param_lstm)

            param_img = model_params.copy()
            param_img.pop("fusion")
            param_img.pop("time_series")
            param_img.update({**param_img["image"]})
            param_img = DotDict(param_img)

            lstm_model = lstm.LSTM(param_lstm, is_multimodal=True)
            image_backbone_model = (
                ImageNetwork_using_torch_vision_backbone.ImageNetwork(
                    param_img, is_multimodal=True
                )
            )
            return multimodal_fusion.Fusion(
                model_params, lstm_model, image_backbone_model
            )
        
    elif model_name == "patchtst":
        # FIXME: patchTST 세부구현
        # FIXME: patchTST class parameters 조사하고 init 방식 세팅
        assert model_params["is_regressor"], "This model is only for regression task!"
        return patchTST(model_params)

    else:
        assert 0, "Error in model.load_model.py: no such model name !"


# load scikit-learn multi-output model
def load_multioutput_ML(model_name: str, params: dict):
    base_model = get_estimator(model_name, params)
    # assert params["num_outputs"] > 1, "single output model should call get_estimator()!"

    return MyMultiOutputRegressor(base_model)

    # if "rgrs" in model_name:
    #     return MultiOutputRegressor(base_model)
    # else:
    #     return MultiOutputClassifier(base_model)


def load_chain_ML(model_name: str, params: dict):
    base_model = get_estimator(model_name, params)

    if params["is_regressor"]:
        return MyRegressorChain(base_model)
    else:
        return MyClassifierChain(base_model)


def load_iterative_ML(model_name: str, params: dict):
    base_model = get_estimator(model_name, params)

    return MyIterativeML(base_model)


# load scikit-learn pipeline
def load_pipe(model_name: str, params: dict):
    base_model = get_estimator(model_name, params)

    pipe = make_pipeline(
        StandardScaler(),
        base_model,
    )

    return pipe
