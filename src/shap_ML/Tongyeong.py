import pandas as pd
import csv
import shap
import joblib
import numpy as np

# 관심기간 (태풍, 기압점프, 강수위)
# TODO 관심 기간을 어떻게 입력할 것인지 정해야 함
typhoon = pd.read_csv("...", header=None)  # 태풍 기간 입력된 csv 파일
typhoon = typhoon.iloc[:, :].values.tolist()
meteo = pd.read_csv("...", header=None)  # 기압점프 기간 입력된 csv 파일
meteo = meteo.iloc[:, :].values.tolist()

# Load reproduction data and prediction output
# future 24개 데이터를 고려한 feature 개수 37x 개
# TODO 로드할 파일의 경로와 이름(포맷) 지정해야함
data = pd.read_csv("...")  #

# Load reproduction model
# TODO 로드할 모델의 경로와 이름 지정
model_path = "..."
model = joblib.load(model_path)

period = typhoon + meteo
for start, end in period:
    # 해당 기간 결측값 여부를 status로 표시
    # TODO Reproduction data 와 Prediction output에서 결측값을 빼지 않았다면 어떻게 처리할 것인지 정해야 함
    for future in range(24):
        # ap, wh 등등에서 reproduce에 사용할, lag 7개씩 데이터만 불러와야 함
        data_X = pd.DataFrame()

        # 인천의 경우 reproduce에 사용되는 column은 8x개
        # 장항  9x, 통영 11x개

        # 일반적인 feature (ws, ap, ..., solar) | lag6 -> lag5 -> lag4
        for lag in range(7):
            # 일반적인 feature의 동일한 level의 lagging | ws lag6 -> ap lag6
            for feature in range(14):
                # TODO data의 column 순서 확인, 고려해야함
                data_X = pd.concat(
                    [data_X, data.iloc[:, [future + feature * 31 + lag]]], axis=1
                )

        # residual (lag6 ~ lag1)
        for lag in range(6):
            data_X = pd.concat([data_X, data.iloc[:, [future + 434 + lag]]], axis=1)

        # 태풍 ws0 ~ ap 24
        for feature_T in range(6):
            data_X = pd.concat([data_X, data.iloc[:, [465 + feature_T]]], axis=1)

        # 관심 기간의 시작시간과 종료시간 index 선언
        start_date = None
        end_date = None
        # data_X의 Timestamp 리스트 가져오기
        list_X = data_X.index.tolist()

        for i in data_X.index:
            # 관심기간의 시작 타임스탬프가 data의 인덱스(str)중에 있으면 row 반환
            if start == str(i):
                start_date = list_X.index(i)
                start_date_time = list_X[start_date]
            if end == str(i):
                end_date = list_X.index(i)
                end_date_time = list_X[end_date]
        if start_date is None:
            status = "start matching X"
            continue  # 관심 기간 시작일때가 데이터에 없음
        if end_date is None:
            status = "end matching X"
            continue  # 관심 기간 종료일때가 데이터에 없음

        # SHAP 파일명 만들기위해서 :, - 제거
        start_date_time = str(start_date_time).replace(":", "").replace("-", "")
        end_date_time = str(end_date_time).replace(":", "").replace("-", "")

        # SHAP 뽑아내기 위해 np array로 변환
        data_np = data_X[start_date:end_date].to_numpy()
        explainer = shap.TreeExplainer(model)
        shap_value = explainer(data_X[start_date:end_date])

        # shap_value를 feature별 1차 가공
        # ws1, ap1, wh1, ws2, ap2, wh2, rain1, solar1, rain2, solar2, river, residual, typhoon
        temp_result = np.zeros((len(data_X[start_date:end_date]), 16), dtype=float)

        # shap_value를 feature별 2차 가공
        # TODO 그래서 shap value중 어떤걸 표출할지 결정해야 함
        # 일단은 ws, ap, wh, rain, typhoon
        shap_result = np.zeros((len(data_X[start_date:end_date]), 5), dtype=float)
        for i in range(len(data_X[start_date:end_date])):  # ROWs
            # 각 feature의 평균값
            for feature in range(14):  # lag (ws ~ river)
                temp_result[i, feature] = (
                    shap_value.values[i][feature]
                    + shap_value.values[i][feature + 14]
                    + shap_value.values[i][feature + 28]
                    + shap_value.values[i][feature + 42]
                    + shap_value.values[i][feature + 56]
                    + shap_value.values[i][feature + 70]
                    + shap_value.values[i][feature + 84]
                ) / 7
            temp_result[i, 14] = (
                shap_value.values[i, 98]
                + shap_value.values[i, 99]
                + shap_value.values[i, 100]
                + shap_value.values[i, 101]
                + shap_value.values[i, 102]
                + shap_value.values[i, 103]
            ) / 6  # residual (lag6 ~ lag1)
            temp_result[i, 15] = (
                shap_value.values[i, 104]
                + shap_value.values[i, 105]
                + shap_value.values[i, 106]
                + shap_value.values[i, 107]
                + shap_value.values[i, 108]
                + shap_value.values[i, 109]
            ) / 6  # typhoon (ws lag0 ~ ap lag24)

            # 각 feature의 부이 평균값
            # TODO KHOA값 어떻게?
            shap_result[i, 0] = (temp_result[i, 0] + temp_result[i, 3]) / 2  # ws1+ws2
            shap_result[i, 1] = (
                temp_result[i, 1] + temp_result[i, 4] + temp_result[i, 10]
            ) / 3  # ap1+ap2+ap_KHOA
            shap_result[i, 2] = (
                temp_result[i, 2] + temp_result[i, 5] + temp_result[i, 11]
            ) / 3  # wh1+wh2+wh_KHOA
            shap_result[i, 3] = (
                temp_result[i, 6] + temp_result[i, 8]
            ) / 2  # rain1+rain2
            shap_result[i, 4] = temp_result[i, 15]  # typhoon

        # TODO shap value의 절대값처리와 0,1 scaling 할것인지
        abs_result = abs(shap_result)
        csv_result = (
            abs_result - abs_result.min(axis=1).reshape(len(abs_result), 1)
        ) / (
            abs_result.max(axis=1).reshape(len(abs_result), 1)
            - abs_result.min(axis=1).reshape(len(abs_result), 1)
        )

        # shapvalue를 csv파일로 저장
        with open(
            f".../{start_date_time}_{end_date_time}_Tongyeong_{str(future+1)}.csv",
            "w",
            newline="",
        ) as file:
            c_writer = csv.writer(file)
            c_writer.writerows(csv_result)
