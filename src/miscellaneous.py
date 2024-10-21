import os
import pandas as pd
import numpy as np
from omegaconf import OmegaConf

# """
# meteo tsunami 정량적 추출코드
# KMA1이랑 KMA2도 검사해서 하나라도 기준 만족하면 meteo인걸로 판단하자.

    # get_meteo_using_code(cfg, df_merged)를 수행한 다음에, 가시화할때 쓴 코드
    # ======== 가시화 밑작업 시작 ========
    # df_meteos = pd.read_csv(
    #     f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv", index_col="timestamp"
    # )

    # # 연속된 시간 합치기
    # start = None
    # end = None
    # new_pairs = []
    # for time in df_meteos.index:

    #     if start is None:
    #         start = time
    #         continue

    #     if end is None:
    #         # 시간 하나만 동떨어져있는 edge case 처리
    #         if pd.to_datetime(start) + pd.Timedelta("1h") != pd.to_datetime(time):
    #             end = start
    #             new_pairs.append((start, end))
    #             start = None
    #             end = None
    #             continue

    #         end = time
    #         continue

    #     if pd.to_datetime(end) + pd.Timedelta("1h") == pd.to_datetime(time):
    #         # continued
    #         end = time
    #     else:
    #         # another pair
    #         new_pairs.append((start, end))
    #         start = time
    #         end = None

    # # edge case2: 마지막이 end로 설정되있거나 start로 설정된 두가지 경우가 있음
    # if end == df_meteos.index[-1]:
    #     new_pairs.append((start, end))
    # elif start == df_meteos.index[-1]:
    #     new_pairs.append((start, start))

    # # 태풍, 백중사리 기간 빼기
    # from data.recorded_dates import get_typhoon_TOHT_times

    # typhoon_ = get_typhoon_TOHT_times()
    # typhoon_ymd = list(set([f"{e.year}-{e.month:02d}-{e.day:02d}" for e in typhoon_]))

    # selected_pairs = []
    # for item in new_pairs:
    #     area = pd.date_range(item[0], item[1], freq="H")
    #     for tmp in area:
    #         if f"{tmp.year}-{tmp.month:02d}-{tmp.day:02d}" in typhoon_ymd:
    #             break
    #     else:
    #         selected_pairs.append(item)

    # # start drawing!!
    # selected_dates = []
    # for target_date in selected_pairs:
    #     times = pd.date_range(target_date[0], target_date[1], freq="H")
    #     selected_dates.extend(times)

    # # 가시화 : ap, wh, residual
    # x_values = np.arange(0, 24)
    # import matplotlib.pyplot as plt

    # if not os.path.exists("results/newMeteo"):
    #     os.makedirs("results/newMeteo")

    # df_merged["residual"] = df_merged["TWH"] - df_merged["predTide"]

    # df_merged.loc["2019-09-07 11:00:00":"2019-09-07 21:00:00"]["residual"]  # TODO: nan다 채워졌는지 확인

    # for t in selected_dates:
    #     fig, axes = plt.subplots(3, 1, figsize=(3, 4))

    #     idx = df_merged.index.get_loc(t)
    #     y_values_1 = df_merged["ap-buoyKMA1"].values[idx : idx + 24]
    #     y_values_1_2 = df_merged["ap-buoyKMA2"].values[idx : idx + 24]

    #     y_values_2 = df_merged["wh-buoyKMA1"].values[idx : idx + 24]
    #     y_values_2_2 = df_merged["wh-buoyKMA2"].values[idx : idx + 24]

    #     y_values_3 = df_merged["residual"].values[idx : idx + 24]

    #     plt.suptitle(f"{cfg.station} {t}")
    #     # Plot the first subplot
    #     axes[0].plot(x_values, y_values_1)
    #     axes[0].plot(x_values, y_values_1_2)
    #     axes[0].set_title("Atmospheric Pressure")

    #     # Plot the second subplot
    #     axes[1].plot(x_values, y_values_2)
    #     axes[1].plot(x_values, y_values_2_2)
    #     axes[1].set_title("Wave Height")

    #     # Plot the third subplot
    #     axes[2].plot(x_values, y_values_3)
    #     axes[2].set_title("Residual")

    #     # Adjust the spacing between subplots
    #     plt.tight_layout()

    #     # plt.savefig(f"results/newMeteo/{cfg.station}_{t}.jpg")
    #     plt.savefig(f"results/newMeteo/{cfg.station}_{t}.jpg")

    #     plt.close()


""" augmentation 하기 전후 시계열 가시화 코드
                for i in range(10):
                    x = self.x[idx + i * 100]
                    y = self.y[idx + i * 100]
                    # visualization of augmentation
                    # magnitude, window변하는 크기, 범위 정하는 로직 다시 보기
                    import matplotlib.pyplot as plt
                    fig, axs = plt.subplots(8, 2, figsize=(12, 24))
                    # GaussianNoise, MagnitudeWarping, WindowWarping
                    x1 = np.arange(self.cfg.seq_len)
                    x2 = np.arange(self.cfg.pred_len)
                    axs[0, 0].plot(x1, x[:, -1])  
                    axs[0, 1].plot(x2, y)

                    # self.transforms[0].sigma = 0.04
                    self.transforms[0].p = 1
                    self.transforms[1].p = 1
                    self.transforms[2].p = 1

                    x_GN, y_GN = self.transforms[0].generate(x.copy(), y.copy())
                    x_MW, y_MW = self.transforms[1].generate(x.copy(), y.copy())
                    x_WW, y_WW = self.transforms[2].generate(x.copy(), y.copy())

                    axs[1, 0].plot(x1, x_GN[:, -1])
                    axs[1, 1].plot(x2, y_GN)

                    axs[2, 0].plot(x1, x_MW[:, -1])
                    axs[2, 1].plot(x2, y_MW)

                    axs[3, 0].plot(x1, x_WW[:, -1])
                    axs[3, 1].plot(x2, y_WW)

                    x_GNMW, y_GNMW = self.transforms[1].generate(x_GN, y_GN)
                    x_GNWW, y_GNWW = self.transforms[2].generate(x_GN, y_GN)
                    x_MWWW, y_MWWW = self.transforms[2].generate(x_MW, y_MW)
                    axs[4, 0].plot(x1, x_GNMW[:, -1])
                    axs[4, 1].plot(x2, y_GNMW)

                    axs[5, 0].plot(x1, x_GNWW[:, -1])
                    axs[5, 1].plot(x2, y_GNWW)

                    axs[6, 0].plot(x1, x_MWWW[:, -1])
                    axs[6, 1].plot(x2, y_MWWW)

                    x_GNMWWW, y_GNMWWW = self.transforms[2].generate(x_GNMW, y_GNMW)
                    axs[7, 0].plot(x1, x_GNMWWW[:, -1])
                    axs[7, 1].plot(x2, y_GNMWWW)
                    plt.tight_layout()
                    plt.savefig(f"results/augmentation_examples/transformed_sample{i}.png")
            """
