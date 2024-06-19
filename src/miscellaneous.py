"""
# meteo tsunami 정량적 추출코드
# KMA1이랑 KMA2도 검사해서 하나라도 기준 만족하면 meteo인걸로 판단하자.
if not os.path.exists(f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv"):

    def get_ap_argmax_argmin(df: pd.DataFrame):
        try:
            ap_argmax = np.nanargmax(df.values)
        except ValueError:
            return None, None  # 전부 다 NaN이면 ValueError 발생하여 예외처리

        if ap_argmax == -1:
            return None, None

        ap_tmp = df.iloc[ap_argmax:]
        # ap최소가 ap최대보다 나중에 나오는 경우 찾으려고 함
        ap_min_idx = ap_tmp.index[np.nanargmin(ap_tmp.values)]
        ap_argmin = df.index.get_loc(ap_min_idx)

        ap_diff = df.iloc[ap_argmax] - df.iloc[ap_argmin]

        if ap_diff < 15:
            return None, None
        return ap_argmax, ap_argmin

    def check_and_append_meteo(df_tmp: pd.DataFrame, site_idx: int):
        # 기압 고려
        # 그래프의 아래볼록, 위로볼록 및 최댓값/최솟값이 극대/극소의 왼/오른쪽이냐에 따라
        # argmin 단순하게 쓰면 안되는 경우가 생김
        ap_argmax, ap_argmin = get_ap_argmax_argmin(df_tmp[f"ap-buoyKMA{site_idx}"])

        if ap_argmax is None:
            return False

        # 파고 고려
        # 기압 떨어지고 파고가 올라가는건 늦어도 3시간 이내에는 발생한다고 현우씨가 조언해줌!
        # merged로 처리한 이유는 24window 밖에서 파고가 높아져도 3시간 이내기만하면 기압점프로 인정하겠다는 의미
        wh_tmp = df_merged[f"wh-buoyKMA{site_idx}"].loc[
            df_tmp.index[ap_argmax] : df_tmp.index[ap_argmin] + pd.Timedelta("3h")
        ]
        wh_argmin = np.nanargmin(wh_tmp.values)
        wh_tmp2 = wh_tmp.iloc[wh_argmin:]
        # wh최대가 wh최소보다 나중에 나오는 경우 찾으려고 함
        wh_diff = np.nanmax(wh_tmp2.values) - wh_tmp.iloc[wh_argmin]

        if wh_diff < 100:
            return False

        meteos.append(df_merged.index[i])
        return True

    meteos = []
    for i in range(len(df_merged) - 24):
        df_tmp = df_merged.iloc[i : i + 24]

        check = check_and_append_meteo(df_tmp, 1)

        if check == False:
            check_and_append_meteo(df_tmp, 2)

    df_meteos = pd.DataFrame(data=meteos, columns=["timestamp"])
    df_meteos.to_csv(
        f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv", index=False
    )


    df_meteos = pd.read_csv(
        f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv", index_col="timestamp"
    )


    # 연속된 시간 합치기
    start = None
    end = None
    new_pairs = []
    for time in df_meteos.index:

        if start is None:
            start = time
            continue

        if end is None:
            # 시간 하나만 동떨어져있는 edge case 처리
            if pd.to_datetime(start) + pd.Timedelta("1h") != pd.to_datetime(time):
                end = start
                new_pairs.append((start, end))
                start = None
                end = None
                continue
            
            end = time
            continue

        if pd.to_datetime(end) + pd.Timedelta("1h") == pd.to_datetime(time):
            # continued
            end = time
        else:
            # another pair
            new_pairs.append((start, end))
            start = time
            end = None

    # edge case2: 마지막이 end로 설정되있거나 start로 설정된 두가지 경우가 있음
    if end == df_meteos.index[-1]:
        new_pairs.append((start, end))
    elif start == df_meteos.index[-1]:
        new_pairs.append((start, start))

    # 태풍, 백중사리 기간 빼기
    from data.recorded_dates import get_typhoon_TOHT_times

    typhoon_ = get_typhoon_TOHT_times()
    typhoon_ymd = list(set([f"{e.year}-{e.month:02d}-{e.day:02d}" for e in typhoon_]))

    selected_pairs = []
    for item in new_pairs:
        area = pd.date_range(item[0], item[1], freq="H")
        for tmp in area:
            if f"{tmp.year}-{tmp.month:02d}-{tmp.day:02d}" in typhoon_ymd:
                break
        else:
            selected_pairs.append(item)

    # start drawing!!
    selected_dates = []
    for target_date in selected_pairs:
        times = pd.date_range(target_date[0], target_date[1], freq="H")
        selected_dates.extend(times)

    # 가시화 : ap, wh, residual
    x_values = np.arange(0, 24)
    import matplotlib.pyplot as plt

    if not os.path.exists("results/newMeteo"):
        os.makedirs("results/newMeteo")

    df_merged["residual"] = df_merged["TWH"] - df_merged["predTide"]

    df_merged.loc["2019-09-07 11:00:00":"2019-09-07 21:00:00"]["residual"]  # TODO: nan다 채워졌는지 확인

    for t in selected_dates:
        fig, axes = plt.subplots(3, 1, figsize=(3, 4))

        idx = df_merged.index.get_loc(t)
        y_values_1 = df_merged["ap-buoyKMA1"].values[idx : idx + 24]
        y_values_1_2 = df_merged["ap-buoyKMA2"].values[idx : idx + 24]

        y_values_2 = df_merged["wh-buoyKMA1"].values[idx : idx + 24]
        y_values_2_2 = df_merged["wh-buoyKMA2"].values[idx : idx + 24]

        y_values_3 = df_merged["residual"].values[idx : idx + 24]

        plt.suptitle(f"{cfg.station} {t}")
        # Plot the first subplot
        axes[0].plot(x_values, y_values_1)
        axes[0].plot(x_values, y_values_1_2)
        axes[0].set_title("Atmospheric Pressure")

        # Plot the second subplot
        axes[1].plot(x_values, y_values_2)
        axes[1].plot(x_values, y_values_2_2)
        axes[1].set_title("Wave Height")

        # Plot the third subplot
        axes[2].plot(x_values, y_values_3)
        axes[2].set_title("Residual")

        # Adjust the spacing between subplots
        plt.tight_layout()

        # plt.savefig(f"results/newMeteo/{cfg.station}_{t}.jpg")
        plt.savefig(f"results/newMeteo/{cfg.station}_{t}.jpg")

        plt.close()
"""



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