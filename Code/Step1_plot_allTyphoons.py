import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import getKhoa
import folium
import asyncio

from haversine import haversine
from folium import utilities
from pyppeteer import launch

from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def down_obs_api(roi:str, toi:list, foi:list, station_type:str
                 ) -> pd.DataFrame:
    """
    roi : region of interest, site where you want to download.
    toi : time of interest, time when you want to download.
    foi : feature of interest.
    station_type : Korean name of observatory.

    example:
            roi = ['DT_0062']
            toi = ['20210908', '20220908']
            foi = ['tideObsPre', 'tideObs']
            station_type = '조위관측소'
    """
    key = 'BehDhlIyPwKozERUb2BYQ=='
    # key = 'wldhxng34hkddbsgm81lwldhxng34hkddbsgm81l=='
    # ??? key가 바뀌는거같은데 ... 뭐지

    obj = getKhoa.GetData(key=key,
                          station_type_list=[station_type],
                          )

    df_out, err = obj.downloadApi(
        start_date=toi[0],
        end_date=toi[1],
        station_list=[roi],
        data_type_list=foi,
        time_type='min'  # minute inverval.
        )
    
    if len(df_out) == 0:
        return df_out

    if 'tideObsPre' in foi:
        df_out = df_out.rename(columns={'tide_level' : 'tide_level_pred'})

    df_out = df_out.rename(columns={'record_time' : 'time'})
    return df_out


# 만든 지도를 png파일로 캡쳐해서 저장하는 함수
async def map_to_png(save_name:str, map:object) -> None:
    html = map.get_root().render()
    browser = await launch(headless=True)

    page = await browser.newPage()
    with utilities.temp_html_filepath(html) as fname:
        await page.goto('file://{path}'.format(path=fname))

    img_data = await page.screenshot({'path': f'{save_name}',
                                      'fullPage': 'true',})
    await browser.close()
    

def draw_map(save_path:str, lat:np.ndarray, lon:np.ndarray) -> None:
    myMap = folium.Map(location=[36.85, 127.07], 
                       zoom_start=6, 
                       tiles='Stamen Terrain')
    for lat, lon in zip(lat, lon):
        # folium.Marker([lat, lon], icon=folium.Icon(color='red')
        #               ).add_to(myMap)
        folium.Circle([lat, lon], 
                      radius=10_000, fill_color="red", fill_opacity=0.5, 
                      color="black", weight=1
                      ).add_to(myMap)
    # folium.CircleMarker([36.472, 127.00],
    #                     radius=100,
    #                     color='blue',
    #                     filter = 'skyblue'
    #                     ).add_to(myMap)
    
    myMap.save(f'{save_path[:-4]}.html')
    asyncio.run(map_to_png(save_path, myMap))
    

def plot_timeseries(df_merge: pd.DataFrame, 
                    lat:float,
                    lon:float, 
                    typhoon:str, 
                    year:str, 
                    haversine:callable, 
                    save_path:str
                    ) -> None:
    x = df_merge.index
    
    tideH_obs = df_merge['tide_level'].astype(float) / 100 # prediction tide level
    if not 'tide_level_pred' in df_merge.columns:
        print('tide_level_pred feature is not exist!!!')
        return
    tideH_pred = df_merge['tide_level_pred'] / 100  # observed tide level

    # tide height observation outlier 제거
    tideH_obs[(tideH_obs < -50)] = np.nan

    tideH_pred = tideH_pred.astype(float)
    stormWH = tideH_obs - tideH_pred  # storm wave height (해일고)
    
    waveH = df_merge['wave_height'].astype(float)  # 파고
    if 'wind_speed' in df_merge.columns:
        windSpd = df_merge['wind_speed'].astype(float)
    else:
        # 풍속값 없으면 nan으로 채움
        windSpd = waveH.copy()
        windSpd[:] = np.nan
    
    # interpolate latitude and longitude for precise distance measuring
    model_lat = make_pipeline(
        PolynomialFeatures(5),
        Ridge(alpha=1e-3, normalize=True)
        )
    model_lon = make_pipeline(
        PolynomialFeatures(5),
        Ridge(alpha=1e-3, normalize=True)
        )
    
    idx = np.array(range(len(df_merge.index)))
    idx = idx[~df_merge['Lat'].isna()]
    
    idx2 = np.array(range(len(df_merge.index)))
    idx2 = idx2[~df_merge['Lat'].isna()]

    assert sum(idx != idx2) == 0, 'lat lon 결측 불일치'

    model_lat.fit(
        idx[:, np.newaxis], 
        df_merge.iloc[idx]['Lat'].values
        )
    model_lon.fit(
        idx[:, np.newaxis], 
        df_merge.iloc[idx]['Lon'].values
        )

    # generate 할 만큼 시간 뽑기
    time_30min_itv = np.arange(idx.min(), idx.max(), 30)[:, np.newaxis]

    lat_intp = model_lat.predict(time_30min_itv)
    lon_intp = model_lon.predict(time_30min_itv)

    # apply interpolation results
    df_merge.iloc[time_30min_itv.squeeze(), 
                 df_merge.columns.get_loc('Lat')] = lat_intp
    df_merge.iloc[time_30min_itv.squeeze(), 
                 df_merge.columns.get_loc('Lon')] = lon_intp

    # interpolation quality check
    fig, axs = plt.subplots(nrows=2)
    axs[0].scatter(idx, df_merge.iloc[idx]['Lat'].values, 
                label='before', c='k')
    axs[0].plot(time_30min_itv, lat_intp, 
                label='after', c='b')
    axs[0].legend(loc='upper left')

    axs[1].scatter(idx, df_merge.iloc[idx]['Lon'].values, 
                label='before', c='k')
    axs[1].plot(time_30min_itv, lon_intp, 
                label='after', c='b')    
    axs[1].legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(f'{save_path}/{typhoon}_interpolation_latlon_check.jpg', 
                dpi=300)
    plt.close()

    # spherical coordinate distance using lat/lon
    dist = [haversine((lat_tmp, lon_tmp), (lat, lon)) 
            for lat_tmp, lon_tmp in zip(df_merge['Lat'], df_merge['Lon'])]

    # draw typhoon trajectory
    idx = [i for i, item in enumerate(dist) if not np.isnan(item)]
    draw_map(
        f'{save_path}/{typhoon}_trajectory.png',
        df_merge['Lat'][idx].values,
        df_merge['Lon'][idx].values
        )

    # 파고 최고점과 해일고 최고점 시간 차이 찾기 (!! 1분간격임)
    point_waveH_max = np.nanargmax(waveH)

    # CAUTION: 물리적 현상이 예상과 달라서 코드를 다르게 적용해야함
    if np.nanargmax(waveH[np.nanargmin(dist):]) > \
        np.nanargmax(stormWH[np.nanargmin(dist):]):
        delta_waveHeight = point_waveH_max - np.nanargmax(stormWH[:point_waveH_max])
        print(f"\n\n {typhoon}!!!!! first highlight is behind "\
              f"the second highlight !!!\n\n")
    else:
        delta_waveHeight = np.nanargmax(stormWH[point_waveH_max:])
    gap_waveHeight = [delta_waveHeight // 60, delta_waveHeight % 60]

    # 거리 최저점과, 해일고 최고점 시간 차이 찾기 (!! 1분간격임)
    point_dist_min = np.nanargmin(dist)
    stormWH_max = np.nanmax(stormWH[point_dist_min:])
    delta_dist = np.nanargmax(stormWH[point_dist_min:])
    gap_dist = [delta_dist // 60, delta_dist % 60]
        
    # get coordinate of points for highlighting
    highlight1 = point_dist_min + delta_dist, stormWH_max
    highlight2 = point_waveH_max, waveH[point_waveH_max]

    # draw time series
    fig, axs = plt.subplots(nrows=3, sharex=True)
    # xfmt = mdates.DateFormatter('%Y-%M-%D %H:%M')
    # xfmt = mdates.DateFormatter('%Y-%M-%D')

    axs[0].set_title(f'storm-wave height\n'\
                     f'max: {stormWH_max:.2f}(m), '\
                     f'highest time: {gap_dist[0]}h {gap_dist[1]}min')
    axs[0].plot(x, tideH_pred, label='tideObsPre', c='k')  # 예측조위
    axs[0].plot(x, tideH_obs, label='tideObs', c='b')  # 관측조위
    axs[0].plot(x, stormWH, label='storm-wave height', c='r')  # 해일고
    axs[0].plot(x[highlight1[0]], highlight1[1], '*', c='magenta',
                 ms=10, label=None) 
    axs[0].set_ylabel('tide(m)')
    axs[0].legend(loc='lower left')
    axs[0].grid(which='major', linestyle='-', linewidth='0.5', color='gray')
    axs[0].grid(which='minor', linestyle=':', linewidth='0.1', color='black')
    axs[0].minorticks_on()
    

    axs[1].set_title(f'wind speed, wave height\n'\
                     f'max: {np.nanmax(waveH):.2f}(m), '\
                     f'highest time: {gap_waveHeight[0]}h {gap_waveHeight[1]}min')
    axs2 = axs[1].twinx() 
    axs[1].scatter(x, windSpd, label='tidalBuWind', 
                   c='gray', alpha=0.7, zorder=0.1, s=8)  # 풍속
    axs2.scatter(x, waveH, label='obsWaveHeight', 
                 c='b', alpha=1., zorder=2., s=8)  # 파고
    axs2.plot(x[highlight2[0]], highlight2[1], '*', c='lime',
                 ms=10, label=None) 
    axs2.set_ylabel('wave height(m)')
    axs2.legend(loc='upper right')
    axs[1].set_ylabel('wind speed(m/s)')
    axs[1].legend(loc='upper left')
    axs[1].grid(which='major', linestyle='-', linewidth='0.5', color='gray')
    axs[1].grid(which='minor', linestyle=':', linewidth='0.1', color='black')
    axs[1].minorticks_on()


    axs[2].set_title(f'dist. btw. observatory and {typhoon}({year})\n'\
                     f'closest: {np.nanmin(dist):.1f}km, '\
                     f'time : {x[point_dist_min].strftime("%Y-%m-%d %H:%M")}')
    axs[2].scatter(x, dist, label='distance', c='k', s=8)  # 태풍과의 거리
    axs[2].set_xlabel('Time')
    axs[2].set_ylabel('distance(km)')
    axs[2].legend(loc='lower left')
    axs[2].tick_params(axis='both', labelsize=5)
    axs[2].grid(which='major', linestyle='-', linewidth='0.5', color='gray')
    axs[2].grid(which='minor', linestyle=':', linewidth='0.1', color='black')
    axs[2].minorticks_on()

    plt.tight_layout()
    plt.savefig(f'{save_path}/timeSeries_{typhoon}.jpg', dpi=300)
    plt.close()


def spectrum_analysis(df_merge: pd.DataFrame, 
                      lat:float,
                      lon:float, 
                      typhoon:str, 
                      year:str, 
                      haversine:callable, 
                      save_path:str
                      ) -> None:
    
    #TODO: 스펙트럼 분석 하라곤 했는데 .. 아직 안하는 중
    
    x = df_merge.index
    
    y1 = df_merge['tide_level'].astype(float)  # prediction tide level
    if y1.ndim == 2:
        y2 = y1.iloc[:, 1]
        y1 = y1.iloc[:, 0]
    else: # typhoon
        if not 'tide_level_pred' in df_merge.columns:
            print('tide_level_pred feature is not exist!!!')
            return
        y2 = df_merge['tide_level_pred']  # observed tide level

    y3 = y2 - y1  # storm wave height (해일고)

    # spherical coordinate distance using lat/lon
    y4 = [haversine((lat_tmp, lon_tmp), (lat, lon)) 
            for lat_tmp, lon_tmp in zip(df_merge['Lat'], df_merge['Lon'])]


# ================== main ==================
data_path = r'D:\2023\HTY\Data'
typhoon_data_path = r'D:\2023\HTY\Data\typhoon_lat_lon'
save_path = r'D:\2023\HTY\Result'

toi = {  # 상륙 전후 3일로 보는게 좋음
    'BAVI': ['20200825', '20200828'],
    'CHABA': ['20160927', '20161007'],
    'CHAN-HOM': ['20150629', '20150714'],
    'DANAS': ['20131003', '20131010'],
    'HAISHEN': ['20200905', '20200908'],
    'MAYSAK': ['20200901', '20200904'],
    'HINNAMNOR': ['20220903', '20220907'],
    'KONG-REY': ['20180928', '20181008'],
    'LINGLING': ['20190904', '20190909'],
    'MITAG': ['20190929', '20191004'],
    'NAKRI': ['20140729', '20140804'],
    'OMAIS': ['20210821', '20210825'],
    'SOULIK': ['20180815', '20180826'],
    'TAPAH': ['20190921', '20190924']
    }

roi = {'조위관측소': 'DT_0062',  # 마산항 조위관측소
       '해양관측부이': 'KG_0025'}  # 마산항 해양관측부이
main_roi = 'DT_0062'

lat = 35.197  # 마산항
lon = 128.576  # 마산항

foi = {'조위관측소': ['tideObsPre', 'tideObs'],
       '해양관측부이': ['obsWaveHight', 'tidalBuWind']
       }  # 가져올 데이터 코드

observatory_type_list = list(foi.keys())

csvs_typhoon = [item for item in os.listdir(typhoon_data_path) 
                if item.endswith('csv')]

for csv_typhoon in csvs_typhoon:
    typhoon = csv_typhoon.split('.')[0]
    year = toi[typhoon][0][:4]
    print(f'\n\nprocessing {typhoon}({year})!!!')

    if typhoon in ['DANAS', 'CHABA', 'CHAN-HOM', 'NAKRI', 'KONG-REY', 'SOULIK']:
        continue  # 얘네는 관측자료가 없어서 넘김

    if not os.path.exists(f'{data_path}/obs_{main_roi}_{typhoon}.csv'):

        all_dfs = []
        # 이거 한번에 할수도 있을듯 하지만 .. 서버 끊기는 순간들이 있어서 조금씩 받음
        for observatory_type in observatory_type_list:  # []'조위관측소', '해양관측부이', ...]
            for feature in foi[observatory_type]:
                df_tmp = down_obs_api(roi[observatory_type], toi[typhoon], 
                                      [feature], observatory_type
                                      )
                all_dfs.append(df_tmp)

        if sum([len(df) for df in all_dfs]) == 0:
            continue

        # merge for each features
        df_obs = all_dfs[0].set_index('time')
        for i in range(1, len(all_dfs)):
            if len(all_dfs[i]) == 0:
                continue
            df_tmp = all_dfs[i].set_index('time')
            df_obs = pd.concat([df_obs, df_tmp], axis=1)

        df_obs.index = pd.to_datetime(df_obs.index)
        df_obs.to_csv(f'{data_path}/obs_{main_roi}_{typhoon}.csv')
    else:
        df_obs = pd.read_csv(f'{data_path}/obs_{main_roi}_{typhoon}.csv')
        df_obs['time'] = pd.to_datetime(df_obs['time'])
        df_obs = df_obs.set_index('time')

    # process typhoon position informations
    df_typhoon = pd.read_csv(f'{typhoon_data_path}/{csv_typhoon}')
    df_typhoon = df_typhoon.rename(columns={'yymmddhh(UTC)' : 'time'})
    df_typhoon['time'] = pd.to_datetime(df_typhoon['time'], 
                                        format='%y%m%d%H')
    df_typhoon['Lat'] *= 0.1
    df_typhoon['Lon'] *= 0.1
    df_typhoon = df_typhoon.set_index('time')

    # match time range
    boundary_left = max(df_typhoon.index[0], df_obs.index[0])
    boundary_right = min(df_typhoon.index[-1], df_obs.index[-1])
    df_obs_tmp = df_obs[boundary_left : boundary_right]
    df_typhoon_tmp = df_typhoon[boundary_left : boundary_right]

    # merge typhoon and obs with same time interval
    
    df_merge = pd.concat([df_obs_tmp, df_typhoon_tmp], axis=1)

    # add wind from near observatory
    if not 'wind_speed' in df_merge.columns:
        # WARNING !!! 하드코딩 : 부산항신항 조위관측소 자료 받을것임
        df_windSpeed_near = down_obs_api('DT_0056', toi[typhoon], 
                                         ['tideObsWind'], '조위관측소')
        if len(df_windSpeed_near) == 0:
            print("wind speed alternative observations are not exist too !!!\n")

        df_windSpeed_near = df_windSpeed_near.set_index('time')
        df_merge = pd.concat([df_merge, df_windSpeed_near], axis=1)

    # plot time series        
    plot_timeseries(df_merge, lat, lon, typhoon, year, haversine, save_path)
