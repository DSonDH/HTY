import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from haversine import haversine

data_path = r'D:\2023\HTY\Data'
save_path = r'D:\2023\HTY\Result'

df_obs = pd.read_csv(f'{data_path}/DT_0062_small.csv')
df_obs['record_time'] = pd.to_datetime(df_obs['record_time'])
df_obs = df_obs.rename(columns={'record_time' : 'time'})
df_obs = df_obs.set_index('time')

df_typhoon = pd.read_csv(f'{data_path}/hinnamnor.csv', sep='\t')
df_typhoon = df_typhoon.rename(columns={'yymmddhh(UTC)' : 'time'})
df_typhoon['time'] = pd.to_datetime(df_typhoon['time'], format='%y%m%d%H')
df_typhoon['Lat'] *= 0.1
df_typhoon['Lon'] *= 0.1
df_typhoon = df_typhoon.set_index('time')
# match time range
df_typhoon_tmp = df_typhoon[df_typhoon.index > '20220905']
df_typhoon_tmp = df_typhoon_tmp[df_typhoon_tmp.index < '20220908']

# merge typhoon and obs with same time interval
df_merge = pd.concat([df_obs, df_typhoon_tmp], axis=1)

# calculate values of interest
lat = 35.197
lon = 128.576

x = df_merge.index
y1 = df_merge['tide_level']
y2 = df_merge['tide_level.1']
y3 = y1 - y2

y4 = [haversine((lat_tmp, lon_tmp), (lat, lon)) 
        for lat_tmp, lon_tmp in zip(df_merge['Lat'], df_merge['Lon'])]

# draw time series
fig, axs = plt.subplots(nrows=2, sharex=True)
# xfmt = mdates.DateFormatter('%Y-%M-%D %H:%M')
# xfmt = mdates.DateFormatter('%Y-%M-%D')

axs[0].set_title('storm-wave height')
axs[0].plot(x, y1, label='tideObsPre', c='k')
axs[0].plot(x, y2, label='tideObs', c='b')
axs[0].plot(x, y3, label='storm-wave height', c='r')
axs[0].set_ylabel('tide(cm)')
axs[0].legend(loc='lower right')
# axs[0].tick_params(axis='both', labelsize=5)
# axs[0].set_xticklabels(axs[0].get_xticklabels(), rotation=10)
# axs[0].xaxis.set_major_formatter(xfmt)
axs[0].grid(which='major', linestyle='-', linewidth='0.5', color='gray')
axs[0].grid(which='minor', linestyle=':', linewidth='0.1', color='black')
axs[0].minorticks_on()

axs[1].set_title('dist. BTW. observatory and typhoon')
axs[1].scatter(x, y4, label='distance', c='k')
axs[1].set_xlabel('Time')
axs[1].set_ylabel('distance(km)')
axs[1].legend(loc='lower right')
axs[1].tick_params(axis='both', labelsize=5)
# axs[1].set_xticklabels(axs[1].get_xticklabels(), rotation=10)
# axs[1].xaxis.set_major_formatter(xfmt)
axs[1].grid(which='major', linestyle='-', linewidth='0.5', color='gray')
axs[1].grid(which='minor', linestyle=':', linewidth='0.1', color='black')
axs[1].minorticks_on()

plt.tight_layout()
plt.savefig(f'{save_path}/timeSeriesVisualization.jpg', dpi=300)
plt.close()