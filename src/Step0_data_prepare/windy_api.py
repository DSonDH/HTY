# -*- coding: utf-8 -*-
"""
Created on Fri Jun 23 16:33:00 2023

@author: jh
"""

import requests
import pandas as pd
import datetime
import sys

from functools import reduce
import numpy as np
import psycopg2
from sqlalchemy import create_engine
pd.set_option('mode.chained_assignment',  None)
def generate(date):

    user = 'cmk'
    password = 'ust21'
    host_product = '192.168.121.234'
    dbname = 'tWH'
    port='5432'
    table_name = 'twh_inputs'

    new_connection = "dbname={dbname} user={user} host={host} password={password} port={port}".format(dbname=dbname,
                                                                                                    user=user,
                                                                                                    host=host_product,
                                                                                                    password=password,
                                                                                                    port=port) 
    try:
        conn=psycopg2.connect(new_connection)
    except:
        print("connection failed")
    cur = conn.cursor() 
    alchemyEngine = create_engine('postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}'.format(dbname=dbname,
                                        user=user,
                                        host=host_product,
                                        password=password,
                                        port=port,
                                        table_nm = table_name))
    dbConnection=alchemyEngine.connect()

    service_key = 'JXrtTyHMTAC67U8hzGwASA'
    year = datetime.datetime.now().strftime("%Y")

    url=f'https://apihub.kma.go.kr/api/typ01/url/typ_lst.php?YY={year}&disp=0&help=0&authKey={service_key}'
    content = requests.get(url)
    text = content.text.split('\n')[2:-2]
    df = pd.DataFrame(text)[0].str.split(expand=True)
    typhoon_lst = df[1].values.tolist()
    # print(typhoon_lst)
    # print(year)

    # url = 'http://apis.data.go.kr/1360000/TyphoonInfoService/getTyphoonInfo'
    # params ={'serviceKey' : 'K6Oy9S7B%2FiG7nuBzA4vu%2F4RMUHd2mfO86KV1rwRHP25s4VQtNlVsBk8pMY%2Bu1ypU%2BfrpMF4dlYa0cGwPROS6Gw%3D%3D', 'pageNo' : '1', 'numOfRows' : '10', 'dataType' : 'XML', 'fromTmFc' : '20120928', 'toTmFc' : '20120928' }

    tot = pd.DataFrame()

    for i in range(len(typhoon_lst)):    
        wind_num = typhoon_lst[i]
        
        # url = f'https://apihub.kma.go.kr/api/typ01/url/typ_now.php?tm={year}&mode=1&disp=1&help=2&authKey={service_key}'
        
        url = f'https://apihub.kma.go.kr/api/typ01/url/typ_data.php?YY={year}&typ={wind_num}&seq=&mode=3&disp=0&help=0&authKey={service_key}'
        response = requests.get(url)
        content = response.text
        # text = content.split('\n')[2:-2]
        text = content.split('\n')[2:-2]
        # for i in text:
        #     i.split()
        df = pd.DataFrame(text)[0].str.split(expand=True)
        print(df)
        df = df[[0,3,4,6,7,8,11,12]]
        df.columns=['ft', 'seq', 'tmd', 'timestamp', 'lat', 'lon', 'ps', 'ws']
        df['ft']=df['ft'].astype('int')
        df['seq']=df['seq'].astype('int')
        df['tmd']=df['tmd'].astype('int')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['lat']=df['lat'].astype('float')
        df['lon']=df['lon'].astype('float')
        df['ps']=df['ps'].astype('float')
        df['ws']=df['ws'].astype('float')
        tot=pd.concat([tot,df],axis=0)
    tot['type']='typhoon'
    tot.rename(columns={'ps':'typhoon_ap'},inplace=True)
    tot.rename(columns={'ws':'typhoon_ws'},inplace=True)
    tot.rename(columns={'ft':'typhoon_ft'},inplace=True)
    tot.rename(columns={'seq':'typhoon_seq'},inplace=True)
    tot.rename(columns={'tmd':'typhoon_tmd'},inplace=True)
    tot.rename(columns={'lat':'typhoon_lat'},inplace=True)
    tot.rename(columns={'lon':'typhoon_lon'},inplace=True)
    print(tot)

    st=['incheon', 'janghang', 'tongyeong']
    for station in st:
        if station=='incheon':
            _lat,_lon=37.27,126.35
        elif station=='janghang':
            _lat,_lon=36.00,126.41
        elif station=='tongyeong':
            _lat,_lon=34.49, 128.26

        #kma_typhoon_0   =pd.read_sql("select timestamp, lat, lon, ps, ws from kma_typhoon where ft='0' and tmd='0'",pgdb)
        kma_typhoon_0   =tot[(tot['typhoon_ft']==0) & (tot['typhoon_tmd']==0)]
        kma_typhoon_1   =tot[(tot['typhoon_ft']==1) & (tot['typhoon_tmd']==12)]
        kma_typhoon_2   =tot[(tot['typhoon_ft']==1) & (tot['typhoon_tmd']==24)]

        kma_typhoon_0.sort_values('timestamp',inplace=True)
        kma_typhoon_0.drop_duplicates(['timestamp'], inplace=True)
        kma_typhoon_0.columns=['typhoon_ft', 'typhoon_seq', 'typhoon_tmd', 'timestamp', 'typhoon_lat', 'typhoon_lon', 'typhoon_ap', 'typhoon_ws','type']
        kma_typhoon_0['timestamp']=kma_typhoon_0['timestamp']-datetime.timedelta(hours=0)

        kma_typhoon_1.sort_values('timestamp',inplace=True)
        kma_typhoon_1.drop_duplicates(['timestamp'], inplace=True)
        kma_typhoon_1.columns=['typhoon_ft', 'typhoon_seq', 'typhoon_tmd', 'timestamp', 'typhoon_lat', 'typhoon_lon', 'typhoon_ap', 'typhoon_ws','type']
        kma_typhoon_1['timestamp']=kma_typhoon_1['timestamp']-datetime.timedelta(hours=12)

        kma_typhoon_2.sort_values('timestamp',inplace=True)
        kma_typhoon_2.drop_duplicates(['timestamp'], inplace=True)
        kma_typhoon_2.columns=['typhoon_ft', 'typhoon_seq', 'typhoon_tmd', 'timestamp', 'typhoon_lat', 'typhoon_lon', 'typhoon_ap', 'typhoon_ws','type']
        kma_typhoon_2['timestamp']=kma_typhoon_2['timestamp']-datetime.timedelta(hours=24)

        kma_typhoon     =reduce(lambda left, right: pd.merge(left, right, on='timestamp'), [kma_typhoon_0, kma_typhoon_1, kma_typhoon_2])
        kma_typhoon.rename(columns={'typhoon_lat_x':'typhoon_lat_0', 'typhoon_lon_x':'typhoon_lon_0','typhoon_ap_x':'typhoon_ap_0','typhoon_ws_x':'typhoon_ws_0',
                                    'typhoon_lat_y':'typhoon_lat_1', 'typhoon_lon_y':'typhoon_lon_1','typhoon_ap_y':'typhoon_ap_1','typhoon_ws_y':'typhoon_ws_1',
                                    'typhoon_lat':'typhoon_lat_2', 'typhoon_lon':'typhoon_lon_2','typhoon_ap':'typhoon_ap_2','typhoon_ws':'typhoon_ws_2'},inplace=True)
        kma_typhoon=kma_typhoon[['timestamp', 'typhoon_lat_0', 'typhoon_lon_0', 'typhoon_ap_0', 'typhoon_ws_0',
                                'typhoon_lat_1', 'typhoon_lon_1', 'typhoon_ap_1', 'typhoon_ws_1', 
                                'typhoon_lat_2', 'typhoon_lon_2', 'typhoon_ap_2', 'typhoon_ws_2', 'type']]
        kma_typhoon.sort_values('timestamp',inplace=True)
        kma_typhoon =kma_typhoon.set_index('timestamp')
        kma_typhoon =kma_typhoon.resample(rule='H').last()
        kma_typhoon =kma_typhoon.interpolate()

        kma_typhoon['typhoon_ap_0']=(1050-kma_typhoon['typhoon_ap_0'])*(1+np.exp(-(np.sqrt((kma_typhoon['typhoon_lat_0']-_lat)**2+(kma_typhoon['typhoon_lon_0']-_lon)**2))/20)) 
        kma_typhoon['typhoon_ap_1']=(1050-kma_typhoon['typhoon_ap_1'])*(1+np.exp(-(np.sqrt((kma_typhoon['typhoon_lat_1']-_lat)**2+(kma_typhoon['typhoon_lon_1']-_lon)**2))/20)) 
        kma_typhoon['typhoon_ap_2']=(1050-kma_typhoon['typhoon_ap_2'])*(1+np.exp(-(np.sqrt((kma_typhoon['typhoon_lat_2']-_lat)**2+(kma_typhoon['typhoon_lon_2']-_lon)**2))/20)) 
        kma_typhoon['typhoon_ws_0']=kma_typhoon['typhoon_ws_0']*(1+np.exp(-(np.sqrt((kma_typhoon['typhoon_lat_0']-_lat)**2+(kma_typhoon['typhoon_lon_0']-_lon)**2))/20)) 
        kma_typhoon['typhoon_ws_1']=kma_typhoon['typhoon_ws_1']*(1+np.exp(-(np.sqrt((kma_typhoon['typhoon_lat_1']-_lat)**2+(kma_typhoon['typhoon_lon_1']-_lon)**2))/20)) 
        kma_typhoon['typhoon_ws_2']=kma_typhoon['typhoon_ws_2']*(1+np.exp(-(np.sqrt((kma_typhoon['typhoon_lat_2']-_lat)**2+(kma_typhoon['typhoon_lon_2']-_lon)**2))/20)) 
        #print(np.sqrt((kma_typhoon['typhoon_lat_0']-_lat)**2+(kma_typhoon['typhoon_lon_0']-_lon)**2))

        kma_typhoon=kma_typhoon.reset_index().rename(columns={"index": "timestamp"})

        now_year = datetime.datetime.now().strftime("%Y")
        #print(kma_typhoon.iloc[0].values.tolist()[0])
        if str(kma_typhoon.iloc[0].values.tolist()[0])!=f'{now_year}-01-01 00:00:00':
            temp_df = pd.DataFrame({'timestamp':[f'{now_year}-01-01 00:00:00']})
            temp_df['timestamp']=pd.to_datetime(temp_df['timestamp'])
            kma_typhoon =pd.concat([kma_typhoon,temp_df],axis=0,ignore_index=True)
        if str(kma_typhoon.iloc[-1].values.tolist()[0])!=f'{now_year}-12-31 23:00:00':
            temp_df = pd.DataFrame({'timestamp':[f'{now_year}-12-31 23:00:00']})
            temp_df['timestamp']=pd.to_datetime(temp_df['timestamp'])
            kma_typhoon =pd.concat([kma_typhoon,temp_df],axis=0,ignore_index=True)
        kma_typhoon.sort_values('timestamp',inplace=True)
        kma_typhoon =kma_typhoon.set_index('timestamp')
        kma_typhoon =kma_typhoon.resample(rule='H').last()
        kma_typhoon['type']='typhoon'
        kma_typhoon['station']=station
        kma_typhoon=kma_typhoon.reset_index().rename(columns={"index": "timestamp"})
        kma_typhoon=kma_typhoon[['timestamp', 'typhoon_ap_0', 'typhoon_ap_1', 'typhoon_ap_2', 'typhoon_ws_0', 'typhoon_ws_1', 'typhoon_ws_2', 'station', 'type']]
        kma_typhoon.rename(columns={'typhoon_ap_1':'typhoon_ap_12', 'typhoon_ap_2':'typhoon_ap_24', 'typhoon_ws_1':'typhoon_ws_12', 'typhoon_ws_2':'typhoon_ws_24'},inplace=True)
        #print(kma_typhoon)

        kma_typhoon['timestamp']=kma_typhoon['timestamp'].astype('str')
        kma_typhoon['timestamp']=kma_typhoon['timestamp'].str.replace("-","")
        #print(kma_typhoon)
        target=pd.DataFrame()
        target=kma_typhoon[(kma_typhoon['timestamp'].str.startswith(date))]
        print(target)

        target.to_sql('twh_inputs',dbConnection,if_exists="append",index=False)
    

if __name__ == "__main__":
    generate(sys.argv[1])