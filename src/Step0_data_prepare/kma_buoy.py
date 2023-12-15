# -*- coding: utf-8 -*-
"""
Created on Tue Jul  4 16:14:30 2023

@author: jh
@modified: cmk
"""

'''
기상청 해양기상부이 API조회
30분간격으로 조회
하루에 2000회 조회가능함(제한적임)
해양기상부이 목록은 지도에서 조회가능
https://data.kma.go.kr/data/sea/selectBuoyRltmList.do?pgmNo=52
덕적도(22101), 외연도(22108), 칠발도(22102), 거제도(22104), 거문도(22103)
'''

#라이브러리
import requests
import pandas as pd
import numpy as np
from datetime import datetime,timedelta
import math
import sys

import psycopg2
from sqlalchemy import create_engine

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

def generate_csv(date, id):
    # try:
        service_key='JXrtTyHMTAC67U8hzGwASA' 
        date_set=[]
        list_df=[]
        for i in range(24):
            date_set.append((datetime(int(date[:4]), int(date[4:6]), int(date[6:8]))+timedelta(hours=1)*i).strftime("%Y%m%d%H%M"))
        for date_num in date_set:
            url=f'https://apihub.kma.go.kr/api/typ01/url/kma_buoy.php?tm={date_num}&stn={id}&help=0&authKey={service_key}'
            response = requests.get(url)
            content = response.text
            text = content.split('\n')[-3:-2]
            # if text[0].startswith("#"):
            #     continue
            #print(text)
            df = pd.DataFrame(text)[0].str.split(expand=True)
            col_list = ['시간','지점번호','풍향','풍속','GUST풍속','풍향1','풍속1','GUST풍속1','해면기압','상대습도','기온','온도',
                    '최대파고','유의파고','평균파고','파주기','파향']
            df.columns = col_list        
            col_name =['시간','풍속','해면기압','유의파고']
            df = df[col_name]
            list_df.append(df)
        
        df_result = pd.concat(list_df)
        
        df_result['시간']=pd.to_datetime(df_result['시간'])
        df_result.rename(columns={'시간':'timestamp'},inplace=True)
        df_result.rename(columns={'풍속':'ws'},inplace=True)
        df_result.rename(columns={'해면기압':'ap'},inplace=True)
        df_result.rename(columns={'유의파고':'wh'},inplace=True)
        df_result['type']='3'
        df_result['site']=id
        df_result=df_result[['timestamp','type','site','ws','ap','wh']]
        #print(df_result)
        #df_result.to_csv(f'kma_BUOY_{date}_{id}.csv')
        #print(df_result)
        df_result['timestamp'] = pd.to_datetime(df_result['timestamp'])
        df_result = df_result.set_index('timestamp')
        df_result=df_result.resample(rule='H').last()
        #print(df_result)
        df_result=df_result.fillna(np.NaN)
        #df_result['type']=df_result['type'].astype('int')
        df_result['ws']=df_result['ws'].astype('float')
        df_result['ap']=df_result['ap'].astype('float')
        df_result['wh']=df_result['wh'].astype('float')
        
        
        df_result['type']=df_result['type'].fillna(3)
        df_result['site']=df_result['site'].fillna(id)
        df_result['ws']=df_result['ws'].interpolate()
        df_result['ap']=df_result['ap'].interpolate()
        df_result['wh']=df_result['wh'].interpolate()
        df_result=df_result.reset_index().rename(columns={"index": "timestamp"})
        df_result['type']='kma_buoy'
        
        df_result.rename(columns={'ws':'ws_kma'},inplace=True)
        df_result.rename(columns={'ap':'ap_kma'},inplace=True)
        df_result.rename(columns={'wh':'wh_kma'},inplace=True)
        print(df_result)
        df_result.to_sql('twh_inputs',dbConnection,if_exists="append",index=False)
        #print(df_result)
        print(df_result)
    # except:
    #     pass
    
if __name__ == '__main__':
    generate_csv(sys.argv[1], sys.argv[2])

