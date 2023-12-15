# -*- coding: utf-8 -*-
"""
Created on Thu Apr  6 08:45:59 2023

@author: jh
@modified: cmk
"""

'''
기상청 ASOS API조회
기상청 API 허브는 1시간 간격으로 조회됨
하루에 2000회 조회가능함(제한적임)
ASOS 목록은 지도에서 조회가능
(https://data.kma.go.kr/data/grnd/selectAsosRltmList.do?pgmNo=36)

강화(201), 인천(112), 부안(243), 정읍(245), 거제(294), 통영(162)
'''


#라이브러리
from urllib.request import urlopen 
from urllib.parse import urlencode, unquote, quote_plus
import urllib 
import requests 
import json 
import pandas as pd 
from datetime import datetime, timedelta
from tqdm import tqdm
import time
import numpy as np
import sys

import psycopg2

from sqlalchemy import create_engine



def generate_csv(start, id):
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

    #서비스키
    service_key = 'wsbZx5nlQ9SG2ceZ5fPU0g' #6SpYfhh7Ta-qWH4Yew2v4g,  wsbZx5nlQ9SG2ceZ5fPU0g,  TrZt_XjXSwi2bf141wsICw

    #지역번호
    #id = '112'

    #시작날짜
    #start = "20231011"

    #종료날짜
    #end = "20231012"

    start_date = datetime(int(start[:4]),int(start[4:6]),int(start[6:8])).strftime("%Y%m%d")+'0000'
    end_date = datetime(int(start[:4]),int(start[4:6]),int(start[6:8])).strftime("%Y%m%d")+'2359'

    url = f'https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php?tm1={start_date}&tm2={end_date}&stn={id}&disp=0&help=0&authKey={service_key}'    
    response = requests.get(url)
    text_ = response.text
    text = text_.split('\n')[4:-2]
    column = text_.split('\n')[2].split()[1:]

    df = pd.DataFrame(text)[0].str.split(expand=True)
    df.columns = column
    print(df)
    df = df.iloc[:,[0,1,15]]
    df['type']='4'
    df.rename(columns={'STN':'site'},inplace=True)
    df['YYMMDDHHMI'] = pd.to_datetime(df['YYMMDDHHMI'])
    df.rename(columns={'YYMMDDHHMI':'timestamp'},inplace=True)
    if id=='112' or id=='245' or id == '162':
        df.rename(columns={'RN':'rain2'},inplace=True)
        df=df[['timestamp','type','site','rain2']]
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
        df=df.resample(rule='H').last()

        df['type']=df['type'].astype('int')
        df['rain2']=df['rain2'].astype('float')

        df['type']=df['type'].interpolate()
        df['site']=df['site'].fillna(id)
        df['rain2']=df['rain2'].interpolate()
        df=df.reset_index().rename(columns={"index": "timestamp"})
        print(df)
    else:
        df.rename(columns={'RN':'rain1'},inplace=True)
        df=df[['timestamp','type','site','rain1']]
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('timestamp')
        df=df.resample(rule='H').last()

        df['type']=df['type'].astype('int')
        df['rain1']=df['rain1'].astype('float')

        df['type']=df['type'].interpolate()
        df['site']=df['site'].fillna(id)
        df['rain1']=df['rain1'].interpolate()
        df=df.reset_index().rename(columns={"index": "timestamp"})
        print(df)
    df.rename(columns={'rain1':'asos_rain1'},inplace=True)
    df.rename(columns={'rain2':'asos_rain2'},inplace=True)
    df['type']='kma_asos'
    df.to_sql('twh_inputs',dbConnection,if_exists="append",index=False)
    
    #print(df)
    
    #출력값: 일시(YYYY-MM-DD HH:MM), STN, RN
    #print(df)

    #df.to_csv(f'kma_ASOS_{start}_{end}_{id}.csv')


if __name__ == '__main__':
    generate_csv(sys.argv[1], sys.argv[2])
