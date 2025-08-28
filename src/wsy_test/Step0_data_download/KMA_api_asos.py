# -*- coding: utf-8 -*-
"""
Created on Thu Apr  6 08:45:59 2023

@author: jh
"""

'''
기상청 ASOS API조회
기상청 API 허브는 1시간 간격으로 조회됨
하루에 2000회 조회가능함(제한적임)
ASOS 목록은 지도에서 조회가능
(https://data.kma.go.kr/data/grnd/selectAsosRltmList.do?pgmNo=36)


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

# 조회하고자 하는 날짜 
date_set = np.arange(datetime(2023,10,11),datetime(2023,10,12),timedelta(days=1))
date_range = [i.astype(datetime).strftime('%Y%m%d') for i in date_set]


num =2023
list_df = []


for date in date_range:
    print(date)
    
    start_date = date+'0000'
    end_date = date+'2359'
    #서비스키
    service_key = 'wsbZx5nlQ9SG2ceZ5fPU0g' #6SpYfhh7Ta-qWH4Yew2v4g,  wsbZx5nlQ9SG2ceZ5fPU0g,  TrZt_XjXSwi2bf141wsICw
    #지역번호
    ID = '112'
    #지정시간 
    url = f'https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php?tm1={start_date}&tm2={end_date}&stn={ID}&disp=0&help=0&authKey={service_key}'    
    response = requests.get(url)
    text_ = response.text
    text = text_.split('\n')[4:-2]
    
    a=[i for i in range(0,46)] 
    df = pd.DataFrame(text)[0].str.split(expand=True)
    df.columns = a    
    df = df[[0,1,15,34]] #시간,지점번호,강수,일사
    df.columns=['시간','지점번호','강수','일사']
    df['시간'] = pd.to_datetime(df['시간'])
    list_df.append(df)
df_merge = pd.concat(list_df,ignore_index=True)

