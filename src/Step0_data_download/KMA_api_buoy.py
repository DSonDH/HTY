# -*- coding: utf-8 -*-
"""
Created on Tue Jul  4 16:14:30 2023

@author: jh
"""

'''
기상청 해양기상부이 API조회
30분간격으로 조회
하루에 2000회 조회가능함(제한적임)
해양기상부이 목록은 지도에서 조회가능
https://data.kma.go.kr/data/sea/selectBuoyRltmList.do?pgmNo=52
'''

#라이브러리
import requests
import pandas as pd
import numpy as np
from datetime import datetime,timedelta
import math

#날짜조회
date_set = np.arange(datetime(2023,10,11),datetime(2023,10,12),timedelta(hours=1))
date_range=[i.astype(datetime).strftime('%Y%m%d%H%M') for i in date_set]

#지점번호
ID=22101
name ='덕적도'
service_key='TrZt_XjXSwi2bf141wsICw' 
list_df=[]
for date_num in date_range:
    
    date=date_num
    print(date)
    url=f'https://apihub.kma.go.kr/api/typ01/url/kma_buoy.php?tm={date}&stn={ID}&help=0&authKey={service_key}'
    
    response = requests.get(url)
    content = response.text
    text = content.split('\n')[-3:-2]
    
    df = pd.DataFrame(text)[0].str.split(expand=True)
    col_list = ['시간','지점번호','풍향','풍속','GUST풍속','풍향1','풍속1','GUST풍속1','해면기압','상대습도','기온','온도',
                '최대파고','유의파고','평균파고','파주기','파향']
    try:
        df.columns = col_list        
        col_name =['시간','지점번호','풍속','풍향','유의파고','파주기']
        df = df[col_name]
        list_df.append(df)
    except:
        pass        

df_result = pd.concat(list_df)
df_result['시간']=pd.to_datetime(df_result['시간'])
# df_result.to_csv(f'C:/jh/work/ust21/2023/100.기타/김차장님요청/해양특화/자료수집/해양기상부이/해양기상부이_인천/{ID}_{name}_3.csv',encoding='cp949',index=False)


