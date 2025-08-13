#https://youngwonhan-family.tistory.com/entry/%EC%A0%84%EC%9E%90%EA%B3%B5%EC%8B%9C-Open-API-%ED%99%9C%EC%9A%A96-pandas-%EA%B8%B0%EC%B4%88-%EC%9E%AC%EB%AC%B4%EC%A0%9C%ED%91%9C-json-%EB%8D%B0%EC%9D%B4%ED%84%B0%EB%A5%BC-pandas-DataFrame%EC%9C%BC%EB%A1%9C-%EB%B3%80%ED%99%98
# -*- coding: utf-8 -*-
"""
Created on Fri Jul  7 13:12:10 2023

@author: jh
"""

'''
1시간단위로 구분
댐 목록.xlsx파일에 있음

'''
import requests
from urllib.request import Request, urlopen
import urllib.request
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

year_list=['2021','2022']

service_key= 'ED80A00B-3637-49D0-A366-D69B3A0A4EE6'
ID = 3008611# 5003410 나주댐, 5002201 구천댐, 3008611 대전시,3008690 청주시
name = '대전시(대청조정지댐)'

df_list =[]
for i in year_list:
    
    start_date = i+'01010000'
    end_date = i+'12312359'
    url = f'https://api.hrfco.go.kr/{service_key}/dam/list/1H/{ID}/{start_date}/{end_date}.JSON'
    print(start_date)
    response = requests.get(url)
    data_json = response.json()
    #ecpc:공용량, inf:유입량, sfw:저수량, swl:현재수위, tototf:총방류량
    content = data_json['content']
    
    df = pd.DataFrame(content)
    col_name = ['지점코드','시간','현재수위','유입량','저수량','공용량','총 방류량',' ']
    df.columns = col_name
    df=df[['시간','지점코드','현재수위','유입량','저수량','공용량','총 방류량']]
    #'2022123123'으로 표기되어 있어 '202212312300'으로 표기 하기위함
    for i in range(len(df)):
        df.iloc[i,0]=df.iloc[i,0]+'00'
    df['시간'] = pd.to_datetime(df['시간'])
    df_list.append(df)


df_merge = pd.concat(df_list)
result=df_merge.sort_values('시간')




