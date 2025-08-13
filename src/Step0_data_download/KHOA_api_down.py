# -*- coding: utf-8 -*-
"""
Created on Thu Apr 27 14:33:21 2023

@author: bgkim
"""

'''
관측소 목록조회
(http://www.khoa.go.kr/oceangrid/khoa/takepart/openapi/openApiObsRecentDataInfo.do#)
'''


import getKhoa
from os import listdir
from os.path import join



#---관측소 위치정보, 목록 및 ID정보---#
#station_list =조위관측소,해양관측소,해양관측부이,해양과학기지
basic_key='xNAVVwgQvVuKaZv/VRqZOA=='
#해양관측부이, 조위관측소 조회
a=getKhoa.GetData(key=basic_key,station_type_list=['해양관측부이','조위관측소'])
#조위관측소, 해양관측부이,해양과학기지 조회
st=a.stations

#---조위관측소---#
#조위,기압,풍속/풍향 조회
#station_list = 
df_DT,err=a.downloadApi(start_date='20231011',end_date='20231011',
      station_list=['DT_0001','DT_0024'],data_type_list=['tideObs','tideObsAirPres','tideObsWind']
      ,time_type='H')
df_DT=df_DT.dropna(axis=0)

#---해양관측부이---#
# df,err=a.getData('obsWaveHight',add_query=f'&ObsCode=KG_0025&Date=20130101')
#파고,풍향/풍속,기압
df_TW,err=a.downloadApi(start_date='20231011',end_date='20231011',
                     station_list=['KG_0025'],data_type_list=['obsWaveHight','tidalBuWind','tidalBuAirPres']
                     ,time_type='H')
df_TW = df_TW.dropna(axis=0)


