import requests
import pandas as pd
import json
import sys
import numpy as np

import psycopg2
from sqlalchemy import create_engine

user = 'cmk'
password = 'ust21'
host_product = '192.168.121.234'
dbname = 'tWH'
port='5432'
table_name1 = 'twh_inputs'

new_connection1 = "dbname={dbname} user={user} host={host} password={password} port={port}".format(dbname=dbname,
                                                                                                  user=user,
                                                                                                  host=host_product,
                                                                                                  password=password,
                                                                                                  port=port) 
try:
    conn1=psycopg2.connect(new_connection1)
except:
    print("connection failed")
cur1 = conn1.cursor() 
alchemyEngine1 = create_engine('postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}'.format(dbname=dbname,
                                    user=user,
                                    host=host_product,
                                    password=password,
                                    port=port,
                                    table_nm = table_name1))
dbConnection1=alchemyEngine1.connect()

table_name2 = 'twh_inputs'

new_connection2 = "dbname={dbname} user={user} host={host} password={password} port={port}".format(dbname=dbname,
                                                                                                  user=user,
                                                                                                  host=host_product,
                                                                                                  password=password,
                                                                                                  port=port) 
try:
    conn2=psycopg2.connect(new_connection2)
except:
    print("connection failed")
cur2 = conn2.cursor() 
alchemyEngine2 = create_engine('postgresql+psycopg2://{user}:{password}@{host}:{port}/{dbname}'.format(dbname=dbname,
                                    user=user,
                                    host=host_product,
                                    password=password,
                                    port=port,
                                    table_nm = table_name2))
dbConnection2=alchemyEngine2.connect()

def generate_csv(date):
    service_key='xNAVVwgQvVuKaZv/VRqZOA==' # 기존
    #service_key='wldhxng34hkddbsgm81lwldhxng34hkddbsgm81l==' # 샘플
    service_key2='yn27qEyxKmWdl1zO7rt5eA==' # 새로만든것
    #date = '20201101'
    '''
    조사원 조위관측소
    인천 DT_0001 >> tideObs
    장항 DT_0024 >> tideObs
    통영 DT_0014 >> tideObs
    조사원 해양관측부이
    통영 KG_0025 >> tidalBuWind, tidalBuAirPres, obsWaveHight
    '''

    # obsWaveHight
    url = f'http://www.khoa.go.kr/api/oceangrid/obsWaveHight/search.do?ServiceKey={service_key}&ObsCode=KG_0025&Date={date}&ResultType=json'
    response = requests.get(url)
    content = json.loads(response.text)
    try:
        oWH = pd.DataFrame(content['result']['data'])
        drop_index = []
        for i in range(len(oWH)):
            if(oWH['record_time'].iloc[i][-2:]!='00'):
                drop_index.append(i)
            oWH['record_time'].iloc[i] = oWH['record_time'].iloc[i]+':00'
        oWH.drop(drop_index,inplace=True)
        oWH.rename(columns = {'record_time' : 'timestamp'}, inplace = True)
        oWH.rename(columns = {'wave_height' : 'wh_khoa'}, inplace = True)
        oWH['type']='2'
        oWH['site']='KG_0025'
        oWH=oWH[['timestamp','type','site','wh_khoa']]
        
        oWH['timestamp'] = pd.to_datetime(oWH['timestamp'])
        oWH = oWH.set_index('timestamp')
        oWH=oWH.resample(rule='H').last()
        
        oWH['type']=oWH['type'].astype('int')
        oWH['wh_khoa']=oWH['wh_khoa'].astype('float')
        oWH['type']=oWH['type'].interpolate()
        oWH['site']=oWH['site'].fillna('KG_0025')
        oWH['wh_khoa']=oWH['wh_khoa'].interpolate()
        oWH=oWH.reset_index().rename(columns={"index": "timestamp"})
        oWH['ap_khoa']=np.NaN
        oWH['ws_khoa']=np.NaN
        print(oWH)
        oWH['type']="khoa_buoy"
        oWH.to_sql('twh_inputs',dbConnection2,if_exists="append",index=False)
        #print(oWH)
    except:
        pass

    url = f'http://www.khoa.go.kr/api/oceangrid/tidalBuWind/search.do?ServiceKey={service_key}&ObsCode=KG_0025&Date={date}&ResultType=json'
    response = requests.get(url)
    content = json.loads(response.text)
    try:
        tWS = pd.DataFrame(content['result']['data'])
        drop_index = []
        for i in range(len(tWS)):
            if(tWS['record_time'].iloc[i][-5:-3]!='00'):
                drop_index.append(i)
        tWS.drop('wind_dir',axis=1,inplace=True)
        tWS.drop(drop_index,inplace=True)
        tWS.rename(columns = {'record_time' : 'timestamp'}, inplace = True)
        tWS.rename(columns = {'wind_speed' : 'ws_khoa'}, inplace = True)
        tWS['type']='2'
        tWS['site']='KG_0025'
        tWS=tWS[['timestamp','type','site','ws_khoa']]

        tWS['timestamp'] = pd.to_datetime(tWS['timestamp'])
        tWS = tWS.set_index('timestamp')
        tWS=tWS.resample(rule='H').last()

        tWS['type']=tWS['type'].astype('int')
        tWS['ws_khoa']=tWS['ws_khoa'].astype('float')

        tWS['type']=tWS['type'].interpolate()
        tWS['site']=tWS['site'].fillna('KG_0025')
        tWS['ws_khoa']=tWS['ws_khoa'].interpolate()
        tWS=tWS.reset_index().rename(columns={"index": "timestamp"})
        tWS['ap_khoa']=np.NaN
        tWS['wh_khoa']=np.NaN
        tWS['type']="khoa_buoy"
        tWS.to_sql('twh_inputs',dbConnection2,if_exists="append",index=False)
        print(tWS)
    except:
        pass

    url = f'http://www.khoa.go.kr/api/oceangrid/tidalBuAirPres/search.do?ServiceKey={service_key}&ObsCode=KG_0025&Date={date}&ResultType=json'
    response = requests.get(url)
    content = json.loads(response.text)
    try:
        tAP = pd.DataFrame(content['result']['data'])
        drop_index = []
        for i in range(len(tAP)):
            if(tAP['record_time'].iloc[i][-5:-3]!='00'):
                drop_index.append(i)
        tAP.drop(drop_index,inplace=True)
        tAP.rename(columns = {'record_time' : 'timestamp'}, inplace = True)
        tAP.rename(columns = {'air_pres' : 'ap_khoa'}, inplace = True)
        tAP['type']='2'
        tAP['site']='KG_0025'
        tAP=tAP[['timestamp','type','site','ap_khoa']]

        tAP['timestamp'] = pd.to_datetime(tAP['timestamp'])
        tAP = tAP.set_index('timestamp')
        tAP=tAP.resample(rule='H').last()

        tAP['type']=tAP['type'].astype('int')
        tAP['ap_khoa']=tAP['ap_khoa'].astype('float')

        tAP['type']=tAP['type'].interpolate()
        tAP['site']=tAP['site'].fillna('KG_0025')
        tAP['ap_khoa']=tAP['ap_khoa'].interpolate()
        tAP=tAP.reset_index().rename(columns={"index": "timestamp"})
        tAP['ws_khoa']=np.NaN
        tAP['wh_khoa']=np.NaN
        tAP['type']="khoa_buoy"
        print(tAP)

        tAP.to_sql('twh_inputs',dbConnection2,if_exists="append",index=False)
    except:
        pass

    obsCode = ['DT_0001', 'DT_0014', 'DT_0024']

    for code in obsCode:
        url = f'http://www.khoa.go.kr/api/oceangrid/tideObs/search.do?ServiceKey={service_key2}&ObsCode={code}&Date={date}&ResultType=json'
        response = requests.get(url)
        content = json.loads(response.text)
        try:
            tide = pd.DataFrame(content['result']['data'])
            drop_index = []
            for i in range(len(tide)):
                if(tide['record_time'].iloc[i][-5:-3]!='00'):
                    drop_index.append(i)
            tide.drop(drop_index,inplace=True)
            tide.rename(columns = {'record_time' : 'timestamp'}, inplace = True)
            tide.rename(columns = {'tide_level' : 'tide_khoa'}, inplace = True)
            tide['type']='1'
            tide['site']=code
            tide=tide[['timestamp','type','site','tide_khoa']]

            tide['timestamp'] = pd.to_datetime(tide['timestamp'])
            tide = tide.set_index('timestamp')
            tide=tide.resample(rule='H').last()

            tide['type']=tide['type'].astype('int')
            tide['tide_khoa']=tide['tide_khoa'].astype('float')

            tide['type']=tide['type'].interpolate()
            tide['site']=tide['site'].fillna(code)
            tide['tide_khoa']=tide['tide_khoa'].interpolate()
            tide=tide.reset_index().rename(columns={"index": "timestamp"})
            tide['tide_khoa_astro']=np.NaN
            tide['type']="khoa_tide"
            tide.to_sql('twh_inputs',dbConnection1,if_exists="append",index=False)
            print(tide)
        except:
            pass

    for code in obsCode:
        url = f'http://www.khoa.go.kr/api/oceangrid/tideObsPre/search.do?ServiceKey={service_key2}&ObsCode={code}&Date={date}&ResultType=json'
        response_pre = requests.get(url)
        content_pre = json.loads(response_pre.text)
        try:
            tide_pre = pd.DataFrame(content_pre['result']['data'])
            drop_index_pre = []
            for i in range(len(tide_pre)):
                if(tide_pre['record_time'].iloc[i][-5:-3]!='00'):
                    drop_index_pre.append(i)
            tide_pre.drop(drop_index_pre,inplace=True)
            tide_pre.rename(columns = {'record_time' : 'timestamp'}, inplace = True)
            tide_pre.rename(columns = {'tide_level' : 'tide_khoa_astro'}, inplace = True)
            tide_pre['type']='1'
            tide_pre['site']=code
            tide_pre=tide_pre[['timestamp','type','site','tide_khoa_astro']]

            tide_pre['timestamp'] = pd.to_datetime(tide_pre['timestamp'])
            tide_pre = tide_pre.set_index('timestamp')
            tide_pre=tide_pre.resample(rule='H').last()

            tide_pre['type']=tide_pre['type'].astype('int')
            tide_pre['tide_khoa_astro']=tide_pre['tide_khoa_astro'].astype('float')

            tide_pre['type']=tide_pre['type'].interpolate()
            tide_pre['site']=tide_pre['site'].fillna(code)
            tide_pre['tide_khoa_astro']=tide_pre['tide_khoa_astro'].interpolate()
            tide_pre=tide_pre.reset_index().rename(columns={"index": "timestamp"})
            tide_pre['tide_khoa']=np.NaN
            print(tide_pre)
            tide_pre['type']="khoa_tide"
            tide_pre.to_sql('twh_inputs',dbConnection1,if_exists="append",index=False)
        except:
            pass

if __name__ == '__main__':
    generate_csv(sys.argv[1])
