import getKhoa
import pandas as pd

#own_key='xNAVVwgQvVuKaZv/VRqZOA=='
key='BehDhlIyPwKozERUb2BYQ=='
# key = 'wldhxng34hkddbsgm81lwldhxng34hkddbsgm81l=='  # 조위관측소 api

# df, status_code 하니깐 안되네 ?? ...
# 조위관측소 자료 다운로드
obj = getKhoa.GetData(key=key,
                    station_type_list=['조위관측소'],
                    # ['조위관측소', '해양관측소', '해양관측부이', 
                    #                  '해양과학기지', '해양기상부이', '등표기상관측', 
                    #                  '파고부이']
                    )

stations = obj.stations

#힌남노 : 22년 9월 6일에 한반도 상륙
# remaining query : 16678/20000
# DT_0062 tideObsPre 20190203 (1440, 2)
# remaining query : 13821/20000
# DT_0062 tideObs 20201014 (1440, 2)
# remaining query : 11921/20000
# DT_0062 tideObs 20200508 (1440, 2)
# remaining query : 11156/20000
# DT_0062 tideObs 20210130 (1440, 2)

df_out, err = obj.downloadApi(
                            #   start_date='20140729',
                              start_date='20210908',
                              end_date='20220908',
                              station_list=['DT_0062'],
                              data_type_list=['tideObs'],  # 'tideObsPre', 'tideObs'
                              time_type='min' 
                              )
print(df_out)
save_pth = 'D:/2023/HTY/Data'
df_out.to_csv(f'{save_pth}/DT_0062_manyYears_tideObs2.csv', index=False)


"""
    'tideObs':'조위관측소 실측조위'
    'tideObsPre':'조위관측소 예측 조위'
    'tideCurPre':'조위관측소 실측&예측 조위'
    'tideObsPreTab':'조석예보'
    'tideObsHar':'조위관측소 조화상수'
    'tideBedPre':'tideBED 예측조위'
    'tideShortLong':'비실시간 장단기 조위'
    #파고
    'obsWaveHight':'파고관측망(해양관측소, 종합해양과학기지, 해양관측부이) 실측파고'
    #조류
    'tidalBu':'해양관측부이 실측조류'
    'fcTidalCurrent':'조류예보'
    'tidalPreTab':'조류예보 최강 창낙조 및 전류'
    #해수유동
    'tideHfRadar':'해수유동 관측소 실측 유향 유속'
    'romsTemp':'황동중국해(모델)예측 유향 유속(Roms)'
    'KIOPS':'통합정보(모델) 예측 유향 유속'
    'tidalCurrentArea':'수치조류도 예측 유향 유속/면단위 수치조류도 예측 유향유속(geojson)'
    'tidalCurrentPoint':'수치조류도 지점별 최강창낙조'
    #수온
    'tideObsTemp':'조위관측소 실측수온'
    'tidalBuTemp':'해양관측부이 실측수온'
    'tideObsSalt':'조위관측소 실측염분'
    'tideObsAirTemp':'조위관측소 실측 기온'
    'tidalBuAirTemp':'해양관측부이 실측 기온'
    'tideObsAirPres':'조위관측소 실측 기압'
    'tidalBuAirPres	':'해양관측부이 실측 기압'
    #풍향/풍속
    'tideObsWind':'조위관측소 실측 풍향/풍속'
    'tidalBuWind':'해양관측부이 실측 풍향/풍속'
    #해무
    'seafog':'해무관측소 실측 해무'
"""