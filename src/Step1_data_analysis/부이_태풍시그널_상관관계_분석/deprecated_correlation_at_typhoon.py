# 태풍 시그널 값 구하기
"""
조차 - 최대
풍속 - 최대
파고 - 최대
기압 - 최소
해당 값을 구해서 조차를 기준으로 요소별 상관관계를 구하는 코드
"""

#%%
import os
import pandas as pd
import re
from time import sleep

TYPHOON_TIMES = {  # 상륙 전후 3일로 보는게 좋음
    "KHANUN": ["20230809","20230811"],
    "HINNAMNOR": ["20220903", "20220907"],
    "OMAIS": ["20210821", "20210825"],
    "HAISHEN": ["20200905", "20200908"],
    "MAYSAK": ["20200901", "20200904"],
    "BAVI": ["20200825", "20200828"],
    "MITAG": ["20190929", "20191004"],
    "TAPAH": ["20190921", "20190924"],
    "LINGLING": ["20190904", "20190909"],
    "DANAS2": ["20190716","20190720"],
    "KONG-REY": ["20180928", "20181008"],
    "SOULIK": ["20180815", "20180826"],
    "CHABA": ["20160927", "20161007"],
    "CHAN-HOM": ["20150629", "20150714"],
    "NAKRI": ["20140729", "20140804"],
    "DANAS1": ["20131003", "20131010"]
}

# 태풍 이름만 추출하여 리스트로 변환
typhoon_names = list(TYPHOON_TIMES.keys())



# obs_path에 조위파일과 부이파일을 모아놓을것
obs_path = r'D:\업무정리\인수인계\2024특화해양\산출물'
# 통계 저장할 곳
save_path = r"D:\업무정리\인수인계\2024특화해양\산출물\조위관측소-부이 간 태풍시그널 상관관계"


#%% 최대 조차
''' 
잔차계산법: df_raw['조위']-df_raw['예측조위']
'''

# =============================================================================
# 관측소 설정
# =============================================================================
agency = '조사원'  # 관측소 담당 기관
st_type = '조위관측소'  # 관측소 유형
col_time = '시간'  # 시간 열 이름
col_var = '조차'  # 관측 인자

# =============================================================================
# 통계 계산
# =============================================================================
# 디렉토리 내 모든 CSV 파일 목록 가져오기
files_all = os.listdir(obs_path)
csv_files_ori = [file for file in files_all if file.endswith('.csv')]

# '마산'이 포함된 파일만 선택
csv_files = [f for f in csv_files_ori if '마산' in f]

# 결과를 저장할 DataFrame 초기화
results = pd.DataFrame(columns=["관측소명", "관측소유형", "관측인자"] + list(TYPHOON_TIMES.keys()))

# 각 관측소 데이터를 처리
for obs_name in csv_files:
    obs_name_path = os.path.join(obs_path, obs_name)  # 파일 경로 생성

    # CSV 파일 읽기
    df_raw = pd.read_csv(obs_name_path, encoding='cp949', low_memory=False)
    df_raw[col_time] = pd.to_datetime(df_raw[col_time])  # 시간 열을 datetime 형식으로 변환

    # 파일 이름에서 정보 추출을 위한 정규식 패턴
    pattern = r'\[(.*?)\] (.*?)_(.*?)\((.*?)\)_통합_(\d{4})_(\d{4})\.csv'
    match = re.match(pattern, obs_name)

    # 정규식 매칭 결과 처리
    if match:
        agency = match.group(1)
        st_kr = match.group(2)
        st_type = match.group(3)
        st_code = match.group(4)

    # 태풍별 최대 잔차를 저장할 딕셔너리 초기화
    max_residuals = {
        "관측소명": st_kr,
        "관측소유형": st_type,
        "관측인자": col_var
    }

    # 태풍 기간별 최대 잔차 계산
    for typhoon, period in TYPHOON_TIMES.items():
        start_date = pd.to_datetime(period[0])  # 시작 날짜
        end_date = pd.to_datetime(period[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)  # 종료 날짜

        # 태풍 기간 데이터 필터링
        df_period = df_raw[(df_raw[col_time] >= start_date) & (df_raw[col_time] <= end_date)].copy()

        if not df_period.empty:
            # 1시간 단위로 리샘플링 후 평균 계산
            df_period[col_time] = pd.to_datetime(df_period[col_time])
            df_period.set_index(col_time, inplace=True)
            df_hourly = df_period.resample('H', label='right', closed='right').mean()
            df_hourly.reset_index(inplace=True)

            # 잔차 계산 및 최대값 추출
            df_hourly['잔차'] = df_hourly['조위'] - df_hourly['예측조위']
            max_residual = df_hourly['잔차'].max()
        else:
            max_residual = None  # 데이터가 없는 경우

        # 태풍별 최대 잔차 저장
        max_residuals[typhoon] = max_residual

    # 결과를 DataFrame으로 변환하여 추가
    max_residuals_df = pd.DataFrame([max_residuals])
    results = pd.concat([results, max_residuals_df], ignore_index=True)

# 결과 DataFrame을 CSV 파일로 저장
# results.to_csv(os.path.join(save_path, f'[태풍시그널] 최대_조차-{st_type}.csv'), index=False, encoding='cp949')

print("처리가 완료되었으며 결과가 저장되었습니다.")

sleep(1)



#%% 최대 풍속 - 부이

# =============================================================================
# 관측소 설정
# =============================================================================
#  관심 변수 설정
col_time = '시간'
col_var = '풍속'

# =============================================================================
# 통계 계산
# =============================================================================
# 디렉토리 내 모든 파일 목록 가져오기
files_all = os.listdir(obs_path)
csv_files_ori = [file for file in files_all if file.endswith('.csv')]

# 파일명에 '부이'가 포함된 파일 필터링
csv_files = [f for f in csv_files_ori if '부이' in f]

# 결과를 저장할 DataFrame 생성
results = pd.DataFrame(columns=["관측소명", "관측소유형", "관측인자"] + list(TYPHOON_TIMES.keys()))

# 각 CSV 파일 처리
for obs_name in csv_files:
    # 파일 경로 생성
    obs_name_path = os.path.join(obs_path, obs_name)
    
    # CSV 파일 로드
    df_raw = pd.read_csv(obs_name_path, encoding='cp949', low_memory=False)
    df_raw[col_time] = pd.to_datetime(df_raw[col_time], errors='coerce')  # 시간 열을 datetime으로 변환

    # 파일명에서 정보 추출을 위한 정규식 패턴
    pattern = r'\[(.*?)\] (.*?)_(.*?)\((.*?)\)_통합_(\d{4})_(\d{4})\.csv'
    
    # 파일명에서 관측소 정보 추출
    match = re.match(pattern, obs_name)
    if match:
        agency = match.group(1)      # 기관명
        st_kr = match.group(2)       # 관측소명
        st_type = match.group(3)     # 관측소 유형
        st_code = match.group(4)     # 관측소 코드

    # 각 태풍 기간별 최대값 저장을 위한 딕셔너리 초기화
    max_residuals = {
        "관측소명": st_kr,
        "관측소유형": st_type,
        "관측인자": col_var
    }
    
    # 태풍별 데이터 처리
    for typhoon, period in TYPHOON_TIMES.items():
        start_date = pd.to_datetime(period[0])  # 태풍 시작일
        end_date = pd.to_datetime(period[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)  # 태풍 종료일
        
        # 태풍 기간 데이터 필터링
        df_period = df_raw[(df_raw[col_time] >= start_date) & (df_raw[col_time] <= end_date)].copy()
        
        if not df_period.empty:
            # 시간 열을 인덱스로 설정
            df_period.set_index(col_time, inplace=True)
            
            # 1시간 단위로 리샘플링하여 평균 계산
            df_hourly = df_period.resample('h', label='right', closed='right').mean()

            # 관심 변수(col_var)가 존재하면 최대값 계산
            if not df_hourly.empty and col_var in df_hourly.columns:
                max_residual = df_hourly[col_var].max()
            else:
                max_residual = None
        else:
            max_residual = None
        
        # 태풍별 최대 풍속 값 저장
        max_residuals[typhoon] = max_residual
    
    # max_residuals 딕셔너리를 DataFrame으로 변환하여 결과에 추가
    max_residuals_df = pd.DataFrame([max_residuals])
    results = pd.concat([results, max_residuals_df], ignore_index=True)

# 결과 DataFrame을 CSV 파일로 저장
results.to_csv(os.path.join(save_path, f'[태풍시그널] 최대_풍속.csv'), index=False, encoding='cp949')

print("처리가 완료되었으며 결과가 저장되었습니다.")

sleep(1)



#%% 최대 파고 - 부이

# =============================================================================
# 관측소 설정
# =============================================================================
# 관심 변수 설정
col_time = '시간'
col_var = '유의파고'

# =============================================================================
# 통계 계산
# =============================================================================
# 디렉토리 내 모든 파일 목록 가져오기
files_all = os.listdir(obs_path)
csv_files_ori = [file for file in files_all if file.endswith('.csv')]

# 파일명에 '부이'가 포함된 파일 필터링
csv_files = [f for f in csv_files_ori if '부이' in f]

# 결과를 저장할 DataFrame 생성
results = pd.DataFrame(columns=["관측소명", "관측소유형", "관측인자"] + list(TYPHOON_TIMES.keys()))

# 각 CSV 파일 처리
for obs_name in csv_files:
    # 파일 경로 생성
    obs_name_path = os.path.join(obs_path, obs_name)
    
    # CSV 파일 로드
    df_raw = pd.read_csv(obs_name_path, encoding='cp949', low_memory=False)
    df_raw[col_time] = pd.to_datetime(df_raw[col_time], errors='coerce')  # 시간 열을 datetime으로 변환

    # 파일명에서 정보 추출을 위한 정규식 패턴
    pattern = r'\[(.*?)\] (.*?)_(.*?)\((.*?)\)_통합_(\d{4})_(\d{4})\.csv'
    
    # 파일명에서 관측소 정보 추출
    match = re.match(pattern, obs_name)
    if match:
        agency = match.group(1)      # 기관명
        st_kr = match.group(2)       # 관측소명
        st_type = match.group(3)     # 관측소 유형
        st_code = match.group(4)     # 관측소 코드

    # 각 태풍 기간별 최대값 저장을 위한 딕셔너리 초기화
    max_residuals = {
        "관측소명": st_kr,
        "관측소유형": st_type,
        "관측인자": col_var
    }
    
    # 태풍별 데이터 처리
    for typhoon, period in TYPHOON_TIMES.items():
        start_date = pd.to_datetime(period[0])  # 태풍 시작일
        end_date = pd.to_datetime(period[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)  # 태풍 종료일
        
        # 태풍 기간 데이터 필터링
        df_period = df_raw[(df_raw[col_time] >= start_date) & (df_raw[col_time] <= end_date)]
        
        if not df_period.empty:
            # 시간열을 datetime 형식으로 변환
            df_period[col_time] = pd.to_datetime(df_period[col_time])
            
            # 시간 열을 인덱스로 설정
            df_period.set_index(col_time, inplace=True)
            
            # 1시간 단위로 리샘플링하여 평균 계산
            df_hourly = df_period.resample('h', label='right', closed='right').mean()
            
            # 인덱스 초기화 및 시간 열 이름 설정
            df_hourly.reset_index(inplace=True)
            df_hourly.rename(columns={'index': col_time}, inplace=True)

            # 관심 변수(col_var)가 존재하면 최대값 계산
            if not df_hourly.empty and col_var in df_hourly.columns:
                max_residual = df_hourly[col_var].max()
            else:
                max_residual = None
        else:
            max_residual = None
        
        # 태풍별 최대 유의파고 값 저장
        max_residuals[typhoon] = max_residual
    
    # 결과를 DataFrame으로 변환하여 기존 results에 추가
    results = pd.concat([results, pd.DataFrame([max_residuals])], ignore_index=True)

# 결과 DataFrame을 CSV 파일로 저장
results.to_csv(os.path.join(save_path, '[태풍시그널] 최대_파고.csv'), index=False, encoding='cp949')

print("처리가 완료되었으며 결과가 저장되었습니다.")



#%% 최소 기압 - 해양관측부이

# =============================================================================
# 관측소 설정
# =============================================================================
# 관심 변수 설정
col_time = '시간'
col_var = '기압'

# =============================================================================
# 통계 계산
# =============================================================================
# 디렉토리 내 모든 파일 목록 가져오기
files_all = os.listdir(obs_path)
csv_files_ori = [file for file in files_all if file.endswith('.csv')]

# 파일명에 '부이'가 포함된 파일 필터링
csv_files = [f for f in csv_files_ori if '부이' in f]

# 결과를 저장할 DataFrame 생성
results = pd.DataFrame(columns=["관측소명", "관측소유형", "관측인자"] + list(TYPHOON_TIMES.keys()))

# 각 CSV 파일 처리
for obs_name in csv_files:
    # 파일 경로 생성
    obs_name_path = os.path.join(obs_path, obs_name)
    
    # CSV 파일 로드
    df_raw = pd.read_csv(obs_name_path, encoding='cp949', low_memory=False)
    df_raw[col_time] = pd.to_datetime(df_raw[col_time], errors='coerce')  # 시간 열을 datetime으로 변환

    # 파일명에서 정보 추출을 위한 정규식 패턴
    pattern = r'\[(.*?)\] (.*?)_(.*?)\((.*?)\)_통합_(\d{4})_(\d{4})\.csv'
    
    # 파일명에서 관측소 정보 추출
    match = re.match(pattern, obs_name)
    if match:
        agency = match.group(1)      # 기관명
        st_kr = match.group(2)       # 관측소명
        st_type = match.group(3)     # 관측소 유형
        st_code = match.group(4)     # 관측소 코드

    # 각 태풍 기간별 최소값 저장을 위한 딕셔너리 초기화
    max_residuals = {
        "관측소명": st_kr,
        "관측소유형": st_type,
        "관측인자": col_var
    }
    
    # 태풍별 데이터 처리
    for typhoon, period in TYPHOON_TIMES.items():
        start_date = pd.to_datetime(period[0])  # 태풍 시작일
        end_date = pd.to_datetime(period[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)  # 태풍 종료일
        
        # 태풍 기간 데이터 필터링
        df_period = df_raw[(df_raw[col_time] >= start_date) & (df_raw[col_time] <= end_date)]
        
        if not df_period.empty:
            # 시간 열을 인덱스로 설정
            df_period.set_index(col_time, inplace=True)
            
            # 1시간 단위로 리샘플링하여 평균 계산
            df_hourly = df_period.resample('h', label='right', closed='right').mean()
            
            # 인덱스 초기화 및 시간 열 이름 설정
            df_hourly.reset_index(inplace=True)
            df_hourly.rename(columns={'index': col_time}, inplace=True)

            # 관심 변수(col_var)가 존재하면 최소값 계산
            if not df_hourly.empty and col_var in df_hourly.columns:
                max_residual = df_hourly[col_var].min()
            else:
                max_residual = None
        else:
            max_residual = None
        
        # 태풍별 최소 기압 값 저장
        max_residuals[typhoon] = max_residual
    
    # 결과를 DataFrame으로 변환하여 기존 results에 추가
    results = pd.concat([results, pd.DataFrame([max_residuals])], ignore_index=True)

# 결과 DataFrame을 CSV 파일로 저장
results.to_csv(os.path.join(save_path, f'[태풍시그널] 최소_기압.csv'), index=False, encoding='cp949')

print("처리가 완료되었으며 결과가 저장되었습니다.")



