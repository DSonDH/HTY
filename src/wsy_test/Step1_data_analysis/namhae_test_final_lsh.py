# -*- coding: utf-8 -*-
"""
Created on Tue Aug  8 13:15:38 2023
@author: 이승헌
"""
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# Set Korean font for matplotlib
plt.rcParams['font.family'] = 'Malgun Gothic'

# 데이터 파일 경로
file_path = r'C:\Users\ust21\Desktop\2023_이승헌\2023\Project\2023_특화해양예보_code_figure\base_file\해양관측부이\남해동부\해양관측부이_남해동부.csv'

# 데이터 불러오기 (encoding을 'cp949'로 설정)
df = pd.read_csv(file_path, encoding='cp949')

# 관측시간 날짜형으로 변환
df['관측시간'] = pd.to_datetime(df['관측시간'])
df['풍속(m/s)'] = df['풍속(m/s)'].replace('-', float('nan'))
df['기압(hPa)'] = df['기압(hPa)'].replace('-', float('nan'))
df['유의파고(MOSE.HF)(m)'] = df['유의파고(MOSE.HF)(m)'].replace('-', float('nan'))
df['유의파주기(MOSE.HF)(sec)'] = df['유의파주기(MOSE.HF)(sec)'].replace('-', float('nan'))

# 유의파고와 유의파주기 열의 0 값을 NaN으로 변환
df['유의파고(MOSE.HF)(m)'].replace(0, np.nan, inplace=True)
df['유의파주기(MOSE.HF)(sec)'].replace(0, np.nan, inplace=True)

# 기압, 풍속, 유의파고, 파주기 자료 가져오기
data_columns = ['기압(hPa)', '풍속(m/s)', '유의파고(MOSE.HF)(m)', '유의파주기(MOSE.HF)(sec)']
data_labels = ['기압(hPa)', '풍속(m/s)', '유의파고(MOSE.HF)(m)', '유의파주기(MOSE.HF)(sec)']
df[data_columns] = df[data_columns].apply(pd.to_numeric, errors='coerce')

# 아웃라이어 np.nan해줌.
def remove_outliers(data, threshold):
    diff = np.abs(data - data.shift(1))
    data[diff > threshold] = np.nan
    return data

# outlier적용.
outlier_thresholds = {'풍속(m/s)': 5, '기압(hPa)': 0.8, '유의파고(MOSE.HF)(m)': 0.8, '유의파주기(MOSE.HF)(sec)': 1}

for col, threshold in outlier_thresholds.items():
    df[col] = remove_outliers(df[col], threshold)

# 생성한 reference time series
ref_time = pd.date_range('2013-01-01', '2022-12-31', freq='1H')
ref_data = pd.Series(np.nan, index=ref_time)
ref_data = pd.DataFrame(ref_data)
ref_data.columns = ['sample_time']

# DataFrame에 merge
merged_data = pd.merge(ref_data, df, left_index=True, right_on='관측시간', how='left')
merged_data = merged_data.sort_values(by='관측시간')


# 그래프를 저장할 폴더 경로
result_folder = r'C:\Users\ust21\Desktop\2023_이승헌\2023\Project\2023_특화해양예보_code_figure\base_file\해양관측부이\해양관측부이_남해동부'
os.makedirs(result_folder, exist_ok=True)

# 월별 차트 그리기
for year_month, group in merged_data.groupby(merged_data['관측시간'].dt.to_period('M'), dropna=False):
    group = group.sort_values(by='관측시간')
    # '유의파고(MOSE.HF)(m)'와 '유의파주기(MOSE.HF)(sec)'에 0값을 NaN으로 변경 -> 처음에는 nan값을 colum에 줬는데 group으로 줘야함.
    group['유의파고(MOSE.HF)(m)'].replace(0, np.nan, inplace=True)
    group['유의파주기(MOSE.HF)(sec)'].replace(0, np.nan, inplace=True)
    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(20, 24), sharex=True)
    plt.subplots_adjust(hspace=0.2)
        
    for ax, col, label in zip(axes, data_columns, data_labels):
        ax.plot(group['관측시간'], group[col])
        ax.set_ylabel(label, fontsize=14)
        ax.set_title(f'{label} ({year_month})', fontsize=18)
        fig.suptitle(f'{year_month}  해양기상부이_남해동부', fontsize=40, fontweight='bold')
        # 5일 간격으로 날짜 표시
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.tick_params(axis='x', rotation=45)
        ax.xaxis.set_major_locator(plt.MultipleLocator(5))  # 5일 간격으로 나누기
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))  # 1일 간격으로 나누기
        merged_data.replace(0, np.nan, inplace=True)
    
    # x축 라벨 설정
    axes[-1].set_xlabel('관측시간')
    
    # 그래프 저장
    save_path = os.path.join(result_folder, f'{year_month}_chart.png')
    plt.savefig(save_path, bbox_inches='tight')
    
    plt.close()

csv_save_path = r'C:\Users\ust21\Desktop\2023_이승헌\2023\Project\2023_특화해양예보_code_figure\csv_make'
csv_file_name = 'merged_data_Namhae.csv'
csv_file_path = os.path.join(csv_save_path, csv_file_name)

merged_data.to_csv(csv_file_path, index=False)  # index를 저장하지 않음

print("CSV 파일이 생성되었습니다.")
print("차트가 생성되었습니다.")
