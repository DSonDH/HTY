
"""
기압 보간법 최종
- fft와 spline을 이용
"""

#%% 함수 호출

import pandas as pd
import numpy as np
# print(np.__version__)
import os

import seaborn as sns
import matplotlib.pyplot as plt

# 그래프 한글화 처리
import matplotlib as mpl
from matplotlib import font_manager, rc
import matplotlib.pyplot as plt
font_name = font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name()
rc('font', family=font_name)  # 한글 깨짐 문제 해결
mpl.rcParams['axes.unicode_minus'] = False  # 마이너스 부호 깨짐 문제 해결


from scipy.interpolate import CubicSpline, make_interp_spline, PchipInterpolator
from statsmodels.tsa.arima.model import ARIMA
# import pmdarima as pm
from scipy.fft import fft, ifft
from scipy.interpolate import Akima1DInterpolator

print("패키지 불러오기 완료")

# =============================================================================
# 결측구간 식별
# =============================================================================
def identify_long_gaps(df, value_col, max_gap):
    """
    max_gap을 초과하는 긴 결측 구간을 식별합니다.

    Parameters:
        df (pd.DataFrame): 입력 데이터프레임.
        value_col (str): 값을 포함하는 컬럼 이름.
        max_gap (int): 허용 가능한 최대 연속 NaN 길이.

    Returns:
        pd.Series: 긴 NaN 구간에 대한 불리언 마스크.
    """
    is_nan = df[value_col].isna()
    nan_blocks = is_nan.groupby((~is_nan).cumsum()).transform('size')
    return is_nan & (nan_blocks > max_gap)


# =============================================================================
# spline
# =============================================================================
def spline_interpolation(df, time_col, value_col, max_gap=6):
    """
    max_gap 처리를 포함한 시계열 데이터의 스플라인 보간.

    Parameters:
        df (pd.DataFrame): 시간 및 값 열을 포함한 입력 데이터프레임.
        time_col (str): 시간 데이터를 나타내는 컬럼 이름.
        value_col (str): 보간할 값을 나타내는 컬럼 이름.
        max_gap (int): 허용 가능한 최대 연속 NaN 길이.

    Returns:
        pd.DataFrame: 지정된 조건에 따라 보간된 값을 포함하는 데이터프레임.
    """
    df = df.copy()
    time_values = df[time_col]
    values = df[value_col]

    # 결측치 및 긴 NaN 구간 식별
    missing_idx = values.isna()
    long_nan_mask = identify_long_gaps(df, value_col, max_gap)

    if missing_idx.any():
        # 긴 NaN 구간 제외하고 보간 수행
        interpolation_mask = ~missing_idx & ~long_nan_mask
        time_non_missing = time_values[interpolation_mask]
        value_non_missing = values[interpolation_mask]

        # 스플라인 보간 수행
        if len(time_non_missing) > 1:
            spline_func = make_interp_spline(time_non_missing, value_non_missing, k=3)
            interpolated_values = spline_func(time_values[missing_idx & ~long_nan_mask])
            df.loc[missing_idx & ~long_nan_mask, value_col] = interpolated_values

    return df



# =============================================================================
# pchip
# =============================================================================
def pchip_interpolation(df, time_col, value_col, max_gap=6):
    """
    max_gap 처리를 포함한 시계열 데이터의 PCHIP 보간.
    """
    df = df.copy()
    time_values = df[time_col]
    values = df[value_col]

    # 결측치 및 긴 NaN 구간 식별
    missing_idx = values.isna()
    long_nan_mask = identify_long_gaps(df, value_col, max_gap)

    if missing_idx.any():
        # 긴 NaN 구간 제외하고 보간 수행
        interpolation_mask = ~missing_idx & ~long_nan_mask
        time_non_missing = time_values[interpolation_mask]
        value_non_missing = values[interpolation_mask]

        # PCHIP 보간 수행
        if len(time_non_missing) > 1:
            pchip_func = PchipInterpolator(time_non_missing, value_non_missing)
            interpolated_values = pchip_func(time_values[missing_idx & ~long_nan_mask])
            df.loc[missing_idx & ~long_nan_mask, value_col] = interpolated_values

    return df

# =============================================================================
# FFT
# =============================================================================
def fft_interpolation(df, time_column='time', value_column='value', max_gap=6):
    """
    max_gap 처리를 포함한 시계열 데이터의 FFT 보간.
    """
    df = df.copy()
    df[time_column] = pd.to_datetime(df[time_column])
    df = df.set_index(time_column).sort_index()

    # 긴 NaN 구간 식별
    long_nan_mask = identify_long_gaps(df.reset_index(), value_column, max_gap)
    df[value_column].loc[long_nan_mask] = np.nan

    # 임시 선형 보간 수행
    df[value_column] = df[value_column].interpolate(method='linear')

    # FFT 수행
    y = df[value_column].values
    Y = fft(y)

    # 역 FFT를 사용하여 재구성
    y_reconstructed = ifft(Y)
    y_reconstructed = np.real(y_reconstructed)

    df[value_column] = y_reconstructed
    df = df.reset_index()
    return df


   

# =============================================================================
# 이중 보간 - 샘플링을 통한 노이즈 감소 목표
# =============================================================================
def multi_interpolation(df, time_col, value_col, method='spline', sampling_interval='5min', max_gap=3*60):
    """
    멀티 단계 보간 함수: 특정 보간 방법(예: spline, pchip)을 사용하여 보간 수행

    Parameters:
        df (pd.DataFrame): 시간과 값 컬럼을 포함한 입력 DataFrame
        time_col (str): 시간 데이터를 나타내는 컬럼 이름
        value_col (str): 보간할 값을 나타내는 컬럼 이름
        method (str): 사용할 보간 방법 이름 (예: 'spline', 'pchip')
        sampling_interval (str): 중간 단계 샘플링 간격 (예: '5T'는 5분 간격)
        max_gap (int): 최대 보간 간격 (데이터의 시간간격이랑 동일) (ex.시간간격이 1분일때 max_gap=1은 1분을 의미)

    Returns:
        pd.DataFrame: 보간된 값이 포함된 DataFrame
    """
    # 시간 컬럼이 datetime 형식인지 확인 후 변환
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])

    # Step 1: 데이터를 중간 샘플링 간격(예: 5T)으로 리샘플링
    df_resampled = (df.set_index(time_col)
                      .resample(sampling_interval)  # 지정된 간격으로 리샘플링
                      .first()                      # 첫 번째 값을 선택
                      .reset_index())               # 시간 컬럼 복원
    
    # Step 2: 리샘플링된 데이터에 보간 수행
    # 다른 보간 함수 분기 처리
    interpolation_func = globals().get(f"{method}_interpolation")  # 보간 함수 동적 호출
    if interpolation_func is None:
        raise ValueError(f"보간 방법 '{method}'이(가) 정의되지 않았습니다.")

    # 시간 단위 구하기
    number_part = ''.join(filter(str.isdigit, sampling_interval))
    text_part = ''.join(filter(str.isalpha, sampling_interval))
    time_unit = text_part[0] if text_part else None

    # 샘플링 용 max_gap 구하기
    # minutes = pd.Timedelta(sampling_interval).total_seconds() // 60
    interp_gap = max_gap / int(number_part)
    if not interp_gap.is_integer():
        raise ValueError(f"interp_gap={interp_gap}는 정수가 아닙니다. max_gap={max_gap} 및 sampling_interval={sampling_interval}를 확인하세요.")

    df_resampled_interpolated = interpolation_func(df_resampled, time_col, value_col, max_gap=interp_gap)

    # Step 3: 중간 결과를 원래 해상도로 매핑
    # 리샘플링된 보간 결과를 시간 기준으로 인덱스 설정
    df_resampled_interpolated = df_resampled_interpolated.set_index(time_col)
    df = df.set_index(time_col)

    # 원래 데이터의 결측값을 리샘플링된 결과로 채움
    df[f'{value_col}_intermediate'] = df[value_col].combine_first(df_resampled_interpolated[value_col])
    df = df.drop(columns=[value_col])
    df.rename(columns={f'{value_col}_intermediate': value_col}, inplace=True)
    
    # Step 4: 원래 해상도로 최종 보간 수행
    df_final = interpolation_func(df.reset_index(), time_col, value_col, max_gap=max_gap)

    return df_final




'''
* 예시

# 1. spline
df_spline = spline_interpolation(df_missing, '시간', '조위', max_gap=1*60)

# 2. fft
df_fft = fft_interpolation(df_missing, '시간', '조위', max_gap=1*60)


plt.close('all')


'''


# =============================================================================
# 결과비교 시계열 가시화 함수
# =============================================================================
def plot_interpolation_comparison(df_missing, df_interpolation, df_sample, 
                                  time_column='시간', value_column='조위', method='spline',
                                  xlim_start=None, xlim_end=None):
    """
    시계열 데이터 비교 시각화 함수
    
    Parameters:
        df_missing (pd.DataFrame): 결측치가 포함된 데이터프레임
        df_interpolation (pd.DataFrame): 보간된 데이터프레임
        df_sample (pd.DataFrame): 원본 데이터프레임
        time_column (str): 시간 열 이름
        value_column (str): 값 열 이름
        method (str): 보간 방법 이름 (예: 'pchip', 'spline')
        xlim_start (Optional[datetime or str]): x축 시작 범위 (None이면 설정 안함)
        xlim_end (Optional[datetime or str]): x축 종료 범위 (None이면 설정 안함)

    Returns:
        fig (matplotlib.figure.Figure): 생성된 Figure 객체
        ax (matplotlib.axes.Axes): 생성된 Axes 객체
    """
    if value_column == '조위':
        val_unit = 'cm'
    elif value_column == '풍속':
        val_unit = 'm/s'
    elif value_column == '기압':
        val_unit = 'hPa'
    elif value_column == '유의파고' or value_column == '파고' or value_column == '수위':
        val_unit = 'm'
    elif value_column == '강수량':
        val_unit = 'mm'
    else:
        raise ValueError("관측 단위 설정 에러")
        
    fig, ax = plt.subplots(figsize=(15, 8))

    # 결측치가 있는 데이터
    sns.lineplot(data=df_missing, x=time_column, y=value_column,
                 label='결측치 데이터',
                 color='red',
                 linestyle='--',
                 marker='o',
                 markersize=10,
                 markerfacecolor='red',
                 markeredgecolor=None,
                 ax=ax)

    # 보간된 데이터
    sns.lineplot(data=df_interpolation, x=time_column, y=value_column,
                 label=f'보간된 데이터({method})',
                 color='green',
                 linestyle=':',
                 marker='^',
                 markersize=7,
                 markerfacecolor='green',
                 markeredgecolor=None,
                 ax=ax)

    # 원본 데이터
    sns.lineplot(data=df_sample, x=time_column, y=value_column,
                 label='원본 데이터',
                 color='black',
                 marker='.',
                 linestyle='-',
                 linewidth=2,
                 markersize=7,
                 markerfacecolor='black',
                 markeredgecolor=None,
                 ax=ax)

    # NaN 구간 음영 표시
    nan_indices = df_missing[value_column].isna()
    nan_ranges = nan_indices.astype(int).diff()

    # 시작과 끝 구간 찾기
    start_indices = nan_ranges[nan_ranges == 1].index
    end_indices = nan_ranges[nan_ranges == -1].index

    # NaN이 끝까지 이어질 경우 대비
    if len(start_indices) > len(end_indices):
        end_indices = end_indices.append(pd.Index([len(df_missing) - 1]))

    # 음영 그리기 (첫 번째 결측 구간만 레전드 표시)
    first_nan = True
    for start, end in zip(start_indices, end_indices):
        if first_nan:
            ax.axvspan(df_missing[time_column].iloc[start], df_missing[time_column].iloc[end], 
                       color='gray', alpha=0.5, label='결측 구간')
            first_nan = False
        else:
            ax.axvspan(df_missing[time_column].iloc[start], df_missing[time_column].iloc[end], 
                       color='gray', alpha=0.5)


    # 그래프 스타일 설정
    ax.set_title(f'시계열 데이터 비교: 원본 vs 결측치 vs 보간({method})', fontsize=27, pad=20)
    ax.set_xlabel(time_column, fontsize=17)
    ax.set_ylabel(f'{value_column}[{val_unit}]', fontsize=17)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='lower right', fontsize=14)

    # x축 날짜 포맷 설정
    fig.autofmt_xdate()
    
    # x, y 축 눈금(label) 크기 조절
    plt.xticks(fontsize=14)  # x축 tick label 크기
    plt.yticks(fontsize=14)  # y축 tick label 크기
    
    # x축 범위 설정 (옵션)
    if xlim_start is not None or xlim_end is not None:
        # 문자열이면 datetime으로 변환 시도
        if isinstance(xlim_start, str):
            xlim_start = pd.to_datetime(xlim_start)
        if isinstance(xlim_end, str):
            xlim_end = pd.to_datetime(xlim_end)
        ax.set_xlim(xlim_start, xlim_end)
        # ax.set_ylim(760,870)

    # 레이아웃 조정
    fig.tight_layout()

    return fig, ax


#%% new 함수


import numpy as np
import pandas as pd
from scipy.fft import fft, ifft, fftfreq

def interpolate_periodic_signal_with_components(df, time_col='time', value_col='value', n_components=10):
    """
    FFT를 사용하여 주기성 데이터의 NaN 값을 보간하고, 재구성 시계열과 잔차 시계열을 반환합니다.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        시계열 데이터가 포함된 데이터프레임
    time_col : str
        시간 칼럼명
    value_col : str
        값 칼럼명
    n_components : int
        사용할 FFT 컴포넌트 수
    
    Returns:
    --------
    tuple
        df_interpolated:
            - 원본 데이터는 그대로 유지하고, NaN 값만 FFT 재구성 값으로 채운 데이터프레임
            - 즉, NaN이 아닌 부분은 원본 값 그대로, NaN 부분만 FFT로 보간된 값을 사용
                
        df_reconstructed:
            - 전체 구간을 FFT로 재구성한 데이터프레임
            - 원본값의 유무와 관계없이 모든 지점의 값을 FFT 재구성으로 대체
        
        df_residual:
            - 원본에서 재구성(df_reconstructed)을 뺀 잔차
    """
    # 데이터 복사
    df_copy = df.copy()
    
    # NaN이 있는 인덱스 저장
    nan_idx = df_copy[value_col].isna()
    
    # 초기 선형 보간 수행 (FFT를 위해 필요)
    df_copy[value_col] = df_copy[value_col].interpolate(method='linear')
    # df_copy[value_col] = df_copy[value_col].interpolate(method='spline', order=3)
    # df_copy[value_col] = df_copy[value_col].interpolate(method='polynomial', order=3)
    
    # FFT 수행
    n = len(df_copy)
    y = df_copy[value_col].values
    
    import pywt

    coeffs = pywt.wavedec(y, wavelet='coif1', level=2)
    smoothed_signal = pywt.waverec(coeffs, wavelet='coif1')[:len(y)]


    data_length = len(y)

    # fft_vals = fft(y)
    # freqs = fftfreq(n, df_copy[time_col].diff().mean())
    d = df_copy[time_col].diff().mean().total_seconds()  # 샘플 간격을 초 단위로 변환
    fft_vals = fft(smoothed_signal)
    freqs = fftfreq(n, d=d)
    
    if n_components == None:
        total_amplitude = np.sum(np.abs(fft_vals))
        cumulative_amplitude = np.cumsum(np.sort(np.abs(fft_vals))[::-1])
        target_amplitude = 0.95 * total_amplitude
        n_components = np.searchsorted(cumulative_amplitude, target_amplitude) + 1

    # 주요 주파수 성분만 선택
    fft_abs = np.abs(fft_vals)
    threshold_idx = np.argsort(fft_abs)[-n_components:]
    fft_filtered = np.zeros_like(fft_vals, dtype=complex)
    fft_filtered[threshold_idx] = fft_vals[threshold_idx]
    fft_filtered[-threshold_idx] = fft_vals[-threshold_idx]  # 대칭성 유지
    
    # 역 FFT를 사용하여 신호 재구성
    reconstructed_signal = np.real(ifft(fft_filtered))
    
    # 1. 원본+보간 데이터프레임
    df_interpolated = df.copy()
    df_interpolated.loc[nan_idx, value_col] = reconstructed_signal[nan_idx]
    
    # 2. FFT 재구성 시계열
    df_reconstructed = df.copy()
    df_reconstructed[value_col] = reconstructed_signal
    
    # 3. 잔차 시계열 (원본 - 재구성)
    df_residual = df.copy()
    non_nan_idx = ~nan_idx
    df_residual.loc[non_nan_idx, value_col] = (
        df.loc[non_nan_idx, value_col] - reconstructed_signal[non_nan_idx]
    )
    df_residual.loc[nan_idx, value_col] = np.nan  # NaN 위치의 잔차는 정의할 수 없음
    print(n_components)
    return df_interpolated, df_reconstructed, df_residual



#%% 데이터 로드 

file_folder = r'D:\업무정리\인수인계\2024특화해양\산출물'


keyword = '목포_ASOS'

## keyword가 포함된 모든 csv 파일 찾기
file_paths = []
for file in os.listdir(file_folder):
   if keyword in file and file.endswith('.csv'):
       file_path = os.path.join(file_folder, file)
       file_paths.append(file_path)


# 파일 개수에 따른 처리
if len(file_paths) == 0:
   print(f"오류: '{keyword}'이 포함된 CSV 파일을 찾을 수 없습니다.")
elif len(file_paths) == 1:
   file_path = file_paths[0]
   print(f"파일을 찾았습니다: {file_path}")
else:
   print(f"주의: '{keyword}'이 포함된 CSV 파일이 {len(file_paths)}개 발견되었습니다.")
   print("\n발견된 파일 목록:")
   for i, path in enumerate(file_paths, 1):
       print(f"{i}. {path}")
       
    
df = pd.read_csv(file_path, encoding='cp949')
df['시간'] = pd.to_datetime(df['시간'])

# =============================================================================
# 시간간격 출력
# =============================================================================
# 시간 정렬 (혹시나 정렬이 안되어 있을 경우)
df = df.sort_values('시간')

# 연속된 행 사이의 시간 차이 계산
time_diffs = df['시간'].diff().dropna()

# 시간차를 분 단위로 변환
time_diffs_minutes = time_diffs.dt.total_seconds() / 60.0

# 가장 빈도가 높은 시간간격(mode) 찾기
mode_value = time_diffs_minutes.mode().iloc[0]

# mode_value에 해당하는 시간간격이 전체 대비 몇 %인지 계산
mode_count = (time_diffs_minutes == mode_value).sum()
total_count = len(time_diffs_minutes)
ratio = mode_count / total_count

# 50% 초과하는지 확인 후 출력
if ratio > 0.5:
    print(f"비중이 50%를 초과하는 시간 간격: {mode_value}분")
else:
    print("50%를 초과하는 특정 시간간격이 없습니다.")



# =============================================================================
# 임의의 결측구간 생성
# =============================================================================
target_var = '기압'

# 날짜 기준 데이터 필터링
start_date = '2019-09-01 00:00:00'
end_date = '2019-09-30 23:00:00'

# 날짜 기준으로 구간 필터링
df_sample = df[(df['시간'] >= start_date) & (df['시간'] <= end_date)]
df_sample.reset_index(drop=True, inplace=True)

df_missing = df_sample.copy()  # 원본 df를 복사하여 새로운 변수에 할당

start_time = '2019-09-07 11:00:00'
end_time = '2019-09-07 15:00:00'
df_missing.loc[(df_missing['시간'] >= start_time) & (df_missing['시간'] <= end_time), target_var] = np.nan

start_time = '2019-09-10 03:00:00'
end_time = '2019-09-10 08:00:00'
df_missing.loc[(df_missing['시간'] >= start_time) & (df_missing['시간'] <= end_time), target_var] = np.nan


start_time = '2019-09-16 00:00:00'
end_time = '2019-09-17 03:00:00'
df_missing.loc[(df_missing['시간'] >= start_time) & (df_missing['시간'] <= end_time), target_var] = np.nan

start_time = '2019-09-24 08:00:00'
end_time = '2019-09-24 12:00:00'
df_missing.loc[(df_missing['시간'] >= start_time) & (df_missing['시간'] <= end_time), target_var] = np.nan


#%% fft를 이용하여 잔차 구하기

time_ori = df_missing['시간'].copy()

# FFT 보간 수행
df_interpolated_fft, df_reconstructed_fft, df_residual_fft = interpolate_periodic_signal_with_components(
    df_missing, time_col='시간', value_col=target_var, n_components=100
)


plt.close('all')


plot_interpolation_comparison(df_missing, df_reconstructed_fft, df_sample, 
                                  time_column='시간', value_column=target_var, method='fft',
                                  xlim_start=None, xlim_end=None)
    
    
    

df_missing['잔차'] = df_missing[target_var] - df_reconstructed_fft[target_var]




#%% 잔차 데이터를 활용하여 보간 수행

# 멀티 보간 수행
df_multi = multi_interpolation(df_missing, time_col='시간', value_col='잔차',
                                      method='spline', sampling_interval='2h', max_gap=10)

df_multi[target_var] = df_multi['잔차'] + df_reconstructed_fft[target_var]

# 가시화 시간범위 설정
xlim_start = start_date
xlim_end = end_date

# Jupyter Notebook에서 그래프를 외부 창으로 열기
# %matplotlib qt

# Jupyter Notebook에서 외부 창으로 열었던 그래프를 내부에 표시
# %matplotlib inline

plt.close('all')
# 최종 보간된 결과를 비교
fig, ax = plot_interpolation_comparison(
    df_missing, df_multi, df_sample, 
    time_column='시간', value_column=target_var, 
    method='spline',
    xlim_start=xlim_start,  # 시작 시점 (연-월-일 시:분:초)
    xlim_end=xlim_end   # 종료 시점 (연-월-일 시:분:초)
)


