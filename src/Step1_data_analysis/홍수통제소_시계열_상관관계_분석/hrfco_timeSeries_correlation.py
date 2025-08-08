
#%% 기본 설정
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, rc
import re

# 한글 폰트 설정
font_name = font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name()
rc('font', family=font_name)
plt.rcParams['axes.unicode_minus'] = False

# 파일 경로 설정
main_path = r"D:\업무정리\인수인계\2024특화해양\산출물"

#%% 함수 선언

# =============================================================================
# 데이터 로드 함수
# =============================================================================
def load_and_prepare_data(path, col_time='시간', col_var='수위'):
    """CSV 파일 읽기 및 전처리"""
    df = pd.read_csv(path, encoding='cp949')
    df[col_time] = pd.to_datetime(df[col_time])
    df.set_index(col_time, inplace=True)
    df[col_var] = pd.to_numeric(df[col_var].str.strip(), errors='coerce')
    return df.dropna(subset=[col_var])

# =============================================================================
# 관측소명 추출 함수
# =============================================================================
def extract_station_name(file_path):
    """파일명에서 측정소 이름 추출"""
    filename = os.path.basename(file_path)
    pattern = r'(?P<st_kr>.*?)\((?P<st_detail>.*?)\)\((?P<st_code>\d+)\)\s(?P<st_type>.*?)\s통합\s데이터\((?P<year_start>\d+)-(?P<year_end>\d+)\)\.csv'
    match = re.match(pattern, filename)
    if match:
        st_kr, st_detail, st_type = match.group('st_kr'), match.group('st_detail'), match.group('st_type')
        return f"{st_kr}_{st_detail}_{st_type}"
    return "No match found."

# =============================================================================
# 시각화 함수
# =============================================================================
def plot_data(df_main, main_station_name, df_comparisons, col_var='수위', smoothing=False):
    """메인 데이터와 비교 데이터를 시각화"""
    if smoothing:
        df_main[col_var] = df_main[col_var].rolling(window='12h', center=True).mean()
        df_comparisons = [(df[col_var].rolling(window='12h', center=True).mean(), name) for df, name in df_comparisons]

    fig, axs = plt.subplots(len(df_comparisons), 1, figsize=(12, 4 * len(df_comparisons)), sharex=True)
    for i, (df_comp, name) in enumerate(df_comparisons):
        df_combined = pd.merge(df_main, df_comp, left_index=True, right_index=True, suffixes=('_main', f'_{name}')).dropna()
        correlation = df_combined[f'{col_var}_main'].corr(df_combined[f'{col_var}_{name}'])
        
        axs[i].plot(df_combined.index, df_combined[f'{col_var}_main'], label=main_station_name, color='blue')
        axs[i].plot(df_combined.index, df_combined[f'{col_var}_{name}'], label=name, color='darkorange', alpha=0.7)
        axs[i].set_ylabel('수위')
        axs[i].set_title(f'{main_station_name}와 {name} 수위 비교{" (12시간 이동평균)" if smoothing else ""}', fontsize=20)
        axs[i].legend(loc='upper left')
        axs[i].text(df_combined.index[-1], max(df_combined[f'{col_var}_main'].max(), df_combined[f'{col_var}_{name}'].max()), 
                    f'상관관계: {correlation:.2f}', verticalalignment='top', horizontalalignment='right', fontsize=12, color='red')

    plt.tight_layout()
    plt.show()



#%% 목포 하구역 분석

file_main = '하구언(내)(5008690) 수위 통합 데이터(2013-2023).csv'
comparison_files = [
    '함평군(동강교)(5006610) 수위 통합 데이터(2013-2023).csv',
    '죽산보(5004696) 수위 통합 데이터(2013-2023).csv',
    '죽산보(하류)(5004698) 수위 통합 데이터(2013-2023).csv',
    '죽산보(5004802) 보 통합 데이터(2013-2023).csv'
]

df_main = load_and_prepare_data(os.path.join(main_path, file_main))
main_station_name = extract_station_name(os.path.join(main_path, file_main))
df_comparisons = [(load_and_prepare_data(os.path.join(main_path, file)), extract_station_name(os.path.join(main_path, file))) for file in comparison_files]

# 공통 시간 범위로 리샘플링
common_index = df_main.index
for df, _ in df_comparisons:
    common_index = common_index.union(df.index)

df_main = df_main.reindex(common_index).dropna()
df_comparisons = [(df.reindex(common_index).dropna(), name) for df, name in df_comparisons]

# 시각화
plot_data(df_main, main_station_name, df_comparisons, smoothing=False)



