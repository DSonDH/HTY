from 23/08/10
written by Doo-Hwan Son

# 특화 해양 예보 총수위 예측 (work of UST21)

1. sea level(Strom Wave Height) prediction (time-series forecasting)
Do prediction using observation features.
24 hour with 1hour interval.

# project structure
1. conf 
configure for all works

2. data
raw or processed data locate here

3. outputs
output log, model, meta files are here

4. results
statistical analysis results, visualization images, 
and performance csv files are here

5. src
all python source codes are here

# Steps

step 0. Environment setting
```
conda env create -f environment.yml
conda activate fogTotal
pip install -r requirements.txt
```
* conda-pack 으로 압축한 fotTotal.tar.gz 경로: /home/sdh/fogTotal/fogTotal.tar.gz

step 1. Preprocess (.../src/Step1_preprocessing_sdh.py)
    - fog feature processing
    - fog generation labeling processing
    - statistical analysis

step 2. do trainig / tuning

step 3. get final performance or visualize results

## TODOs
  ### raw data 처리할때 테스트 할 항목 정리
    - nan을 빈칸으로? -로? ""로 ?
    - 특징별로 0이나 다른 값으로 채우는게 상식적일 수 있음 !
    - timestamp index 중복이 존재하는 경우 어떤걸 선택할지 
      아님 아예 파일 자체를 바꾸던지
    - 시간에 따라서 column 갯수가 유지가 되는지, 
      시간에 따라서 다른 특징이 덮어씌워지진 않는지 (수온에 기압값이 써지고 막 ...)
    - 시간 순서에 따라서 sorting먼저 하기. 시간 순서가 엉터리일 수 있음
    - df.describe()로 outlier 없는지 확인

  ### lagging 변수 이름 규칙을 정해야할듯 ?
  ### 시계열 데이터 다루는 convention을 정리하자.
    - index를 시간으로 하기
    - df = df.sort_index()로 시간 순서 맞추기
    - 여러 지점 합치고 나서도 sort_index() 쓰기
    - lagging은 큰숫자부터 작은 숫자로, pred_label은 작은숫자부터 큰 숫자로.
    - 최적화 팁 : for loop 안에서 concat하지 말고, item들을 따로 list에 모은뒤에 나중에 한번에 pd.concat(items, axis=?)하기
    - 시간 최적화 팁 : 호출 빈도가 낮은 함수에서 가장 무거운 작업 하고, 호출 빈도 높은 함수에서 가장 가벼운 작업 해야함. 그리고 함수 호출 수 적을 수록 좋다.
  ### 학습 전 데이터 확인 convention
    - 결측률 확인하여 이상한 점이 없는지 확인
    - 모든 feature 모든 시간에 대해 data 직접 그려보고 눈으로 이상한 점 없는지 확인하기
    - 여러 관측지점을 활용한다면, 각 관측지점 시계열 그려보고 이상한 패턴을 보이는 지점 없는지 확인
    
  1. 가중치 기준 튜닝 (max 20, 0.5기준)
  1-2. 태풍, 기압점프 시기 잔차 시계열 그림 -> 최대, 최소 파악하기위함이래
  
  2. 입력값에 residual lagging값 자체를 넣어보면 어떨까? 이미 높은 residual의 변동성은 인지하려고 하는거 같은데, 여기에 실제값을 바탕으로 값을 만들게 하면 좀더 안정적이게 되지 않을까 ?
  3. 인자별 기여도 확인


  0. lagging 여부에 따른 성능 비교 : lagging duration 24 vs 0

  2. 학습시기, 테스트 시기 모두 가시화, 강수량 높은시기도 그리기
  3. 특징별 가시화에 입력자료 제거 (pred vs obs 자료만)
  -----
  <!-- 6. row wise하게 : y_site 별로 모델 2개 따로 생성되도록 학습.
  7. row wise하게 붙인거 + 가중치 잘못준거 가시화 -->
  <!-- 9. 추후 columns wise vs row wise version 성능 비교 -->

  * SARIMAX로 시계열 얼마나 잘되는지 벤치마크 정해보기
  * loss함수 건드리기

  * metadata (시계열 아닌 데이터, typhoon인지 아닌지 boolean, 특정 조건일때만 나오는 값)
  이들은 시계열이 아니므로, 시계열 window처리시 빠져야하고,  
  처리 후에 따로 함께 합쳐져야 함. 이게 class안에 fit 메서드에 구현이 되야함.  
  꽤 복잡하게 구현이 될듯 함.  
  * 딥러닝이면 시계열 representation 학습하게도, augmentation기법 적용하기도 할텐데...
  -------------------------------------
  0. fogTotal과 합칠여지 있는 부분 합치기.
  4. 태풍 전후 +-2일에 대해 최대조위잔차 스칼라값을 태풍별로 그려서 통계내기
  5. 실제 데이터 갯수, tr, test 기간 정리해서 어떤 태풍 학습하는지 체크
  6. 기압 갑자기 낮아지는 기압점프 기간 반영?
