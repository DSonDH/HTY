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
    - timestamp index 중복이 존재하는 경우 어떤걸 선택할지 
      아님 아예 파일 자체를 바꾸던지
    - 시간에 따라서 column 갯수가 유지가 되는지, 
      시간에 따라서 다른 특징이 덮어씌워지진 않는지 (수온에 기압값이 써지고 막 ...)
    - 시간 순서에 따라서 sorting먼저 하기. 시간 순서가 엉터리일 수 있음

  ### lagging 변수 이름 규칙을 정해야할듯 ?
  ### 시계열 데이터 다루는 convention을 정리하자.
    - index를 시간으로 하기
    - df = df.sort_index()로 시간 순서 맞추기
    - 여러 지점 합치고 나서도 sort_index() 쓰기
    - lagging은 큰숫자부터 작은 숫자로, pred_label은 작은숫자부터 큰 숫자로.
    - 최적화 팁 : for loop 안에서 concat하지 말고, item들을 따로 list에 모은뒤에 나중에 한번에 pd.concat(items, axis=?)하기
    
    
  0. 또다시 태풍정보 기상청 정보로 해야함. 자료 간격이 일정하지 않으니, 코딩이 좀 복잡해질듯
  1. 1시간 리샘플링 말고 평균하기
  2. 총수위 가중치를 residual 1이상이면 30주기
  3. lagging 여부에 따른 성능 비교 : lagging duration 24 vs 0

  
  0. TWH 가시화 디버깅
    0-1. FIXME: TWH로 trainset 분석하려고 하면  오류남.
    0-2. train_by_Step1Te 로 그림그리는 코드 디버깅 ?
    
  1. tide scaler 값 확인해서 outlier 들어갔는지 확인
  2. 학습시기, 테스트 시기 모두 가시화, 강수량 높은시기도 그리기
  3. 특징별 가시화에 입력자료 제거 (pred vs obs 자료만)
  4. 입력자료 갯수 세보기

  -----
  5. 파고 높을수록 가중치 높게 가중치 함수 적용
  6. row wise하게 : y_site 별로 모델 2개 따로 생성되도록 학습.
  7. row wise하게 붙인거 + 가중치 잘못준거 가시화
  8. column wise하게 붙여서 학습, 가시화까지 가능한 해보기
  9. 추후 columns wise vs row wise version 성능 비교


  * once, chain, iteration 가시화 완료, 성능 분석 -> 셋중 하나로 fix (once잘나오면 유리함)
  * SARIMAX로 시계열 얼마나 잘되는지 벤치마크 정해보기
  * 거리역순 가중치?
  * loss함수 건드리기
  * 여러 지점 자료 합치는 ml코드 전처리부터 프로그래밍. 단, once 방식 head mechanism만 사용가능함.
  * 인천: 덕적도, 외연도 자료로 학습 수행

  * metadata (시계열 아닌 데이터, typhoon인지 아닌지 boolean, 특정 조건일때만 나오는 값)
  이들은 시계열이 아니므로, 시계열 window처리시 빠져야하고,  
  처리 후에 따로 함께 합쳐져야 함. 이게 class안에 fit 메서드에 구현이 되야함.  
  꽤 복잡하게 구현이 될듯 함.  

  * 일단은 X에 태풍정보 추가는 제외하고, 가중치 주는 부분까지만 쓰도록 하자.
  * 딥러닝이면 시계열 representation 학습하게도, augmentation기법 적용하기도 할텐데...
  -------------------------------------

  0. fogTotal과 합칠여지 있는 부분 합치기.
  1. iterative ml 코드 
  2. (중심기압, 최대풍속 넣었으니 이 두 값을 태풍거리로 나누기)
  4. 태풍 전후 +-2일에 대해 최대조위잔차 스칼라값을 태풍별로 그려서 통계내기
  5. 실제 데이터 갯수, tr, test 기간 정리해서 어떤 태풍 학습하는지 체크
  6. 기압 갑자기 낮아지는 기압점프 기간 반영?
  7. 파고, 풍속 로그 스케일로 바꾸기?

(sklearn regressor_chain 구현가능하도록 옵션 넣기)


