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
conda activate hty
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
  * kfold_cv_train, kfold_cv_tset코드를 비교해서 비슷한 부분을 묶을 수 있는지 검토
  * Step2, Step3, Step4까지의 과정에서 관련 코드부분을 수정해야함
  * 

  * dataset size 관련 논문 조사
    Are_Transformers_Effective_for_Time_Series_Forecasting, Ailing Zeng et al.에서 한 실험에 따르면, 데이터셋 규모가 작아으면 성능이 더 좋은 경우도 있다고 함! 무작정 데이터가 많을수록 좋은거는 아닌 듯 함.  
 
  Step3 테스트 수정후, step4과정 고치고, ML모델 잘 나오는지 확인하고
  Step5: 결과 가시화 / 분석용 코드도 돌아가는지 확인, refactoring
  -> DL모델 디자인하기

  * 현재 강수, 일사량 예측은 안하고 있었는데, 올해는 만들자. 만들지 않는 논리가 빈약함.
  * 파고, 해수위 다 cm단위로!
  * 모델결과를 나타내는 pred -> infer로
  * 예측조위 tide_pred -> tidePred
  * 성능이 낮다 낫다는 말 금기! better하가는건지 low하단건지 모르겠음. low해서 better하다는건지 worse하다는건지도 모르니 매우 나쁜 표현임.
  * 학습데이터 성능확인하는 것에 대한 고찰: 태풍 사례 분석할 때는 학습데이터도 끼고, 나머지 성능평가하는 기간은 2022년만 사용해야함!

  0. refactoring 완성하기
    FIXME : 실수로 통영 KHOA3개 특징 이지만 ws는 거지같아서 -1로 넣기로 했고
    다른 특징의 KHOA예측모델을 만들었어야하는데 빼먹었엇네 ...
    일단 0으로 해도 성능상에 문제는 없다는게 보고서 만들면서 알게됬으니
    일단은 KHOA값 0으로 넣고 현업화 하자 ...
    
    - 딥러닝 예측 학습/검증/테스트는 infer(pred)와 달리, class_weight랑 residual원본값 기반 thresholding등이 적용 됨. 반대로 infer에서는 막 날리면 안될듯? outlier면 outlier라고 표기하지 아예 날려서 모델이 안돌아가면 안됨

    - multivariate, univariate (residual말고 다른 시계열 자료와 비시계열자료를 어떻게 추가할 지 고민해야함!)
    - 딥러닝 모델 돌리고 학습 잘 되는지, ML보다 좋은지 확인
    - 모델 개선에 도움될만한 하이퍼파라미터들 종류를 미리 조사해서 그 범위 안에서 수동으로 조사해보는게 모델링 감각 키우는데 좋을듯?


  1. 전처리 방안 수정 : 수치모델로 대체하는 qc에 의한 성능 변화 관찰
    - 추가 데이터 : 수온도 팽창관련해서 수위에 영향을 주고, 선행연구들도 있는데 왜 안쓸까?
    - 해일고의 정의 : 태풍해일 + 기상해일이고 나머지 조석 + 강유량 + 대기순환(강수량, 증방량)으로 우리가 정의했는데, 천문조만 뺐다고 해일고라고 하면 안됨. 강유량, 강수량, 증발량도 somehow 뺐어야 함. 근데 강수량, 증발량은 거의 영향력 없는 인자였고, 강유량은 장항은 주요했는데도 안뺏음. 왜?
    그냥 해일고라는 단어를 안쓰면 안되나? 올해 과지서에 우리가 해일고를 정의해야한다는 내용은 없으니깐 총수위만 고려하면 문제없긴 함
    - target인 residual의 qc: residual 절댓값이 2넘는것 날림: 태풍기간도 날리는건 
    아닌지? 거의 없었던거 같긴한데, 다시 확인해볼 필요는 있음
    - 학습용 태풍정보 추출하는게 파고기준인데, residual 높은거 기준으로하는게 조금더 연결설이 좋은듯? 결과 해석을 residual기준으로 많이하니까
    - riverHeight 없으면 모든시간 1로 채움
  2. 학습 방안 수정 : loss, optimizer 등등 수정에 의한 성능 변화 관찰
    - Weather데이터셋 학습한 딥러닝 pre-trained모델 사용하면 성능좋지 않을까?
  3. 3개소 성능 향상 확인
  4. 10개소 학습
  5. 비교군과 성능 비교

  * 학습, 검증기간 결측치 기록하기
  * 수치모델로 대체 활용하는 방안 5장에 작성
  * 수치모델로만 성능낸 거 bar graph그리기
  * 수치모델 final 예측 시계열 그려보기? : 시간되면?
  extra: plt 그림에서 글자 겹치는거 어떻게 해결하는지 ... excel은 잘만 해주는데 대단한듯
  처음 몇 시간은 인공지능 나중 몇시간은 수치모델 자료로 대체하기로 함.
  -----
  <!-- 6. row wise하게 : y_site 별로 모델 2개 따로 생성되도록 학습.
  7. row wise하게 붙인거 + 가중치 잘못준거 가시화 -->
  <!-- 9. 추후 columns wise vs row wise version 성능 비교 -->

  * SARIMAX로 시계열 얼마나 잘되는지 벤치마크 정해보기
  * metadata (시계열 아닌 데이터, typhoon인지 아닌지 boolean, 특정 조건일때만 나오는 값)
  이들은 시계열이 아니므로, 시계열 window처리시 빠져야하고,  
  처리 후에 따로 함께 합쳐져야 함. 이게 class안에 fit 메서드에 구현이 되야함.  
  꽤 복잡하게 구현이 될듯 함.  
  * 딥러닝이면 시계열 representation 학습하게도, augmentation기법 적용하기도 할텐데...


  ### raw data 처리할때 테스트 할 항목 정리
    - nan을 빈칸으로? -로? ""로 ?
    - 특징별로 0이나 다른 값으로 채우는게 상식적일 수 있음 !
    - timestamp index 중복이 존재하는 경우 어떤걸 선택할지 
      아님 아예 파일 자체를 바꾸던지
    - 시간에 따라서 column 갯수가 유지가 되는지, 
      시간에 따라서 다른 특징이 덮어씌워지진 않는지 (수온에 기압값이 써지고 막 ...)
    - 시간 순서에 따라서 sorting먼저 하기. 시간 순서가 엉터리일 수 있음
    - df.describe()로 outlier 없는지 확인

  ### 함수명 convention 정해보기
    - 여러가지 역할을 하는 함수는 pipeline_어쩌고저쩌고 로 이름을 정한다.
    - pipeline_preprocess, pipeline_getModelInference, pipeline_postprocess etc...
    - 하나의 함수는 한가지 일을 하는게 원칙이므로, 애초에 여러가지 일을 일련의 과정으로 한다는 명시가 필요하므로 pipeline이라는 단어를 사용하는게 좋아보임.

  ### lagging, futureLagging 변수 이름 규칙을 정해야할듯 ?
    - featName_lag00로 정하자...
    - featName안에서는 ws-buoyKMA 처럼 -로 구분하도록
    - featName_futured00로 정하자...

  ### 모델 결과 pre/suffix 이름 규칙
    - pred 라고 하면 예측obs랑 헷갈림
    - infer 라고 하면 모델 결과라고 명확해짐
    - 정답 정보는 obs, 모델 결과는 infer
    - 단위를 표기할 필요가 있는 경우는 _in_~~ 로 표기하자  (df_in_cm, df_in_m, df_in_km, ... )

  ### 시계열 가시화/성능계산 할 때 조심할 것
    - instance를 구분할 때 쓴는 시간 정보와, 각 개체가 가지고 있는 실제 시간 정보는 다를 수 있다.  
      즉, 23년1월1일0시 개체가 가지고 있는 정보가 1시간 뒤 부터 24시간 뒤 까지 정보라면,  
      가시화는 1시간 미래로 미뤄서 23년 1월 1일 1시부터 그려야 함.  
      마찬가지로, observation과 성능 계산할 때도 동일 시간대로 맞춰놓고 계산해야 함 !!!  
    - 양 끝 점을 포함할 지 안할지도 민감하게 생각해야함. 1시부터 2시까지면,  
      1시 정각 정보는 포함하는지, 2시 정각 정보는 포함하는지 민감하게 생각해야함.  
      단순히 길이 24개 라고만 생각하면 1시간씩 밀린 정보를 써버리는 대참사가 일어날 수 있음.  
      
  ### 시계열 데이터 convention 정리
    - index를 시간으로 하기
    - df = df.sort_index()로 시간 순서 맞추기
    - 여러 지점 합치고 나서도 sort_index() 쓰기
    - 시간순서에 맞게 : lagging은 큰숫자부터 작은 숫자로, future은 작은숫자부터 큰 숫자로.
    - data transform (scaling) 주의 : 각 feature별로 모든 시간에 대해 동일한 처리를 해야한다. pred feature가 input feature에 없는 경우는 따로 처리해줘야한다. 
    모든 시간에대해 뭐를 기준으로 scaling할지 다른데, 가장 과거 시간을 기준으로해도 되고, 현재시간을 기준으로 해도 된다.
    - 최적화 팁 : for loop 안에서 concat하지 말고, item들을 따로 list에 모은뒤에 나중에 한번에 pd.concat(items, axis=?)하기
    - 시간 최적화 팁 : 호출 빈도가 낮은 함수에서 가장 무거운 작업 하고, 호출 빈도 높은 함수에서 가장 가벼운 작업 해야함. 그리고 함수 호출 수 적을 수록 좋다.
    - !!! 시간 빈게 있으면 shift, diff시 불균일한 시간점프를 할 수 있다. shift, diff전에는 무조건 모든 자료가 동일한 시간간격임을 assert해야함. 
    즉 전처리 단계에서 (nan 날리는 순간 전까지) 결측있다고 그 시간대를 날리는게 아니라, 그 시간 모든 데이터를 nan으로 하는게 바람직함.
    다만, test2 = test.shift(periods=1)로 하면 문제가 생기고 (index그대로, 값이 이동)
    test3 = test.shift(periods=2, freq="60T")로 하면 값은 그대로, inddex가 이동함
    test3으로 하면 문제는 생기지 않지만, 
    없던 인덱스가 새로 생기니까 기존 인덱스로 뽑는 추가처리 필요
    y_dummy = pd.concat(
      [
          df.shift(periods=-pred, freq="60T").add_suffix(f"_future{pred:02d}")
          for pred in infer_hours
      ],
      axis=1,  # column이 늘어남
    ).loc[df.index]  # 다시 원래 index만 추출하려면 꼭 해야함
    - 이건 프로그래밍 전반적인건데, x.drop(columns=list(x.filter(regex="lag00").columns), inplace=True) 를
    실행한다고 했을 때, x가 함수 입력인자 중 하나였으면, 함수 호출자의 x 원본도 바뀌게 됨.
    pandas는 기본적으로 값복사로 넘겨주는 거 같지만 저렇게 inplace가 들어가면 원본도 바뀌는 경우가 있음

    - <string>:1: SettingWithCopyWarning: 
      A value is trying to be set on a copy of a slice from a DataFrame.
      Try using .loc[row_indexer,col_indexer] = value instead

      See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
      해법: pd.options.mode.copy_on_write = True

    - pandas tips
      df에 column만 지정하고 대입을 pd.Series로 하면 
      인덱스 알아서 찾고, 빈데는 nan으로 채워서 새로운 칼럼 생성됨!
      df_final[f"residual_gt{pred_idx + 1:02d}"] = obs_infer_step4[
          obs_infer_step4.filter(like="obs").columns[0]
      ]
      
    - 여러 feature를 추가해서 그리는 경우가 시계열분석에서는 많다. 따라서 일반화가 가능한 시계열 그림 그리는 코드를 짜놓는게 좋을것이다.  
      plt옵션은 제대로 그리려면 수십가지를 건들여야 하므로, 이를 제어할 수 있는 최적화가 중요할 것 같다. 그릴 때 마다 구글링하는거 자체가 병목이니까.

  ### 학습 전 데이터 확인 convention
    - 결측률 확인하여 이상한 점이 없는지 확인
    - 모든 feature 모든 시간에 대해 data 직접 그려보고 눈으로 이상한 점 없는지 확인하기
    - 여러 관측지점을 활용한다면, 각 관측지점 시계열 그려보고 이상한 패턴을 보이는 지점 없는지 확인
    - 입력자료 간격이 원하는 대로 일정하게 처리됬는지 확인. 필요하면 interpolation적용해서 빈시간대 정보 채우기.

  ### 판별의 경우, confusion matrix가 row가 obs, column이 infer로 내부적을 정하자.
    - scikit-learn도 기본적으로는 이렇게 작동함.
    - 그 외에 경우 transpose된 값으로 오해하지 않도록 주의해야함.

  ### 시간관련해서, UTC인지 KST인지 파악해서 조정하는것도 필요함.
  
  ### 시계열 예측 관련 성능 뻥튀기 하는법
    - 예측 특징의 과거자료를 입력자료로 넣는다
    - 예측 특징값 자체가 아닌, 잔차를 학습대상으로 삼는다
    - lagging정보를 추가한다

  ### pd.Dataframe관련
    - index 중복인거 제거하려면 boolean으로 접근해야한다. 
      unique index뽑아 봤자 index사용하려고하면 중복된거 다 뽑아버리므로.
    - 함수 인자로 넘긴 dataframe은 값복사 되서 함수 내에서 변경되도 호출자의 원본은 바뀌지 않는 것 같다. [관련설명](https://stackoverflow.com/questions/38895768/python-pandas-dataframe-is-it-pass-by-value-or-pass-by-reference)
    
  ### 그리는 함수 이름을 draw~로 할지 plot~로 할지? visualize~는 이름길어서 별로
    - 그림 그리는 과정 시나리오 추상화:
    1. 자료를 불러온다. 2. 그리고픈 자료를 추출하는 전처리를 수행한다. 3. 필요한 자료로 그림 그리는 함수를 호출한다. 그림 그리는 함수 인자를 제어하여 원하는 그림 디테일을 완성한다. 그림을 보거나 저장한다.
    - 이 전 과정을 하나의 스크립트로 일반화하면 매우매우 길어지므로, 
    - 그때그때 함수 조합해서 스크립트 짜는게 맞아보임
  
  ### 신기한거
    - custom class의 모델 개체를 joblib.dump(~~pkl)로 저장해서 다른사람이 joblib.load(~~pkl)할려고 하면, cumtom class 스크립트를 다른 사람이 가지고 있어야 함.
    어디에? cwd나 그 하위 폴더 어딘가에 !!  안그러면 custom class가 적힌 모듈 못찾는다고 에러 뱉더라... 대신에 그 파일을 어딘가에 가지고만 있어도 알아서 잘 불러오더라 ...

  ### 그림그릴 때 관례 by bgk: 
    - 관측자료는 점, 예측자료는 선으로
    - 막대그래프로 여러 성능을 그리면, 본인 성능은 가장 오른쪽에 둔다  
    - correlation graph에서 기준이 x축 비교대상이 y축
    - 어차피 상사가 그림 고칠거니까 ... excel파일로 작업하기 편하게 csv로 반환할 수 있도록 염두해두는게 좋을지도 모른다.

  ### 현업화 db관련
  1. PostgreSQL(DBMS) 설치하기
    - 9.3버전/ Windowsx86-32  
    https://www.enterprisedb.com/downloads/postgres-postgresql-downloads

  2. DB GUI프로그램으로 하기 > dbeaver
  https://spiritup91.tistory.com/56

  3. python cx_Oracle 라이브러리 설치 방법
  https://cubenuri.tistory.com/202

  4. New Ocean DB 샘플 연결방법
  ocean db (오라클 11g)
  192.168.120.251
  id/pw : ocean/ocean
  port : 1524
  SERVICE_NAME=EE.oracle.docker
