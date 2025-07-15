from 23/08/10
written by Doo-Hwan Son

# 특화 해양 예보 총수위 예측 (work of UST21)

sea level (Tide, Total Wave Height, TWH) time-series forecasting using observation features.  
48 or 72 hours with 1hour interval.  
This time interval can be changed in the future.  
The prediction target of model is residual (Tide - Astronomical Tide (Astro. in abbreviation)).  
The TWH for sevice must be reconstructed by adding future astro to the predicted residual.


# project structure
1. conf 
configure for all works

2. data
raw or processed data is located here

3. outputs
mainly training output log, model, meta files are here

4. results
statistical analysis results, visualization images, 
and performance csv files are here

5. src
all python source codes are here
</br>
</br>
# Steps
step 0. Environment setting
```
conda env create -f environment.yml
conda activate hty
pip install -r requirements.txt
```

Data preparation: 24년도에 손두환이 작업한 원본자료 경로: 
[123gpu서버] /home/sdh/HTY/data/model_input/2023

step 1. (main training script) Step2_train_DL.py
  - load data (+ preprocess if data merging is not implemented)
  - split k-fold (usually k == 1 actually...)
  - train model (vanilla training or with self-supervised learning)
  - test using the trained model and record the GT-inference results to a csv file
  - with the test scores, run tuning loop with Optuna module

step 2. get detailed test informations or visualize results : Step3 scripts
  - with the meta files at output folder generated from the step1, load model and test data and get results we want
  

## 용어 정리
  * 모델결과를 나타내는 pred -> infer (예측task가 아닌데 pred라고 하기도 함. 
  결과 뽑는걸 pred라고 하거든 그렇다면 예측수행하는걸 구분하기위해 forecasting이라고 명명)
  * 예측조위 tide_pred -> tidePred (air_pressure -> airPressure, 
  즉 한 특징은 '_'로 구분하지 아니하여 변수명 parsing할 때 이상하게 분리되지 않도록 한다)

## 공부 / 고민한 내용
  * 성능이 낮다 낫다는 말 금기! better하가는건지 low하단건지 모르겠음. low해서 better하다는건지 worse하다는건지도 모르니 매우 나쁜 표현임.

  ### torch dataloader관련 주의사항 !!!
    - batch_size가 2이상인데 drop_last false아니면 이상한 값이 나옴!
    - 즉 batch_size가 2이상이면 무조건 drop_last true해야함 !!
    - test / prediction 단계에서는 batch_size 1로 고정해서 모든 인자 테스트될 수 있도록 하는게 바람직함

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

  ### lagging, future 변수 이름 규칙을 정함
    - 과거자료 활용하는 기법인 lagging 명명법: featName_lag00
    - 미래 예측 라벨을 나타내는 명명법: {featName}_future00 혹은 y_future01 혹은 residual_future06
    - featName안에서는 ws-buoyKMA 처럼 -로 특징 자체와 관측소 구분하도록
    - featName_futured00로 정하자...
    {기관영문: khoa나 kma 등}-{관측소 약자: tideObs나 asos나 buoy등}-{code숫자}-{feature약자:  ap나 ws 등}{기타 번호 혹은 시간}

  ### 모델 결과 pre/suffix 이름 규칙
    - pred 라고 하면 예측obs랑 헷갈림
    - infer 라고 하면 모델 결과라고 명확해짐
    - 정답 정보는 obs, 모델 결과는 infer
    - 단위를 표기할 필요가 있는 경우는 _in_~~ 로 표기하자  (df_in_cm, df_in_m, df_in_km, ... )
    - 가능한 cm로 통일해서 단위 헷갈리지 않도록 하자. 아니면 위에처럼 단위를 표기하기
    
  ### 시계열 가시화/성능계산 할 때 조심할 것
    - instance를 구분할 때 쓰는 시간 정보와, 각 개체가 가지고 있는 실제 시간 정보는 다를 수 있다.  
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

    - !!!!! 시간 빈게 있으면 shift, diff시 불균일한 시간점프를 할 수 있다. shift, diff전에는 무조건 모든 자료가 동일한 시간간격임을 assert해야함. 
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

    - pd.DateOffset()으로 현재 시간들 +1년 해서 미래시간 만드니깐, 현재연도가 윤년이면 다음 연도에 중복 기간 / 누락기간이 생김: 그냥 pd.date_range()로 만드는게 깔끔함
    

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
    - index 중복인거 제거하려면 boolean으로 혹은 arabic index번호로 접근해야한다. 
      unique index뽑아 봤자 index사용하려고하면 중복된거 다 뽑아버리므로.
    - 함수 인자로 넘긴 dataframe은 값복사 되서 함수 내에서 변경되도 호출자의 원본은 바뀌지 않는 것 같다. [관련설명](https://stackoverflow.com/questions/38895768/python-pandas-dataframe-is-it-pass-by-value-or-pass-by-reference)
    
  ### 그리는 함수 이름을 draw~로 할지 plot~로 할지? visualize~는 이름길어서 별로
    - 그림 그리는 과정 시나리오 추상화:
    1. 자료를 불러온다. 2. 그리고픈 자료를 추출하는 전처리를 수행한다. 3. 필요한 자료로 그림 그리는 함수를 호출한다. 그림 그리는 함수 인자를 제어하여 원하는 그림 디테일을 완성한다. 그림을 보거나 저장한다.
    - 이 전 과정을 하나의 스크립트로 일반화하면 매우매우 길어지므로, 
    - 그때그때 함수 조합해서 스크립트 짜는게 맞아보임
  
  ### 신기한거
    - custom class의 모델 개체를 joblib.dump(~pkl)로 저장해서 다른사람이 joblib.load(~pkl)할려고 하면, cumtom class 스크립트를 다른 사람이 가지고 있어야 함.
    어디에? cwd나 그 하위 폴더 어딘가에 !!  안그러면 custom class가 적힌 모듈 못찾는다고 에러 뱉더라... 대신에 그 파일을 어딘가에 가지고만 있어도 알아서 잘 불러오더라 ...

  ### 그림그릴 때 관례 by bgk: 
    - 관측자료는 점, 예측자료는 선으로
    - 막대그래프로 여러 성능을 그리면, 본인 성능은 가장 오른쪽에 둔다  
    - correlation graph에서 기준이 x축 비교대상이 y축
    - (내 생각: 어차피 상사가 그림 고칠거니까 ... excel파일로 작업하기 편하게 csv로 반환할 수 있도록 염두해두는게 좋을지도 모른다.)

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

## What I've done:
  - optimizer : Adam, AdamW 실험 -> 별반 차이 없음, SGD는 느려서 안쓰는게 좋은듯
  - patch size: patch_len, stride 4배 줄여서 실험 -> 별반 차이 없음
  - kernel_size: decomposition에서만 쓰는 것 같은데 decomposition == 0인 상태에서 무의미한게 맞음
  - one-cycle learning rate adjustment: 이건 학습에 별로였음
  - 모델크기는 default가 딱 적당함
  - decomposition은 하는게 유리하고
  - dropout은 쓰는게 좋고
  - head dependent여부는 dependent한게 조금 더 좋은 듯?
  - output layer feature를 1개로 줄여보기: TSTencoder output 뒤에서 특징 추상화 해보니 성능 올랐음. lstm보다 conv1d가 효율적임
  - ouput layer를 LSTM이나 conv1d로 바꿔보니 성능 개선됨!
  - weight 안주는게 은근 학습에 도움이 됬었음. 내가 생각하는대로 높은 residual 값이 있는 구간을 모델이 focusing하는게 아니라, 시계열 패턴 자체를 아직 헷갈려하는 느낌임
  - lagging 길이 길면 길수록 성능 좋음
  - diff: 성능 좋아지긴 함(처음 step값은 거의 알고 가는거니깐 rmse는 약간 줄고, corr는 꽤 향상되고)
  - PL, stride에 따라서 시계열 패턴차이는 아직은 별 의미없더라 ...
  - timeseries augmentation
    - to all instances (별 의미없음)
    - to target event instances (별 의미없음)
  - 기상해일 기준이 24시간 사이 기압 15hPa떨어지고 파고 1m상승하는것임. 정량적인 기준이 있으니깐 항별로 전수조사해서 기간 새로 정함
  - residual이상한값 혹은 TWH이상한 값 QC추가
    
  - 조위잔차가 예측에 굉장히 중요한 인자임. 수치모델을 입력값으로 한다고해도 이거는 꼭 들어가야함. 없으면 성능 절반으로 떨어짐 ㅠㅠ (글로벌 추세도 절반정도로 맞힘. 튀는 분산은 엄두도 못냄)

  - 수치모델을 올포에서한것처럼 정규화 해줘야할까? 아니! 올포에서는 계절별로 나눠서도 하고, 어떤 수치모델자료는 아예 적용안함. 일반적인 방법이 아님...
  - target in X, Y 둘다 하니깐 성능이 더 좋아짐. 주요 시기가 예측대상일 때, 학습대상일 때 모두 다 반영되야지 유효한듯

  - solarRadiation을 빼니깐 성능이 약간 개선됨. 쓸모없는 특징은 가능한 빼는게 좋긴함.

  - 파주기(wave period, WP)를 추가했더니 성능개선에는 거의 차이가 없었음. 넣어도 효과가 없으니 안넣는게 맞을듯.

  - 48시간 예측도 24시간 예측까지는 24시간 모델과 유사하게 예측함을 경험적으로 보임 따라서 앞으로 쭉 48시간 모델을 돌리고자 함

  - 천문조 성분 33개 지점 다시 추출해서 쓸 듯. utide 돌린거면 천문조 성분은 이미 다 빠진거라 하자. 환경적요인으로 파생패턴이 만들어진 것.
  
  - 앞으로, 모든 시계열 class의 forward함수 signature를 
    ``` Python3
    forward(
        self,
        x_enc,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        nan_mask=None,
        accessory=None,
    )
    ```  
    로 통일함. (TODO: y_mark를 쓴다거나, LSTM, VanillaTransformer는 더 상세화 해야하는데, 나중에 필요하면 고민해보기)
  - ForecastGrapher 구현함. but 느림. 좀 무거움. 학습도 잘 안됨. 논문이랑 구현이랑 좀 따로노는게 몇군데 있음 (learnable z scalers, adjacency matrix만드는거 이상함, 시간embedding 추가한거 값도 이상함, 하드코딩도 여기저기) ... 안쓰는게 나을지도?
  - 
  
## TODOs
  - Mamba, BiaTCGNet (https://github.com/chenxiaodanhit/BiTGraph) 돌려보기
  
  - 주파수 분석 반영한 모델 추가실험 (괜찮은거 있나? 여태 공부한거 확인해보기)
  - simple is best? 작년 로그에 DLinear나 LTSF모델 있는지 확인
  
  - 에너지관점에서 예측할 수 있을까? wavelet transform이나 파주기 등이 얼마나 유용하려나? 파주기(wave period)는 단순한 딥러닝에서는 거의 의미가 없긴햇음.
  - 해양기상지진연구실에서 폭풍해일 신호 만들어서 배포하느것 같은 이런 2차원 자료를 보다보면 총해수위 특성이 어느정도 보이지 않을까?
  (서해 내부에서 파동이 막 진동하고 그럴듯)
  - 13년도 이전 자료, 특히 태풍, 기상해일 등 을 더 수집해서 학습하는게 좋을거같음. 궂이 13년도로 제한할 이유가없음
  - wavelet분석으로 주요 spike 신호를 만들어낼 수 있다면, 이를 활용한 예측 혹은 예측자료 합성을 할 수 있지 않을까?
    - 합성 wavelet을 잘 예측하도록 pre-training시키고, 총해수위를 제대로 학습
  - 주요 시기별 / 모든 spike 신호별 입력자료의 shift정도 (time-delay정도), magnitude변화를 기록해서 한눈에 보면 뭔가 보이려나?

  - tuning option별 / trial 별로 성능그래프 자동으로 그리는 option 추가할까

  - 댐 자료에서 총방류량을 써야할듯? !!! 근데 api기반 실증에서는 수위자료로 잘 가져온거같음. 이런식으로 자료 정확하게 학습 때랑 검증때랑 같은지 확인 해야함!
  
  - 조사원이나 부장님을 커버하기위해 가능한 쉽고 자세하게 설명하는 연습을 평소에 해놔야 함
  그래서 8월전 까지 진행한 내용들을 나한테 설명하도록 지도해야함

  - 기타 정치적인 부가사항들 알려줄 것 있으면 해줘야 함.
  24년은 복합재난이랑 엮여서 그랬는데 올해는 뭐 딱히 없을지도?
    
  - 주요기간 classification 성능 확인, 주요기간만 추출해서 tr, val, te해보기

  - 부장님 아이디어: 태풍영향력을 더 직접 주입하고 싶어서 태풍경로, 반경예측 CNN모델의 입력인자를 같이 넣으면 어떨까 생각중이라 하심. 고도화 방안으로 괜찮은듯. 멀티모달로 연결될지도.
  https://www.mdpi.com/2076-3417/12/16/8028
  https://www.sciencedirect.com/science/article/abs/pii/S1568494622002174

  - TODO: fft로 주기성분의 주기들 지점별로 뽑아내기 (utils_train.py에서 작업하다가 맘)

  - 30분간격 예측으로 해야지 기상해일 추세를 잘 뽑을거라고?! 기상해일이 1시간 주기이니까 나이퀴스트 freq 발표
  - 성관씨 논문보면 기상해일은 30분 간격으로 샘플링해야지 신호를 찾을 수 있다고 함.
  - FIXME: 논문에서는 기상해일 주기가 10~15분정도 된다고 함. 그리고 사례별로 주요 인자 추세도 파악해서 적용해야함 --> 기상해일 정량적 정의 뜯어고치기

  - 재욱씨 코멘트1: ai모델링을 통한 보간방법 (기상해일, 태풍같은 기간 위주)
  Reconstruction of long-term sea-level data gaps of tide gauge records using a neural network operator, 이은주 외, Front.MarineScience 2022

  - 재욱씨 코멘트2: 통계기법 기반 outlier detection: 평상시 튀는 기간을 체크해서, 학습시 가중치를 주거나 연구하거나 써먹을 수 있을듯 함
    비주석 재귀신경망 앙상블 모델을 기반으로 한 조위관측소 해수위의 준실시간 이상값 탐지, J. Korean Soc. Oceanogr. 2021


  - FIXME: 태풍기간, 태풍 영향시기, 태풍정보입력인자 차이 헷갈림
  - TODO:FIXME: 특히 recorded dates에 기록하 정보들이 너무 헷갈리고 빠진것도 있음!!! 수정해야함 !!!
  
  - 태풍기간만 학습하는 코드에서 input residual이 왜 다 0이지? 디버깅해서 다시돌리기
  
  - FIXME: MM모델이 결측이면 그냥 직선으로만 결과 뽑아버리네 .. 추상화를 더 해야하나?

  - FIXME: 학습자료에서도 태풍시기를 전혀 모르고 있음. 진짜 태풍을 알 수 밖에 없게 입력자료를 넣어야할듯. 일단 태풍정보 파일에서 불러올 수 있는거 다 때려넣어야할듯. 태풍 중심 좌표도 직접 넣고, 반경도 넣고. 좌반우 우반구도 계산해서 넣거나 2배 가중치 때리거나. weighted loss 랑 weighted sampling은 한계가 있었잖아. 마찬가지로 기상해일도 알 수 밖에없게끔

  - TODO: target specific loss를 mse loss에 더하고 early stop을 더 늦게되도록?
    - FIXME: 모든 target을 가시화해서, 우리가 원하는 시기인지 확인부터 해야함.


  - FIXME: recorded_dates.py에 TYPHOON변수에 기록한 기간 없애고 모델 입력자료 마지막에 있는 변수 column으로 해야하는거 아닌가? 지점별로 유의미한 태풍기간이 다르니깐?
  그런거 일일히 고려하기 싫으면 여기 이 기간을 rough하게 잡아서 사용하던지
  둘중 하나만 사용하기 .. ?
  그거랑 utils_visualize.py에 구현한 test샘플 가시화코드 기간도 또 따로 있고...
  성능 계산할때는 또 어떤 정보 사용하는지 모르겠고 ... 중구난방인듯함.  

  - TODO: 주요기간 전체 가시화, 주요기간 성능 yaml로 추가로 나오게하기?

  - FIXME: 대조기 시간을 추가하던, residual높은 대조기를 추가하던지 그려보고 고민하기
    - residual 튀는 기간과 주요기간이 얼마나 일치하는지부터 확인해야하는데 아직 안되고 있음.

  - TODO: out of input distribution을 제안한 ICML2024논문의 방식을 추가할지, 아니면 내가 했던대로 주요기간 label을 이용한 pre-training 혹은 training 시 meta정보를 주도록 설계할지?

  - FIXME: shap for DL에서 MM은 gradient기반으로 shap 계산 구현이 불가능하므로, index select해서 mean하면 안됨 (gradient 단절)
  대신에 linear layer하나나 encoder를 추가해서 gradient가 계속 흐르도록 해야함.

  - 모델 추가하고 {model}.config만드는건 ok. 근데 config_DL.yaml이랑 load_model.py에 명시적으로 추가해야하는게 맞는건가! 이 하드코딩을 추상화할 수 없을까
    - config에 추가하지말고 model안에 script이름들로 리스트 추려서 만들수는 있긴함. 연산이 조금 늘어나겠지
    - load_model에 추가하는거는 수동으로 제어해야하는 하이퍼파라미터들이 있어서 그럼. 모델에 의존하는것이므로 어쩔 수 없는듯?

  - SHAP value추출 해석 및 속도 최적화 고민해야함. 딥러닝으로 하나 뽑는데 gpu 사용해서 100샘플을 init으로 주고 1개 샘플씩 보면 22.19초, cpu 사용해서 100샘플을 init으로 주고 1개 샘플씩 보면 238.09초: 다른거 처리까지 넉넉잡아 10분잡으면. 모든 지점 까지 10분씩이니깐 130분걸림. 병렬화 혹은 최적화가 반드시 필요함!!

  - Transformer모델이 bias위주로 줄이는 녀석이라면, variance에 민감한 conv1d path를 추가하면 ... ? 대신 이 path는 전체 loss를 받는게 아니라, global trend를 뺀 loss만 받는거지 진짜 분산만 학습하게 ...

  - 주요시기인지 classification할 수 있는지, 성능이 어느정도 확보되는게 증명되면 주요시기일때마다 추가모듈이 발동해서 추가로 residual 높여줄 수 있게 해야할듯? 혹은 주요시기 class확률이 일정수준 높아지면!

  - 입력자료에 주요시기가 들어갈때 가중치 붙는게 target이 주요시기일때 가중치 붙는것보다 학습성능이 더 좋음. 왜? 주요시기의 특이한 특징을 모델이 직접 보는게 학습일 때 밖에 없으니 그런 특징을 직접보면볼수록 성능이 늘어나서? 그러면 self-supervised learning에서 주요시기만 학습하게해서 finetuning해보면 더 늘어날려나?
  
  - 결측보간 pre-module구현 및 geological encoding 추가 : 시공간적 예측이 중요해보임! 3차원 예측이 좋아보이는데 이건 future work...

  - weightd_loss 조금더 고도화하려면, 학습 초반에는 기준치 낮게, 나중에 점점 높여갈 수 있을듯

  - channel independence는 왜 안먹히는지 잘 모르겠네. 근데 다른 특징들간의 시공간적 관계를 모델이 보는거라면 independence 안쓰는게 나음
  - seasonality decomposition도 왜 안먹히는지 잘 모르겠네

  - 결측치에 민감하게되므로 결측대체 방안이 먼저 생겨야할듯
  
  - swin에서 그러하듯 여러 resolution으로 시계열을 자르면 되지않을까 short-term, long-term을 따로 보는게 decomposition이고 그게 성능에 유리하다고 경험적으로 밝혀짐! 그러면 더 다양한 pathway를 만들 수 있지 않을까?

  - 다양한 lr scheduler pattern들 실험해보기 ? (좀 파격적인 변화가 있어야 할듯)

  - 물리적으로 해당 특징값이 크면 파고나 해수위에 어떤 영향을주는지 수식이 있다면 그거랑 연관해서 loss function / metric 만들면 좋을지도?
  
  - 현업화: infer (predict) 함수 구현

  * dataset size 관련 논문 조사
    Are_Transformers_Effective_for_Time_Series_Forecasting, Ailing Zeng et al.에서 한 실험에 따르면, 데이터셋 규모가 작아으면 성능이 더 좋은 경우도 있다고 함! 무작정 데이터가 많을수록 좋은거는 아닌 듯 함.  
