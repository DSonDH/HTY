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

regression이면, y_pred, y_gt도 모두 inverse_transform해야함. 성능평가 전에 !
HTY는 일단 ML부분만 multioutput으로 바꾼 상태임.
(sklearn regressor_chain 구현가능하도록 옵션 넣기)


