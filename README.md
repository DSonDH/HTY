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
4feature-in -> 4feature-out 혹은 4feature-in -> 1feature-out 구현

(sklearn regressor_chain 구현가능하도록 옵션 넣기)


