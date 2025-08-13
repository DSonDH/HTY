import os
import requests
from datetime import datetime, timedelta


def download_file(url: str, save_path: str) -> None:
    """파일을 다운로드하고 저장하는 함수"""
    response = requests.get(url)
    if response.status_code == 200:
        with open(save_path, "wb") as f:
            f.write(response.content)
        print(f"Downloaded and saved: {save_path}")
    else:
        print(f"Failed to download: {url}, Status Code: {response.status_code}")


def convert_utc_to_kst(date: object, time_str: str):
    """ "UTC 시간을 KST 시간으로 변환하는 함수"""
    utc_time = datetime.strptime(time_str, "%H%M%S")
    kst_time = utc_time + timedelta(hours=9)

    # 시간이 다음날로 넘어가는 경우를 고려하여 날짜 반환
    if kst_time.day > utc_time.day:
        date += timedelta(days=1)

    return date, kst_time.strftime("%H%M%S")


def download_nc_files_oneDay(date, save_directory: str) -> None:
    """지정된 날짜와 시간을 기반으로 파일 다운로드 및 저장"""
    times = [
        "001530",
        "011530",
        "021530",
        "031530",
        "041530",
        "051530",
        "061530",
        "071530",
        "081530",
        "231530",
    ]

    year = date.strftime("%Y")
    month = date.strftime("%m")
    day = date.strftime("%d")

    # 저장할 디렉토리 경로 만들기
    save_directory = os.path.join(save_directory, year, month, day)
    os.makedirs(save_directory, exist_ok=True)

    # 지정된 시간에 맞춰 파일 다운로드 (KST로 변환하여 저장)
    base_url = "https://nosc.go.kr/opendap/GOCI-II/{year}/{month}/{day}/L2/GK2_GC2_L2_{year}{month}{day}_{time}/GK2B_GOCI2_L2_{year}{month}{day}_{time}_LA_S007_Chl.nc"
    # 참고: https://nosc.go.kr/opendap/
    # 참고: https://nosc.go.kr/opendap/GOCI-II/2020/L1B/20200924/L1B/20200924_001500/contents.html

    # TODO: Mohid : http://10.27.90.50:8080/opendap/application/MOHID_113/Mohid_2k
    # TODO: L4 : http://10.27.90.50:8080/opendap/simulation/wave/SWAN
    # TODO: wrfout : http://10.27.90.50:8080/opendap/simulation/weather/Op_out

    for time in times:
        kst_date, kst_time = convert_utc_to_kst(date, time)
        kst_year = kst_date.strftime("%Y")
        kst_month = kst_date.strftime("%m")
        kst_day = kst_date.strftime("%d")

        url = base_url.format(year=year, month=month, day=day, time=time)
        save_directory_kst = os.path.join(save_directory, kst_year, kst_month, kst_day)
        os.makedirs(save_directory_kst, exist_ok=True)

        save_path = os.path.join(
            save_directory_kst,
            f"GK2B_GOCI2_L2_{kst_year}{kst_month}{kst_day}_{kst_time}_LA_S007_Chl.nc",
        )

        download_file(url, save_path)


def download_nc_files_for_range(start_date, end_date, save_directory) -> None:
    """지정된 날짜 범위 동안 파일을 다운로드"""
    current_date = start_date
    while current_date <= end_date:
        print(f"Downloading files for {current_date.strftime('%Y-%m-%d')}")
        download_nc_files_oneDay(current_date, save_directory)
        current_date += timedelta(days=1)


# TODO: kst인지 utc인지 확인
# TODO: 권한 있는지 확인
# FIXME: url 주소 변경
# FIXME: 저장할 하드 경로 설정
save_directory = "/home/cmk/share/jcia/chl/goci2/kst"

start_date = datetime(2024, 7, 1)
end_date = datetime(2024, 9, 30)

download_nc_files_for_range(start_date, end_date, save_directory)
