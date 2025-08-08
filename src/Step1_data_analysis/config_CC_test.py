import os
from datetime import datetime
from typing import List, Tuple, Dict

# ─────────────────── config
class CFG:
    years      = range(2013, 2024)
    data_root  = "./data/model_input/2023"        # 연도별 조위, 부이 CSV 상위 폴더
    
    # 현재 날짜를 'MMDD' 형태로 받아오기
    current_date = datetime.now().strftime('%m%d')
    
    # 현재 날짜를 기준으로 폴더명 생성
    base_dir = f"./src/wsy_test/results/{current_date}/{current_date}_해일고기간_CC분석"  # img save

    # 폴더명이 중복되면 _1, _2 형태로 처리하는 함수
    @classmethod
    def _generate_unique_folder(cls):
        new_dir = cls.base_dir   
        counter = 1
        
        # 폴더가 이미 존재하면 접미사 추가
        while os.path.exists(new_dir):
            new_dir = f"{cls.base_dir}_({counter})"
            counter += 1
            
        return new_dir
    
    @classmethod
    def get_out_dir(cls):
        return cls._generate_unique_folder()

    stations_kr = [
        "인천",
        # "장항",
        # "통영",
        # "영광",
        # "목포",
        # "진도",
        # "완도",
        # "여수",
        # "부산",
        # "속초",
        # "제주",
        # "성산포",
        # "서귀포",
    ]
    
    data_resources = {
        "Incheon": {
            "kma_buoy": [22101, 22108, 22102],
            "kma_asos_rain": [112],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0001",
        },
        "Janghang": {
            "kma_buoy": [22108, 22102],
            "kma_asos_rain": [140],
            "river": [3014690, 3014650],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0024",
        },
        "Tongyeong": {
            "kma_buoy": [22103, 22104],
            "kma_asos_rain": [162],
            "river": [],
            "khoa_buoyNtide": ["KG_0025"],
            "tide_station": "DT_0014",
        },
        "Yeonggwang": {
            "kma_buoy": [22107, 22102],
            "kma_asos_rain": [252],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0003",
        },
        "Mokpo": {
            "kma_buoy": [22103, 22107],
            "kma_asos_rain": [165],
            "river": [5008690, 5004698],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0007",
        },
        "Jindo": {
            "kma_buoy": [22107, 22102],
            "kma_asos_rain": [175],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0028",
        },
        "Wando": {
            "kma_buoy": [22103, 22107],
            "kma_asos_rain": [170],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0027",
        },
        "Yeosu": {
            "kma_buoy": [22103, 22107],
            "kma_asos_rain": [168],
            "river": [],
            "khoa_buoyNtide": ["KG_0025"],
            "tide_station": "DT_0016",
        },
        "Busan": {
            "kma_buoy": [22104],
            "kma_asos_rain": [159],
            "river": [],
            "khoa_buoyNtide": ["KG_0025", "TW_0062"],
            "tide_station": "DT_0005",
        },
        "Sokcho": {
            "kma_buoy": [22105, 21229, 22106],
            "kma_asos_rain": [90],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0012",
        },
        "Jeju": {
            "kma_buoy": [22107],
            "kma_asos_rain": [184],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0004",
        },
        "Seongsanpo": {
            "kma_buoy": [22107],
            "kma_asos_rain": [188],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0022",
        },
        "Seogwipo": {
            "kma_buoy": [22107],
            "kma_asos_rain": [189],
            "river": [],
            "khoa_buoyNtide": [],
            "tide_station": "DT_0010",
        },
    }

    buoy_kr2code = {
        # 조사원 + 기상청 부이 통합
        # ===========================
        #      khoa_buoy_kr2code 
        # 관측소 명, 관측소 번호, 위도, 경도, 최신관측시간
        # ===========================        
        "감천항": "TW_0088",  # 	35.052	129.003	2024-08-29 11:10:00
        "경인항": "TW_0077",  # 	37.523	126.592	2024-09-03 18:50:00
        "경포대해수욕장": "TW_0089",  # 	37.808	128.931	2024-09-03 18:50:00
        "고래불해수욕장": "TW_0095",  # 	36.58	129.454	2024-09-03 18:50:00
        "광양항": "TW_0074",  # 	34.859	127.792	2024-09-03 18:50:00
        "군산항": "TW_0072",  # 	35.984	126.508	2024-09-03 18:50:00
        "낙산해수욕장": "TW_0091",  # 	38.122	128.65	2024-09-03 18:50:00
        "남해동부": "KG_0025",  # 	34.222	128.419	2024-09-03 18:30:00
        "대천해수욕장": "TW_0069",  # 	36.274	126.457	2024-09-03 18:50:00
        "대한해협": "KG_0024",  # 	34.919	129.121	2024-09-03 18:30:00
        "마산항": "TW_0085",  # 	35.103	128.631	2024-09-03 18:50:00
        "망상해수욕장": "TW_0094",  # 	37.616	129.103	2024-09-03 18:50:00
        "부산항": "TW_0087",  # 	35.091	129.085	2024-09-03 18:50:00
        "부산항신항": "TW_0086",  # 	35.043	128.761	2024-09-03 18:50:00
        "상왕등도": "TW_0079",  # 	35.652	126.194	2024-09-03 18:50:00
        "생일도": "TW_0081",  # 	34.258	126.96	2024-09-03 18:50:00
        "속초해수욕장": "TW_0093",  # 	38.198	128.631	2024-09-03 18:50:00
        "송정해수욕장": "TW_0090",  # 	35.164	129.219	2024-09-03 18:50:00
        "여수항": "TW_0083",  # 	34.794	127.808	2024-09-03 18:50:00
        "완도항": "TW_0078",  # 	34.325	126.763	2024-09-03 18:50:00
        "우이도": "TW_0080",  # 	34.543	125.802	2024-09-03 18:50:00
        "울릉도북동": "KG_0101",  # 	38.007	131.552	2024-09-03 18:30:00
        "울릉도북서": "KG_0102",  # 	37.742	130.601	2024-09-03 18:30:00
        "인천항": "TW_0076",  # 	37.389	126.533	2024-09-03 18:50:00
        "임랑해수욕장": "TW_0092",  # 	35.302	129.292	2024-09-03 18:50:00
        "제주남부": "KG_0021",  # 	32.09	126.965	2024-09-03 18:30:00
        "제주해협": "KG_0028",  # 	33.7	126.59	2024-09-03 18:30:00
        "중문해수욕장": "TW_0075",  # 	33.234	126.409	2024-09-03 18:50:00
        "태안항": "TW_0082",  # 	37.006	126.27	2024-09-03 18:50:00
        "통영항": "TW_0084",  # 	34.773	128.46	2024-09-03 18:50:00
        "평택당진항": "TW_0070",  # 	37.136	126.54	2024-09-03 18:50:00
        "한수원_고리": "HB_0002",  # 	35.318	129.314	2024-09-03 18:56:00
        "한수원_기장": "HB_0001",  # 	35.182	129.235	2024-09-03 18:56:00
        "한수원_나곡": "HB_0009",  # 	37.119	129.395	2024-09-03 18:56:00
        "한수원_덕천": "HB_0008",  # 	37.1	129.404	2024-09-03 18:56:00
        "한수원_온양": "HB_0007",  # 	37.019	129.425	2024-09-03 18:56:00
        "한수원_진하": "HB_0003",  # 	35.384	129.368	2024-09-03 18:56:00
        "해운대해수욕장": "TW_0062",  # 	35.148	129.17	2024-09-03 18:50:00

        # ===========================
        #      kma_buoy_kr2code 
        # ===========================
        "울릉도": 21229,
        "포항": 22106,
        "부안": 22186,
        "덕적도": 22101,
        "마라도": 22107,
        "서귀포": 22187,
        "칠발도": 22102,
        "외연도": 22108,
        "통영": 22188,
        "거문도": 22103,
        "신안": 22183,
        "울산": 22189,
        "거제도": 22104,
        "추자도": 22184,
        "울진": 22190,
        "동해": 22105,
        "인천": 22185,
        "서해170": 22191,
        "서해206": 22192,
        "가거도": 22297,
        "홍도": 22298,
        "서해190": 22299,
        "남해239": 22300,
    
    
    }

    resample_rule = "30T"                 # 30‑minute (time interval) - 모델입력은 60T (1시간)
    lead_lag_h = 24 #48 [h] lag관찰       # 해일고 중앙값 전·후 확장 시간 (h)

    # 부이 컬럼 매핑(한글 → 영문 라벨)
    param_map: Dict[str, str] = {
        "기압": "pressure",          # "기압": "ap", (hPa)
        "풍속": "wind speed",        # "풍속": "ws", (m/s)
        "유의파고": "wave height",   # "유의파고": "wh", (m) -> cm 변환 (필요 시시)
    }


def filename(directory, filename_base):
    """
    파일이 이미 있으면 _1, _2, ... 를 붙여서 덮어쓰기 방지한 새 파일명 반환.
    예: 'foo.png' → 'foo_1.png', 'foo_2.png' ...
    """
    name, ext = os.path.splitext(filename_base)
    file_path = os.path.join(directory, filename_base)
    i = 1
    while os.path.exists(file_path):
        file_path = os.path.join(directory, f"{name}_({i}){ext}")
        i += 1
    return file_path
