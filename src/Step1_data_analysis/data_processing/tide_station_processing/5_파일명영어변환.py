import re
from pathlib import Path

# ===== 기본 경로 =====
BASE_DIR = Path(r"Q:\1.사업관리\2025년\07.2025년_KHOA_해양예측정보 종합분석 및 특화 해양예보\05.납품자료\총해수위예측\01.원시자료\조사원\예측조위")

# 시뮬레이션 모드: True면 변경사항만 출력, 실제 rename X
DRY_RUN = True

# 한글 관측소명 → (영문명, 코드)
station_map = {
    "거문도": ("Geomundo", "DT_0031"), "거제도": ("Geoje", "DT_0029"), "고흥발포": ("GoheungBalpo", "DT_0026"),
    "군산": ("Gunsan", "DT_0018"), "대산": ("Daesan", "DT_0017"), "마산": ("Masan", "DT_0062"),
    "모슬포": ("Moseulpo", "DT_0023"), "목포": ("Mokpo", "DT_0007"), "묵호": ("Mukho", "DT_0006"),
    "보령": ("Boryeong", "DT_0025"), "부산": ("Busan", "DT_0005"), "서귀포": ("Seogwipo", "DT_0010"),
    "성산포": ("Seongsanpo", "DT_0022"), "속초": ("Sokcho", "DT_0012"), "안산": ("Ansan", "DT_0008"),
    "안흥": ("Anheung", "DT_0067"), "어청도": ("Eocheongdo", "DT_0037"), "여수": ("Yeosu", "DT_0016"),
    "영광": ("Yeonggwang", "DT_0003"), "완도": ("Wando", "DT_0027"), "울릉도": ("Ulleungdo", "DT_0013"),
    "울산": ("Ulsan", "DT_0020"), "위도": ("Wido", "DT_0068"), "인천": ("Incheon", "DT_0001"),
    "장항": ("Janghang", "DT_0024"), "제주": ("Jeju", "DT_0004"), "진도": ("Jindo", "DT_0028"),
    "추자도": ("Chujado", "DT_0021"), "통영": ("Tongyeong", "DT_0014"), "평택": ("Pyeongtaek", "DT_0002"),
    "포항": ("Pohang", "DT_0091"), "후포": ("Hupo", "DT_0011"), "흑산도": ("Heuksando", "DT_0035"),
}

YEAR = re.compile(r"^(19|20)\d{2}$")  # 1900~2099

def target_name(kor_station: str, year: str) -> str:
    eng, code = station_map[kor_station]
    return f"{eng}_TideStation({code})_{year}.csv" if year else f"{eng}_TideStation({code}).csv"

def parse_from_filename(stem: str):
    """
    기대형태: '관측소명_연도' 또는 '관측소명_기타_연도'
    """
    parts = [p.strip() for p in stem.split('_') if p.strip()]
    kor = parts[0] if parts and parts[0] in station_map else None
    yr = parts[-1] if parts and YEAR.match(parts[-1]) else None
    return kor, yr

def run():
    total = 0
    renamed = 0
    skipped = 0
    for sub in sorted([p for p in BASE_DIR.iterdir() if p.is_dir()]):
        for csv in sorted(sub.glob("*.csv")):
            total += 1
            kor, yr = parse_from_filename(csv.stem)

            # 파일명에서 관측소 못 찾으면 폴더명으로 보조 추출
            if not kor:
                parent = csv.parent.name.strip()
                if parent in station_map:
                    kor = parent

            if not kor:
                print(f"[스킵] 관측소명 미매핑: {csv}")
                skipped += 1
                continue

            new_name = target_name(kor, yr)
            dst = csv.with_name(new_name)

            # 이름 충돌 시 _v2, _v3... 부여
            if dst.exists():
                i = 2
                base, suf = dst.stem, dst.suffix
                while True:
                    cand = dst.with_name(f"{base}_v{i}{suf}")
                    if not cand.exists():
                        dst = cand
                        break
                    i += 1

            if DRY_RUN:
                print(f"[DRY-RUN] {csv.name}  ->  {dst.name}")
                renamed += 1
            else:
                csv.rename(dst)
                print(f"[완료] {csv.name}  ->  {dst.name}")
                renamed += 1

    print("\n=== 요약 ===")
    print(f"총 파일: {total}, 변경 시도: {renamed}, 스킵: {skipped}")

if __name__ == "__main__":
    if not BASE_DIR.exists():
        raise SystemExit(f"[오류] 폴더가 없습니다: {BASE_DIR}")
    run()
