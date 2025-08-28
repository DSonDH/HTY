import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime, timedelta


def fetch_google_news(query, keyword, tbs, num_pages=1):
    articles = []
    for page in range(num_pages):
        url = (
            f"https://www.google.com/search?q={query}&hl=ko&tbm=nws&"
            + f"tbs={tbs}"  # &start={page * 10}
        )

        headers = {"User-Agent": "MyHeader"}
        response = requests.get(url, headers=headers)

        if response.status_code != 200:
            print(f"Failed to retrieve page {page + 1}")
            continue

        soup = BeautifulSoup(response.content, "html.parser")

        len(soup.select_one("head"))
        print(soup.select_one("title"))
        # TODO 원하는 정보를 어떻게 가져오는지 모르겠음
        # 회사마다 기사의 양식이 달라서 타이틀, 날짜의 형식이 달라서 코딩이 복잡해질거같음

        # content > article > div > div.article-cover.article-cover--centered > div > dl > dd.article-cover__date.glue-label > time
        # head > meta:nth-child(32)
        # articleViewCon > article > header > ul > li:nth-child(2)

        # Extract article title and time
        for result in results:
            title = result.find("div", class_=["JheGif", "nDgy9d"]).text
            time = result.find("published_time").text
            print(title, time)

        len(soup.find_all("div", class_=["BNeawe", "iBp4i", "AP7Wnd"]))
        results = soup.find_all("div", class_=["BNeawe"])

        results[-1]
        results[-2].text

        for i, result in enumerate(results):
            print(i, result.text)

            result.find("BNeawe vvjwJb AP7Wnd")
            result.find()
            result.text

            type(result)

            title = result.find("div", class_=["JheGif", "nDgy9d"]).text
            link = result.find("a")["href"]
            source = result.find("div", class_="XTjFC WF4CUc").text
            snippet = result.find("div", class_="Y3v8qd").text
            date_str = result.find("span", class_="WG9SHc").text
            date = parse_date(date_str)

            articles.append(
                {
                    "title": title,
                    "link": link,
                    "source": source,
                    "snippet": snippet,
                    "date": date,
                }
            )

    return pd.DataFrame(articles)


def parse_date(date_str):
    try:
        # 다양한 날짜 형식을 처리할 수 있는 로직
        if "시간" in date_str or "분" in date_str:
            return datetime.now().strftime("%Y-%m-%d")
        elif "일" in date_str:
            days_ago = int(date_str.split("일")[0])
            return (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d")
        elif "주" in date_str:
            weeks_ago = int(date_str.split("주")[0])
            return (datetime.now() - timedelta(weeks=weeks_ago)).strftime("%Y-%m-%d")
        elif "월" in date_str:
            months_ago = int(date_str.split("월")[0])
            return (datetime.now() - timedelta(days=30 * months_ago)).strftime(
                "%Y-%m-%d"
            )
        else:
            return datetime.strptime(date_str, "%Y년 %m월 %d일").strftime("%Y-%m-%d")
    except Exception as e:
        print(f"Date parsing error: {e}")
        return None


# 사용 예시
query = "GraphCast"
num_pages = 2

start_date = datetime(2013, 6, 1)
start_date = str(start_date)[:10]

end_date = datetime(2023, 12, 31)
end_date = str(end_date)[:10]

cd_min = start_date[6:7] + "/" + start_date[8:10] + "/" + start_date[:4]
cd_max = end_date[6:7] + "/" + end_date[8:10] + "/" + end_date[:4]

tbs = f"cdr:1,cd_min:{cd_min},cd_max:{cd_max}"
keyword = "AI"

df = fetch_google_news(query, keyword, tbs, num_pages)
print(df)


# import requests
# import lxml
# from bs4 import BeautifulSoup as bs
# from datetime import datetime


# start_date = datetime(2013, 6, 1)
# start_date = str(start_date)[:10]

# end_date = datetime(2023, 12, 31)
# end_date = str(end_date)[:10]

# cd_min = start_date[6:7] + "/" + start_date[8:10] + "/" + start_date[:4]
# cd_max = end_date[6:7] + "/" + end_date[8:10] + "/" + end_date[:4]

# tbs = f"cdr:1,cd_min:{cd_min},cd_max:{cd_max}"

# search = "부산 관광지"
# params = {"q": search, "hl": "ko", "tbm": "nws", "tbs": tbs}

# header = {
#     "user-agent": "Mozilla/5.0 (Windows NT 6.1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/84.0.4147.135 Safari/537.36"
# }
# cookie = {"CONSENT": "YES"}
# url = "https://www.google.com/search?"

# res = requests.get(url, params=params, headers=header, cookies=cookie)
# soup = bs(res.text, "lxml")

# # 기사제목 파싱하는 부분
# list = soup.find_all("div", "mCBkyc y355M ynAwRc MBeuO nDgy9d")
# for i in list:
#     print(i.get_text())
