import os
import glob
import pandas as pd
import copy

station_timestamps = {}
files = glob.glob("/home/sdh/HTY/data/processed/meteo_*.csv")
for file in files:
    station_name = os.path.basename(file).split("meteo_")[1].split(".csv")[0]
    meteo = pd.read_csv(file)
    meteo.timestamp = pd.to_datetime(meteo.timestamp)

    if len(meteo) == 0:
        station_timestamps[station_name] = []
        continue

    current_start = meteo.timestamp[0]
    current_end = meteo.timestamp[0]

    ranges = []
    for time in meteo.timestamp[1:]:
        if time == current_end + pd.Timedelta(hours=1):
            current_end = time
        else:
            ranges.append(
                (
                    current_start.strftime(format="%Y년 %m월 %d일 %H시"),
                    current_end.strftime(format="%Y년 %m월 %d일 %H시"),
                )
            )
            current_start = time
            current_end = time

    # Append the last range after the loop
    ranges.append(
        (
            current_start.strftime(format="%Y년 %m월 %d일 %H시"),
            current_end.strftime(format="%Y년 %m월 %d일 %H시"),
        )
    )

    station_timestamps[station_name] = ranges

# test = pd.read_csv("/home/sdh/HTY/data/processed/meteo_Incheon.csv")
# station_timestamps["Incheon"]

for station, ranges in station_timestamps.items():
    merged_ranges = []

    if len(ranges) == 0:
        continue

    current_start, current_end = ranges[0]

    for start, end in ranges[1:]:
        if (
            (current_end.split(" ")[0] == start.split(" ")[0])
            and (current_end.split(" ")[1] == start.split()[1])
            and (current_end.split(" ")[2] == start.split()[2])
        ):  # Check if the year, month, and day are the same
            current_end = end
        else:
            merged_ranges.append((current_start, current_end))
            current_start, current_end = start, end

    merged_ranges.append((current_start, current_end))  # Append the last range
    station_timestamps[station] = merged_ranges


cheat = [
    ("2013년 11월 24일 12시", "2013년 11월 25일 12시"),
    ("2014년 03월 13일 00시", "2014년 03월 14일 00시"),
    ("2014년 11월 24일 00시", "2014년 11월 26일 00시"),
    ("2014년 12월 15일 12시", "2014년 12월 16일 12시"),
    ("2015년 03월 17일 00시", "2015년 03월 19일 00시"),
    ("2015년 05월 11일 12시", "2015년 05월 12일 12시"),
    ("2015년 07월 12일 00시", "2015년 07월 13일 00시"),
    ("2015년 10월 01일 00시", "2015년 10월 02일 00시"),
    ("2015년 12월 10일 00시", "2015년 12월 12일 00시"),
    ("2016년 01월 17일 00시", "2016년 01월 18일 00시"),
    ("2016년 02월 14일 00시", "2016년 02월 15일 00시"),
    ("2017년 03월 01일 12시", "2017년 03월 02일 12시"),
    ("2017년 04월 17일 00시", "2017년 04월 18일 00시"),
    ("2017년 10월 22일 00시", "2017년 10월 23일 12시"),
    ("2018년 02월 28일 00시", "2018년 03월 01일 00시"),
    ("2018년 03월 04일 12시", "2018년 03월 06일 00시"),
    ("2019년 03월 20일 00시", "2019년 03월 21일 12시"),
    ("2018년 02월 28일 00시", "2018년 03월 01일 00시"),
    ("2019년 04월 09일 00시", "2019년 04월 10일 00시"),
    ("2019년 06월 06일 12시", "2019년 06월 07일 12시"),
    ("2019년 10월 02일 00시", "2019년 10월 03일 06시"),
    ("2020년 01월 07일 12시", "2020년 01월 08일 12시"),
    ("2020년 03월 10일 00시", "2020년 03월 11일 00시"),
    ("2020년 04월 19일 00시", "2020년 04월 20일 00시"),
    ("2020년 05월 08일 00시", "2020년 05월 09일 00시"),
    ("2020년 06월 29일 12시", "2020년 06월 30일 12시"),
    ("2020년 07월 23일 00시", "2020년 07월 24일 12시"),
    ("2020년 11월 19일 00시", "2020년 11월 20일 12시"),
    ("2021년 03월 27일 00시", "2021년 03월 28일 12시"),
    ("2021년 04월 12일 00시", "2021년 04월 13일 00시"),
    ("2021년 05월 04일 00시", "2021년 05월 05일 00시"),
    ("2021년 06월 03일 00시", "2021년 06월 04일 12시"),
    ("2022년 03월 26일 00시", "2022년 03월 27일 00시"),
    ("2022년 06월 05일 12시", "2022년 06월 07일 00시"),
    ("2022년 11월 12일 12시", "2022년 11월 14일 12시"),
]

for station in ["Yeonggwang", "Seongsanpo"]:
    if station in station_timestamps:
        filtered_ranges = []
        for start, end in station_timestamps[station]:
            for cheat_start, cheat_end in cheat:
                if (
                    start.split(" ")[0] == cheat_start.split(" ")[0]
                    and start.split(" ")[1] == cheat_start.split(" ")[1]
                    and start.split(" ")[2] == cheat_start.split(" ")[2]
                ):
                    filtered_ranges.append((start, end))
                    break
        station_timestamps[station] = filtered_ranges
        
station_timestamps.__str__()
