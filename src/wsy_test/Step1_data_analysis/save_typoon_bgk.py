# -*- coding: utf-8 -*-
"""
Created on Tue Apr 25 13:57:02 2023

@author: bgkim
"""

import numpy as np
from os import listdir
from mpl_toolkits.basemap import Basemap
import matplotlib.pyplot as plt
from datetime import datetime,date,timedelta
from matplotlib import font_manager
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import re

def read_line(all_line,c_line):
    cnt_line=all_line[c_line].rstrip()
    # chk_items=cnt_line.split(' ')
    chk_items=[x for x in re.compile('\s*[,|\s+]\s*').split(cnt_line)]
    return chk_items

def get_typoon_info(yr_code,nm_code):
    t_code='66666'
    dump_data=[]; 
    count_i=0; find_item=0
    for i in range(len(all_line)):
        if i>=len(all_line):
            break
        
        chk_items=read_line(all_line,count_i)
        
        if chk_items[0]==t_code and str(chk_items[1])[:2]==yr_code and chk_items[7]==nm_code:
            find_item=1
            skip_n=0
            while True:
                skip_n+=1
                try:
                    chk_items=read_line(all_line,count_i+skip_n)
                    if chk_items[0]==t_code:
                        break
                    else:
                        chk_items2=[int(chk_items[i]) for i in range(7)]
                        dump_data.append(chk_items2)
                except:
                    break
        count_i+=1
        if find_item==1:
            break
        
    return dump_data



typoon_file=r'G:\work\UST_work\2023\특화해양예보\code\태풍경로\bst_all.txt'

fid1=open(typoon_file)
all_line=fid1.readlines()

total_typoon=[]

typoon_name_list=[['NANMADOL','HINNAMNOR','TRASES','SONGDA','AERE'],['CHANTHU','OMAIS','LUPIT'],['HAISHEN','MAYSAK','BAVI','JANGMI'],
                  ['MITAG','TAPAH','LINGLING','KROSA','LEKIMA','FRANCISCO','DANAS'],['KONG-REY','TRAMI','SOULIK','RUMBIA','PRAPIROON'],
                  ['TALIM','NORU','NANMADOL'],['CHABA','MALAKAS'],['GONI','HALOLA','NANGKA','CHAN-HOM'],['VONGFONG','NAKRI','HALONG','NEOGURI'],
                  ['DANAS','KONG-REY','LEEPI']]
typoon_year_list=[2022,2021,2020,2019,2018,2017,2016,2015,2014,2013]

total_typoon=[]
for ci,c_yr in enumerate(typoon_year_list):
    yr_code=str(c_yr)[2:]
    print(yr_code)
    yr_typoon=typoon_name_list[ci]
    for c_ty in yr_typoon:
        print(c_ty)
        cnt_data=get_typoon_info(yr_code,c_ty)
        total_typoon.append([yr_code,c_ty,cnt_data])
        
        # break

#knot to m/s (*0.51444)

import pickle

typoon_file='typoon_info.pkl'
with open(typoon_file,'wb') as fp:
    pickle.dump(total_typoon,fp)   



    