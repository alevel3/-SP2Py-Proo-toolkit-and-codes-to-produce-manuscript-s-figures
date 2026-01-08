#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 26 16:47:16 2024

### Objetive: This code is adapted from Tinoruas et al. 2023 to treat the scattering signal of SP2 ###
###             The goal is to retrieve the delta T                               ###
### *Note*: This code should first apply the delay time method 
###
### Major modification!! -> the .sp2 files will be treated 1 by 1 which it seems to reduce the number of negative delta T

@author: velazqueza
"""

## *-*-* Import modules *-*-* ##

from scipy.signal import argrelextrema
import struct
import numpy as np
import datetime as dt
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib as mpl
#import os.path
from scipy.optimize import curve_fit
from scipy.stats import norm
import math as m
import pandas as pd
from glob import glob
import SP2_functions_traitement_rawdata_AVG_v3#SP2_functions_traitement_rawdata_AVG #SP2_fonctions_trt_data_brutes#/#This is for Inc
import SP2_fonctions_trt_data_brutes_scat_AVG_sx_26Sept2024
from scipy.signal import find_peaks
import seaborn as sns
import os
from pathlib import Path

### *-*-* Import the folder with the files *-*-* ###

foldernames = sorted(glob('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Tests_delay_LEO_methods/*'),reverse = False)
#foldernames=sorted(glob('/cnrm/mnpca/Campagnes/ACROSS/Recup_ACQUI/sp2_across/*' ),reverse=False)#'/cnrm/mnpca/Campagnes/hBC/observatoire/Base_Plateforme/2019/sp2/*'np.concatenate([glob(),glob('/sx/d0/data2/Data_Manip/hBC/observatoire/Base_Plateforme/2020/sp2/*'),glob('/sx/d0/data2/Data_Manip/hBC/observatoire/Base_Plateforme/2021/sp2/2021*')]))#+i) for i in np.unique(dates_trt.index.strftime("%Y%m%d").tolist())]))

all_df,all_nf=[],[]


##*-- Fixing the problem X100 x1000 x10001 ... x1009 x101 x1010 x1011---*##
def extract_numeric_part(filename):
    # Extract the numeric part by removing non-numeric characters and converting to an integer
    numeric_part = ''.join(filter(str.isdigit, filename))
    return int(numeric_part)


#a = '/cnrm/mnpca/Campagnes/ACROSS/Recup_ACQUI/sp2_across/20220623'
#filenames = sorted([i for i in glob.glob(a + '/*.sp2b') if os.stat(i).st_size != 0], key=extract_numeric_part)

### -------------------- Start the procedure in a loop --------------------------- ###

for a in foldernames[5:6]:#: when you wnat all

    now = datetime.now()
    print (now)
    print('The extraction of files will start for...')   
   
    print(a)
    
    print(a[-8:])
   
    year=a[-8:-4]
    #filenames=sorted([i for i in glob(a+'/*.sp2b') if os.stat(i).st_size!=0]) 
    
    ##*-- Fixing the problem X100 x1000 x10001 ... x1009 x101 x1010 x1011---*##
    filenames = sorted([i for i in glob(a + '/*.sp2b') if os.stat(i).st_size != 0], key=extract_numeric_part)
    
    for file in filenames[27:607]:## <--- put the files you are interest in F35 = [79:645] and F33 = [27:368] and F30 = [16:260] 1/5 and F29 = [11:90] 1/5 and F32 = [6:79] 1/5 and [79:524] 1/1 and F34 = [49:473] and F36 = [51:757] and F28 -> [10:1605] and F26 = [308:1939] 
        print('------------------------------------------------------')
        print('----> Starting file number: ',file,'<-----')
        # print('--------------------------------------------------')
        
        
        data_scatt,data_inc,data_split,time_stamp,flows_tot,date,flag_=SP2_fonctions_trt_data_brutes_scat_AVG_sx_26Sept2024.extract_time_depedant_scat_inc_split(file,a+'/',indiv=False)##-> indiv True 1/10 ACROSS -> 29 to 32 1/5#[0:20]#indiv=True/
        
        #stop
        
        # flows=np.concatenate(flows_tot) 
        df_tab_scat_hg =pd.DataFrame(np.concatenate([i for i in data_scatt if len(i)!=0]))
        df_tab_split_lg=pd.DataFrame(np.concatenate([i for i in data_split if len(i)!=0]))
        df_tab_inc_wb_lg=pd.DataFrame(np.concatenate([i for i in data_inc if len(i)!=0]))
        flag=pd.DataFrame(np.concatenate([i for i in flag_ if len(i)!=0]))
        time_stamp_tot=np.concatenate([i for i in time_stamp if len(i)!=0])
        
        #stop
        
        df_tab_scat_hg.drop(index = np.unique(np.concatenate((np.concatenate((np.where(df_tab_scat_hg[95]>-29000)[0],np.where(df_tab_scat_hg[1]>-29000)[0])),np.concatenate((np.where(df_tab_scat_hg[90]>-22000)[0],np.where(df_tab_scat_hg.idxmax(axis = 1)>60)[0]))))), inplace = True)###
        df_tab_scat_hg.drop(index =df_tab_scat_hg[(df_tab_scat_hg.max(axis = 1)>20000) ].index, inplace = True) #enleve les signaux saturés
        
        
        
        time_scat=[time_stamp_tot[i] for i in df_tab_scat_hg.index]
        flag=flag.loc[df_tab_scat_hg.index]
        # flows_sca=[flows[i] for i in df_tab_scat_hg.index]
        
           
        df_tab_split_lg=df_tab_split_lg.loc[df_tab_scat_hg.index]    
        
        #del time_stamp_tot,flows_tot,data_scatt,data_split,data_inc,time_stamp,flag_
        
        df_tab_scat_hg.reset_index(drop = True, inplace = True)
        
        # if np.nanmean(df_tab_scat_hg[:100].iloc[:,40])<np.nanmean(df_tab_scat_hg[:100].iloc[:,10]):
        #     print(': signal SCLG decroissant')
        #     stop
        # else : 
        #     print('signalok')
        # continue
        
        
        #### Baseline calculation ###
        
        threshold=22 ## based on signal raw peak
        df_tab_scat_hg=df_tab_scat_hg.sub(df_tab_scat_hg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
        df_tab_scat_hg[df_tab_scat_hg<0]=np.nan
        
        ###-------------------------------------------------------------------------------------------------##
        ##---- * Here you remove bad signals and calculate the baseline for INCENDENSCE signals & make nan the negative values * ---##
        ###-------------------------------------------------------------------------------------------------##
        
        ### 1st filter saturated signals ###
        idx_sat=np.where(df_tab_inc_wb_lg>=32500)
        df_tab_inc_wb_lg.drop(index = idx_sat[0], inplace = True)
        df_tab_inc_wb_lg.reset_index(drop = True, inplace = True)
        
        
        # fig = plt.figure(figsize=(5,5))
        # ax=plt.subplot(111)
        # ax.set_title(label=r'1st filter: Saturated signals removed Broadband LG (inc_wb_lg)')
        # #for i in range(0,len(df_tab_scat_lg)):#ind_plot
        # #    axlg.plot(df_tab_scat_lg.iloc[i])#,label=i
        # for i in range(0,len(df_tab_inc_wb_lg)):#ind_plot
        #     ax.plot(df_tab_inc_wb_lg.iloc[i],alpha=0.5)#,label=i 
        
        
        
        ### 2nd filter Baseline calculation ###
        threshold=30
        df_tab_inc_wb_lg=df_tab_inc_wb_lg.sub(df_tab_inc_wb_lg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
        df_tab_inc_wb_lg[df_tab_inc_wb_lg<0]=np.nan
        
        # fig = plt.figure(figsize=(5,5))
        # ax=plt.subplot(111)
        # ax.set_title(label=r'2nd filter: Baseline signals Broadband HG (inc_wb_hg)')
        # #for i in range(0,len(df_tab_scat_lg)):#ind_plot
        # #    axlg.plot(df_tab_scat_lg.iloc[i])#,label=i
        # for i in range(0,len(df_tab_inc_wb_lg)):#ind_plot
        #     ax.plot(df_tab_inc_wb_lg.iloc[i],alpha=0.5)#,label=i 
        
        
        
        ### Traitement des pics d' incandescence max et enlève les signaux négligeables, cad dont le max est <400  ou 40 ##?
           
        df_tab_inc_wb_lg[df_tab_inc_wb_lg.max(axis = 1)<80]=np.nan#44.6 => 70 nm et selon raatinaiken on a un range de 70à 740 nm (0.3 fg à 380 fg)
        df_tab_inc_wb_lg[(df_tab_inc_wb_lg.idxmax(axis = 1)<25)|(df_tab_inc_wb_lg.idxmax(axis = 1)>70)]=np.nan
        
        time_inc=[time_stamp_tot[i] for i in df_tab_inc_wb_lg.index]    
        
        
        del time_stamp_tot,flows_tot,data_scatt,data_split,data_inc,time_stamp,flag_
        
        ###-------Criteria to clean the signals that doesn't work in LEO fit ------#####
        
        # df_tab_inc_wb_lg = df_tab_inc_wb_lg[df_tab_inc_wb_lg>=1000]
        # df_tab_scat_hg = df_tab_scat_hg[df_tab_scat_hg>=1000]
        
        ###------------------------------------------------------------------------####
        
        # fig = plt.figure(figsize=(8,8))
        # ax = plt.subplot(111)
        # ax.set_title(label=r'All signals')
        # plt.ylabel('Hpeak Scat (LG)',size=12)
        # plt.xlabel('# point',size=12)
        # ax2 = ax.twinx() 
        # for i in range(0,len(df_tab_scat_hg)):#ind_plot
        #     # fig = plt.figure(figsize=(8,8))
        #     # ax=plt.subplot(111)
        #     # ax.set_title(label=r'BC-cointing particles')
        #     # plt.ylabel('Hpeak Scat (HG)',size=12)
        #     # plt.xlabel('# point',size=12)
        #     ax.plot(df_tab_inc_wb_lg.iloc[i],'r',alpha=0.5,label='Signal i')#,label=i
        #     ax.set_ylabel('Hpeak Inc (LG)',color = 'r',size=12)
        #     # ax2 = ax.twinx() 
        #     #ax.plot(Inc_BC.iloc[i],'r',alpha=0.5,label='Signal i')#,label=i
        #     ax2.plot(df_tab_scat_hg.iloc[i],'b',alpha=0.5,label='Signal i')
        #     ax2.set_ylabel('Hpeak Scat (LG)',color = 'b',size=12)
        
        now = datetime.now()
        print (now)
        print('The filtering process has finished and the allocation with time per Inc and Scat starts...')
        print('*-*-*-*')
        
        
        
        ###-------------------------------------------------------------------------------------------------##
        ##---- * Here you allocate the time for each parameter: scat or inc * ---##
        ###-------------------------------------------------------------------------------------------------##    
        
        df_tab_inc_wb_lg['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in time_inc]
        df_tab_inc_wb_lg.set_index('time',inplace=True)
        df_tab_inc_wb_lg=df_tab_inc_wb_lg[~df_tab_inc_wb_lg.index.duplicated(keep='first')]
    
        now = datetime.now()
        print (now)
        print('The Incandescence has finished')
        print('*-*-*-*')
            
        flag['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in time_scat]
        flag.set_index('time',inplace=True)
        flag=flag[~flag.index.duplicated(keep='first')]
        
        now = datetime.now()
        print (now)
        print('The Flag has finished')
        print('*-*-*-*')
        
        df_tab_scat_hg['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in time_scat]
        df_tab_scat_hg.set_index('time',inplace=True)
        df_tab_scat_hg=df_tab_scat_hg[~df_tab_scat_hg.index.duplicated(keep='first')]
        
        now = datetime.now()
        print (now)
        print('The Scattering has finished')
        print('*-*-*-*')
            
        df_tab_split_lg['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in time_scat]
        df_tab_split_lg.set_index('time',inplace=True)
        df_tab_split_lg=df_tab_split_lg[~df_tab_split_lg.index.duplicated(keep='first')]
        
        df_tab_split_lg=df_tab_split_lg.loc[df_tab_scat_hg.index]
        
        now = datetime.now()
        print (now)
        print('The Split has finished & the calculation of common Time will start...')
        print('*-*-*-*')
            
        
        ###-------------------------------------------------------------------------------------------------##
        ##---- * Here you calculate detla T and Hpeaks in common for both inc & scat * ---##
        ###-------------------------------------------------------------------------------------------------##
        
        common=list(set(list(df_tab_inc_wb_lg.dropna(how = 'all').index)).intersection(list(df_tab_scat_hg.dropna(how = 'all').index)))
        
        now = datetime.now()
        print (now)
        print('It has been created "common" time variable & is time to look for purly scattering signals...')
        print('*-*-*-*')
        
        
        Inc_BC=df_tab_inc_wb_lg.loc[common]
        Scat_BC=df_tab_scat_hg.loc[common]
        Split_BC=df_tab_split_lg.loc[common]
        
        max_peaks_scat = Scat_BC.idxmax(axis=1)
        max_peaks_inc = Inc_BC.idxmax(axis=1)
        
        all_peaks = (max_peaks_inc-max_peaks_scat)*0.4
        
        common_good = []
        common_NOT_good = []
        common_good_size = []
        
        peaks_common_all=[]
        peaks_common_size_good=[]
        peaks_common_positives=[]
        peaks_common_negatives=[]
        
        # for i in range(0,11):#ind_plot
        #     fig = plt.figure(figsize=(5,5))
        #     ax=plt.subplot(111)
        #     ax.plot(Inc_BC.iloc[i],'.-r')#,label=i
        #     ax.plot(Scat_BC.iloc[i],'.-b')
        
        
        for i in range(0,len(common)):
            
            peaks_common_all.append( (max_peaks_inc[i]-max_peaks_scat[i])*0.4 )
            
            if Inc_BC.iloc[i].count()>=8 and Scat_BC.iloc[i].count()>=8:#max:12
                #print('Enough points')
                peaks_common_size_good.append( (max_peaks_inc[i]-max_peaks_scat[i])*0.4 )
                common_good_size.append(common[i])
                
                if max_peaks_inc[i] >= max_peaks_scat[i]:
                    #print('Enough points and positives Hpeak values')
                    peaks_common_positives.append( (max_peaks_inc[i]-max_peaks_scat[i])*0.4 )
                    
                    # fig = plt.figure(figsize=(5,5))
                    # fig.subplots_adjust(right=0.75, bottom=0.1, top= 0.95)
                    # ax=plt.subplot(111)
                    # p1, = ax.plot(Inc_BC.iloc[i],'.-r')
                    
                    # ax_tiwx2 = ax.twinx()
                    # p2, = ax_tiwx2.plot(Scat_BC.iloc[i],'.-b')
                    
                    # ax_tiwx3 = ax.twinx()
                    # ax_tiwx3.spines.right.set_position(("axes",1.2))
                    # p3, = ax_tiwx3.plot(Split_BC.iloc[i],'.-g')
                    
                    # ax.spines["left"].set_edgecolor(p1.get_color())
                    # ax_tiwx2.spines["right"].set_edgecolor(p2.get_color())
                    # ax_tiwx3.spines["right"].set_edgecolor(p3.get_color())
                    
                    # ax.tick_params(axis='y', colors=p1.get_color())
                    # ax_tiwx2.tick_params(axis='y', colors=p2.get_color())
                    # ax_tiwx3.tick_params(axis='y', colors=p3.get_color())
                    
                    # plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Figures/20220705_f36/HG/Positives/Pos_'+str(i)+'.jpg')
                    # plt.close()
                    
                    common_good.append(common[i])
                    
                elif max_peaks_inc[i] < max_peaks_scat[i]:
                    #print('Enough points and negatives Hpeak values')
                    peaks_common_negatives.append( (max_peaks_inc[i]-max_peaks_scat[i])*0.4 )
                    
                    # fig = plt.figure(figsize=(5,5))
                    # fig.subplots_adjust(right=0.75, bottom=0.1, top= 0.95)
                    # ax=plt.subplot(111)
                    # p1, = ax.plot(Inc_BC.iloc[i],'.-r')
                    
                    # ax_tiwx2 = ax.twinx()
                    # p2, = ax_tiwx2.plot(Scat_BC.iloc[i],'.-b')
                    
                    # ax_tiwx3 = ax.twinx()
                    # ax_tiwx3.spines.right.set_position(("axes",1.2))
                    # p3, = ax_tiwx3.plot(Split_BC.iloc[i],'.-g')
                    
                    # ax.spines["left"].set_edgecolor(p1.get_color())
                    # ax_tiwx2.spines["right"].set_edgecolor(p2.get_color())
                    # ax_tiwx3.spines["right"].set_edgecolor(p3.get_color())
                    
                    # ax.tick_params(axis='y', colors=p1.get_color())
                    # ax_tiwx2.tick_params(axis='y', colors=p2.get_color())
                    # ax_tiwx3.tick_params(axis='y', colors=p3.get_color())
                    
                    # plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Figures/20220705_f36/HG/Negatives/Neg_'+str(i)+'.jpg')
                    # plt.close()
                    
                    common_NOT_good.append(common[i])
                
        
        df_peaks_common_all=pd.DataFrame(peaks_common_all)
        df_peaks_common_size_good= pd.DataFrame(peaks_common_size_good)
        
        
        if not common_good_size:
            
            print(f"'{file}' tiene 'common' vacío, saltando al siguiente archivo****!!")
            continue  # Salta al siguiente archivo
        
        ## *-* Signals purely scat (scat only)*-* ###
        
        df_tab_scat_only=df_tab_scat_hg.drop(index=common_good)##non-BC scatsignals
        df_tab_split_lg.reset_index(drop = True, inplace = True)
        
        t_split_lg=[np.argmax(df_tab_split_lg.iloc[a,20:60]>20) for a in df_tab_split_lg.index]#df_tab_split_lg.iloc[1][25:80][df_tab_split_lg.iloc[1][25:80]>70].index[df_tab_split_lg.loc[a,25:80][df_tab_split_lg.loc[a]>70].index[0] for a in df_tab_split_lg.index]
        df_tab_scat_hg['t_split']=t_split_lg   
        
        ################on prend seulement les signaux sans BC ################
        df_tab_scat_only=df_tab_scat_hg.drop(index=common_good).drop(columns='t_split')
        t_split_only=df_tab_scat_hg.drop(index=common_good)['t_split'].values#df_tab_scat_hg.drop(index=common).idxmax(axis=1)-
        
        
        now = datetime.now()
        print (now)
        print('The purely scattering signals has been looked in "df_scat_only"...')
        print('*-*-*-*')
        
        
        now = datetime.now()
        print (now)
        print('Searching for the 3 Max Hpeak in common time & calculating D and mass from Incandescence...')
        print('*-*-*-*')
        
        idx_inc=df_tab_inc_wb_lg.dropna(how = 'all').index    
        
        ###-------------------------------------- Delay method calculatiuon ---------------------------------------------###
        
        peaks_inc=SP2_functions_traitement_rawdata_AVG_v3.get_peaks_heigh_lg(df_tab_inc_wb_lg.loc[common_good].reset_index().drop(columns='time'))
        peaks_inc.rename(columns={"Height": "Height_inc"},inplace=True)
        peaks_inc.set_index(df_tab_inc_wb_lg.loc[common_good].index,inplace=True,drop=True)
        peaks_inc['pos_inc']=df_tab_inc_wb_lg.loc[common_good].idxmax(axis=1)
        
        # peaks_inc[peaks_inc['Height_inc']<50]=np.nan ###en dessous de 80 en incandescence
        SP2_fonctions_trt_data_brutes_scat_AVG_sx_26Sept2024.convert_peak_height_to_mass_lg_for_scat(peaks_inc)
        peaks_inc['D']=peaks_inc['mass_inc'].apply(lambda x:((6*x)/(m.pi*1.8*10**(-6)))**(1./3.))
        
            ######################MAJ###################
        #    df_tab_scat_hg['ind']=range(0,len(df_tab_scat_hg))
        #    flows_sca_f=[flows_sca[i] for i in df_tab_scat_hg.loc[common]['ind']]
        
        now = datetime.now()
        print (now)
        print('Searching for the 3 Max Hpeak in common time from Scattering and split...')
        print('*-*-*-*')    
        
        
        df_scat_hg_f=df_tab_scat_hg.loc[common_good]#.drop(columns=['ind'])    
        peak_height_sca=np.average(np.array([[df_scat_hg_f.drop(columns='t_split').iloc[a,b] for a,b in zip(range(0,len( df_scat_hg_f.drop(columns='t_split'))),(df_scat_hg_f.drop(columns='t_split').idxmax(axis=1)-1).values)],df_scat_hg_f.drop(columns='t_split').max(axis=1),[df_scat_hg_f.drop(columns='t_split').iloc[a,b] for a,b in zip(range(0,len( df_scat_hg_f)),(df_scat_hg_f.drop(columns='t_split').idxmax(axis=1)+1).values)]]), axis=0)
        peak_pos_sca=df_scat_hg_f.drop(columns='t_split').idxmax(axis=1)
        peaks_scat=pd.DataFrame({'pos_sca':peak_pos_sca,'Height_sca':peak_height_sca},index=df_scat_hg_f.index)
        
        #    ##########use calibration to convert peak height to scattering efficiency
        #    SP2_fonctions_trt_data_brutes.convert_peak_height_to_scat_eff(peaks_scat)
        #    ### use mie code to convert scattering efficiency to optical diameter
        #    SP2_fonctions_trt_data_brutes.convert_scat_eff_to_opt_diam(peaks_scat,core=False)
        
        
        del    peak_pos_sca, peak_height_sca
        
        # peaks_inc[peaks_inc['Height_inc']<50]=np.nan ###en dessous de 80 en incandescence
        # peaks_scat[peaks_scat['Height_sca']<2500]=np.nan ###en dessous de 150 en diffusion
        
        now = datetime.now()
        print (now)
        print('Making df_total with peaks from inc & scat to calculate detalt...')
        print('*-*-*-*')
        
        df_total=pd.concat([peaks_inc,peaks_scat,],axis=1).sort_index(axis = 0)#pd.concat([peaks_inc,peak_height_sca_v2],axis=1)all_=
        
        df_total['deltat']=round((df_total['pos_inc']-df_total['pos_sca'])*0.4,2)
        df_total['len']=1
    
        now = datetime.now()
        print (now)
        print('Detalt has been calculated and now is time to save the dataframe (df_total & df_f)...')
        print('*-*-*-*')        
        
        #ancienne version, avec les delay_time <0 comptés comme particules peu coatées
        coating_h=df_total['deltat'].apply(lambda x : 1 if x> 1.6 else 0).resample('H').sum()/df_total['len'].resample('H').sum()
        # coating_h=df_total[df_total['deltat']>0]['deltat'].apply(lambda x : 1 if x> 1.6 else 0).resample('H').sum()/df_total[df_total['deltat']>0]['len'].resample('H').sum()
        #df_total.drop(['len','mass_inc','Height_sca','Height_inc'],axis=1).to_csv('/sx/home/velazqueza/ACROSS_AVG/SP2/Output/Mixing_state/'+date.strftime('%Y%m%d')+'/'+date.strftime('%Y%m%d')+'_lg_red.csv',sep='\t')
        
        df_f=pd.DataFrame({'flag_neg':df_total['deltat'].apply(lambda x : 1 if x< -1.25 else 0).resample('H').sum()/df_total['len'].resample('H').sum().values,'flag_neg0':df_total['deltat'].apply(lambda x : 1 if x< 0 else 0).resample('H').sum()/df_total['len'].resample('H').sum().values,'nf':coating_h.values},index=coating_h.index)
        #df_f.to_csv('/sx/home/velazqueza/ACROSS_AVG/SP2/Output/Mixing_state/'+date.strftime('%Y%m%d')+'/'+date.strftime('%Y%m%d')+'_nflg_red.csv',sep='\t')
    
        del peaks_inc,peaks_scat
        df_total[df_total['mass_inc']<0.35]=np.nan
        #df_total['MF']=df_total['mass_inc']/((1/6)*np.pi*peak_height_sca_v2['Dwhole']**3*1.8*10**(-6))#### densité en microng par nm3
        df_total['flag']=flag
        
        
        all_nf.append(df_f)
        all_df.append(df_total)
        
        
        
    

test2 = pd.concat(all_nf)

test = pd.concat(all_df)

fig = plt.figure(figsize=(6.5,5))
plt.subplots_adjust(left=0.20, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
ax=plt.subplot(111)
# plt.hist(F36['deltat'][F36['deltat']>=0],bins=100,histtype='step',lw=3, color='blue')
# plt.hist(F36_hg['deltat'][F36_hg['deltat']>=0],bins=100,histtype='step',lw=3, color='red')

plt.hist(test['deltat'],density=True, bins=100,histtype='step',lw=3, color='green',label='F28')
# plt.hist(F28['deltat'],density=True, bins=100,histtype='step',lw=3, color='green',label='F28')

plt.xlim(xmin=-0,xmax=15)
plt.tick_params(axis = 'both', labelsize = 12)
plt.ylabel("Particle counts",size=12)
plt.title('HG (only positives)',fontsize=15)
plt.legend()

fig, ax = plt.subplots(figsize=(4, 4))  # 1 filas, 2 columnas
ax.plot(test['deltat'], '.')
ax.set_ylabel('ΔT')
