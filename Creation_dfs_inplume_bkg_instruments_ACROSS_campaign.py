#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 31 15:17:45 2024

@author: velazqueza
"""

### -------------- This code belongs to the most recient versions of the codes for ACROSS----------- ##
### Date of creation: 31/07/2024

### *-*- Objective: discriminate the conditions "in_plume" vs "Background" -*-*###

###---------------------------------------* Importation of modules *--------------------------------------------##
import glob
import os
import numpy as np
import string
#import datetime as dt
#import datetime
from datetime import date, datetime
import pandas as pd
import netCDF4
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import curve_fit

from scipy.stats import linregress
from sklearn.linear_model import LinearRegression

###*-*- a. Modelo de regresion lineal simple -*-* ###
def affine_free(x,a,b):
    return a*x+b

def affine(x,a):
    return a*x

###---------------------------------------* Importation of MERGED_dfs (created with: Marge_dataframe_and_save_1min) *--------------------------------------------##

dir_path = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/'#/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Dataframes/Merged_1min/'
dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/'

F25=pd.read_csv(dir_path+'F25_merged_1min.csv')
F26=pd.read_csv(dir_path+'F26_merged_1min.csv')
F28=pd.read_csv(dir_path+'F28_merged_1min.csv')
F29=pd.read_csv(dir_path+'F29_merged_1min.csv')
F30=pd.read_csv(dir_path+'F30_merged_1min.csv')
F31=pd.read_csv(dir_path+'F31_merged_1min.csv')
F32=pd.read_csv(dir_path+'F32_merged_1min.csv')
F33=pd.read_csv(dir_path+'F33_merged_1min.csv')
F34=pd.read_csv(dir_path+'F34_merged_1min.csv')
F35=pd.read_csv(dir_path+'F35_merged_1min.csv')
F36=pd.read_csv(dir_path+'F36_merged_1min.csv')

F25['TIME']=pd.to_datetime(F25['TIME'], format='%Y-%m-%d %H:%M:%S')
F26['TIME']=pd.to_datetime(F26['TIME'], format='%Y-%m-%d %H:%M:%S')
F28['TIME']=pd.to_datetime(F28['TIME'], format='%Y-%m-%d %H:%M:%S')
F29['TIME']=pd.to_datetime(F29['TIME'], format='%Y-%m-%d %H:%M:%S')
F30['TIME']=pd.to_datetime(F30['TIME'], format='%Y-%m-%d %H:%M:%S')
F31['TIME']=pd.to_datetime(F31['TIME'], format='%Y-%m-%d %H:%M:%S')
F32['TIME']=pd.to_datetime(F32['TIME'], format='%Y-%m-%d %H:%M:%S')
F33['TIME']=pd.to_datetime(F33['TIME'], format='%Y-%m-%d %H:%M:%S')
F34['TIME']=pd.to_datetime(F34['TIME'], format='%Y-%m-%d %H:%M:%S')
F35['TIME']=pd.to_datetime(F35['TIME'], format='%Y-%m-%d %H:%M:%S')
F36['TIME']=pd.to_datetime(F36['TIME'], format='%Y-%m-%d %H:%M:%S')


##*-*-*-*-*--------------- Selecting the times of in_plume -------------------*-*-*-*-*###

df = [F25,F26,F28,F29,F30,F31,F32,F33,F34,F35,F36]
#df = [F25_avg,F26_avg,F28_avg,F29_avg,F30_avg,F31_avg,F32_avg,F33_avg,F34_avg,F35_avg,F36_avg]
#stop
Plume_F25 = []
Bkg_F25 = []
Plume_F26 = []
Bkg_F26 = []
Plume_F28 = []
Bkg_F28 = []
Plume_F29 = []
Bkg_F29 = []
Plume_F30 = []
Bkg_F30 = []
Plume_F31 = []
Bkg_F31 = []
Plume_F32 = []
Bkg_F32 = []
Plume_F33 = []
Bkg_F33 = []
Plume_F34 = []
Bkg_F34 = []
Plume_F35 = []
Bkg_F35 = []
Plume_F36 = []
Bkg_F36 = []


# ###-------------------- OA: BC ratio -----------------------###
# list_exc_co=[]
# Ratio_BC_CO_exc = []
# rsquared=[]
# BC_COexc_co_plume = []
# xx=np.arange(0,100)
# vols = ['F25','F26','F28','F29','F30','F31','F32','F33','F34','F35','F36']
# colors = ['green','black','magenta','blue','red','orangered','indigo','yellow','olive','pink','cyan']

# fig1, ax = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.18, bottom=0.20, right = 0.90, top=0.85, wspace=0, hspace=0)

# fig2, ax2 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.18, bottom=0.20, right = 0.90, top=0.85, wspace=0, hspace=0)

# j=0

# for dataframe in df:
    
#     if 'Org' in dataframe.columns:
        
#         ##**** plume*****###
#         x=dataframe['BC']
#         y=dataframe['Org']
        
#         mask_plume = ~np.isnan(x) & ~np.isnan(y)
#         x_clean = x[mask_plume]
#         y_clean = y[mask_plume]
        
#         slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
#         #y_pred_plume2 = slope * x_clean + intercept
        
#         popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
#         #print(*popt_a)
        
#         ### Excess calculation ##
#         exc_co_plume = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
#         print('ΔBC : ', exc_co_plume)
        
#         list_exc_co.append(exc_co_plume)
#         rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))
        
#         ax.scatter(x_clean, y_clean, color= colors[j],label=vols[j])#label='Datos', alpha=0.7, color='blue')
#         ax.plot(x_clean, affine_free(x_clean, *popt_a), color= colors[j], label=f'Fit: y={popt_a[0]:.2f}x + {popt_a[1]:.2f}')
        
#         ###----------------------------------------------####
#         BC_COexc_co_plume = y_clean/(x_clean-exc_co_plume)
#         Ratio_BC_CO_exc.append(BC_COexc_co_plume.mean())
        
#         x_plume = x_clean-exc_co_plume
#         y_plume = y_clean
        
#         popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
#         #print(*popt_a_plume)
        
#         ax2.plot(x_plume, y_plume, 'o', color= colors[j],label=vols[j])
#         ax2.plot(xx, popt_a_plume*xx, '-', color= colors[j], label=f'y={popt_a_plume[0]:.2f}')#& Rsquared:{r_value_plume:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
        
#     j=j+1

# ax2.legend()
# ax.legend()
# ax.set_ylabel('OA')
# ax.set_xlabel('BC')
# ax2.set_xlim(0,2.5)
# ax2.set_ylim(0,10)
# ax2.set_ylabel('OA')
# ax2.set_xlabel('ΔBC')

# stop


# %% ##****----------------------------- a. In plume with moving treshold----------------######

for j in range(len(df)):
    if j==0:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 6, 18, 11, 23, 34)) & (Fx['TIME'] <=  datetime(2022, 6, 18, 12, 0, 0))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 6, 18, 12, 0, 1)) & (Fx['TIME'] <=  datetime(2022, 6, 18, 12, 19, 48))]
        peak3 = Fx[(Fx['TIME'] >= datetime(2022, 6, 18, 12, 19, 49)) & (Fx['TIME'] <=  datetime(2022, 6, 18, 12, 49, 19))]
        peak4 = Fx[(Fx['TIME'] >= datetime(2022, 6, 18, 13, 26, 35)) & (Fx['TIME'] <=  datetime(2022, 6, 18, 13, 48, 42))]
        
        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        df_plume_peak3 = peak3.iloc[np.where(peak3['BC']>peak3['BC'].quantile(q=0.75))]
        df_plume_peak4 = peak4.iloc[np.where(peak4['BC']>peak4['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        df_bkg_peak3 = peak3.iloc[np.where(peak3['BC']<peak3['BC'].quantile(q=0.25))]
        df_bkg_peak4 = peak4.iloc[np.where(peak4['BC']<peak4['BC'].quantile(q=0.25))]
        
        Plume_F25 = pd.concat([df_plume_peak1, df_plume_peak2, df_plume_peak3, df_plume_peak4], ignore_index=True)
        Plume_F25.sort_values(by='TIME', inplace=True)
        Plume_F25.reset_index(drop=True, inplace=True)
        
        Bkg_F25 = pd.concat([df_bkg_peak1, df_bkg_peak2, df_bkg_peak3, df_bkg_peak4], ignore_index=True)
        Bkg_F25.sort_values(by='TIME', inplace=True)
        Bkg_F25.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F25.to_csv(dir_path_save_dfs+'F25_inplume.csv', sep = '\t',index=False)
        Bkg_F25.to_csv(dir_path_save_dfs+'F25_background.csv', sep = '\t',index=False)
        
    if j==1:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 6, 21, 13, 11, 13)) & (Fx['TIME'] <=  datetime(2022, 6, 21, 13, 35, 50))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 6, 21, 13, 35, 51)) & (Fx['TIME'] <=  datetime(2022, 6, 21, 14, 6, 12))]
        peak3 = Fx[(Fx['TIME'] >= datetime(2022, 6, 21, 14, 6, 13)) & (Fx['TIME'] <=  datetime(2022, 6, 21, 14, 28, 15))]
        peak4 = Fx[(Fx['TIME'] >= datetime(2022, 6, 21, 14, 28, 16)) & (Fx['TIME'] <=  datetime(2022, 6, 21, 14, 35, 42))]
        peak5 = Fx[(Fx['TIME'] >= datetime(2022, 6, 21, 14, 36, 43)) & (Fx['TIME'] <=  datetime(2022, 6, 21, 14, 57, 39))]

        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        df_plume_peak3 = peak3.iloc[np.where(peak3['BC']>peak3['BC'].quantile(q=0.75))]
        df_plume_peak4 = peak4.iloc[np.where(peak4['BC']>peak4['BC'].quantile(q=0.75))]
        df_plume_peak5 = peak5.iloc[np.where(peak5['BC']>peak5['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        df_bkg_peak3 = peak3.iloc[np.where(peak3['BC']<peak3['BC'].quantile(q=0.25))]
        df_bkg_peak4 = peak4.iloc[np.where(peak4['BC']<peak4['BC'].quantile(q=0.25))]
        df_bkg_peak5 = peak5.iloc[np.where(peak5['BC']<peak5['BC'].quantile(q=0.25))]
        
        Plume_F26 = pd.concat([df_plume_peak1, df_plume_peak2, df_plume_peak3, df_plume_peak4, df_plume_peak5], ignore_index=True)
        Plume_F26.sort_values(by='TIME', inplace=True)
        Plume_F26.reset_index(drop=True, inplace=True)

        Bkg_F26 = pd.concat([df_bkg_peak1, df_bkg_peak2, df_bkg_peak3, df_bkg_peak4, df_bkg_peak5], ignore_index=True)
        Bkg_F26.sort_values(by='TIME', inplace=True)
        Bkg_F26.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F26.to_csv(dir_path_save_dfs+'F26_inplume.csv', sep = '\t',index=False)
        Bkg_F26.to_csv(dir_path_save_dfs+'F26_background.csv', sep = '\t',index=False)

    if j==2:
        Fx=df[j]
        df_peaks_time=pd.read_csv('/home/velazqueza/ACROSS_spyder/SP2/Alejandra_scripts/Modes/vol_28_timepeaks.csv',sep=',')
        start_df = pd.to_datetime(df_peaks_time['StartTime'], format='%Y-%m-%d %H:%M:%S')
        end_df = pd.to_datetime(df_peaks_time['EndTime'], format='%Y-%m-%d %H:%M:%S')
        
        peak1 = Fx[(Fx['TIME'] >= start_df[0]) & (Fx['TIME'] <=  end_df[0])]#A**
        peak2 = Fx[(Fx['TIME'] >= start_df[1]) & (Fx['TIME'] <=  end_df[1])]#B
        peak3 = Fx[(Fx['TIME'] >= start_df[2]) & (Fx['TIME'] <=  end_df[2])]#C
        peak4 = Fx[(Fx['TIME'] >= start_df[3]) & (Fx['TIME'] <=  end_df[3])]#D**
        peak5 = Fx[(Fx['TIME'] >= start_df[4]) & (Fx['TIME'] <=  end_df[4])]#E
        peak6 = Fx[(Fx['TIME'] >= start_df[5]) & (Fx['TIME'] <=  end_df[5])]#F
        peak7 = Fx[(Fx['TIME'] >= start_df[6]) & (Fx['TIME'] <=  end_df[6])]#G**
        
        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        df_plume_peak3 = peak3.iloc[np.where(peak3['BC']>peak3['BC'].quantile(q=0.75))]
        df_plume_peak4 = peak4.iloc[np.where(peak4['BC']>peak4['BC'].quantile(q=0.75))]
        df_plume_peak5 = peak5.iloc[np.where(peak5['BC']>peak5['BC'].quantile(q=0.75))]
        df_plume_peak6 = peak6.iloc[np.where(peak6['BC']>peak6['BC'].quantile(q=0.75))]
        df_plume_peak7 = peak7.iloc[np.where(peak7['BC']>peak7['BC'].quantile(q=0.75))]

        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        df_bkg_peak3 = peak3.iloc[np.where(peak3['BC']<peak3['BC'].quantile(q=0.25))]
        df_bkg_peak4 = peak4.iloc[np.where(peak4['BC']<peak4['BC'].quantile(q=0.25))]
        df_bkg_peak5 = peak5.iloc[np.where(peak5['BC']<peak5['BC'].quantile(q=0.25))]
        df_bkg_peak6 = peak6.iloc[np.where(peak6['BC']<peak6['BC'].quantile(q=0.25))]
        df_bkg_peak7 = peak7.iloc[np.where(peak7['BC']<peak7['BC'].quantile(q=0.25))]
        
        Plume_F28 = pd.concat([df_plume_peak1, df_plume_peak2, df_plume_peak3, df_plume_peak4, df_plume_peak5, df_plume_peak6, df_plume_peak7], ignore_index=True)
        Plume_F28.sort_values(by='TIME', inplace=True)
        Plume_F28.reset_index(drop=True, inplace=True)

        Bkg_F28 = pd.concat([df_bkg_peak1, df_bkg_peak2, df_bkg_peak3, df_bkg_peak4, df_bkg_peak5, df_bkg_peak6, df_bkg_peak7], ignore_index=True)
        Bkg_F28.sort_values(by='TIME', inplace=True)
        Bkg_F28.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F28.to_csv(dir_path_save_dfs+'F28_inplume.csv', sep = '\t',index=False)
        Bkg_F28.to_csv(dir_path_save_dfs+'F28_background.csv', sep = '\t',index=False)
        
    if j==3:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 6, 25, 11, 5, 21)) & (Fx['TIME'] <=  datetime(2022, 6, 25, 11, 32, 46))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 6, 25, 11, 32, 47)) & (Fx['TIME'] <=  datetime(2022, 6, 25, 11, 59, 4))]
       
        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        
        Plume_F29 = pd.concat([df_plume_peak1, df_plume_peak2], ignore_index=True)
        Plume_F29.sort_values(by='TIME', inplace=True)
        Plume_F29.reset_index(drop=True, inplace=True)
        
        Bkg_F29 = pd.concat([df_bkg_peak1, df_bkg_peak2], ignore_index=True)
        Bkg_F29.sort_values(by='TIME', inplace=True)
        Bkg_F29.reset_index(drop=True, inplace=True)
       
        ## --Saving the dfs-- ##
        Plume_F29.to_csv(dir_path_save_dfs+'F29_inplume.csv', sep = '\t',index=False)
        Bkg_F29.to_csv(dir_path_save_dfs+'F29_background.csv', sep = '\t',index=False)
     
    if j==4:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 6, 27, 11, 12, 17)) & (Fx['TIME'] <=  datetime(2022, 6, 27, 11, 41, 37))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 6, 27, 11, 41, 38)) & (Fx['TIME'] <=  datetime(2022, 6, 27, 12, 0, 36))]
        peak3 = Fx[(Fx['TIME'] >= datetime(2022, 6, 27, 12, 0, 37)) & (Fx['TIME'] <=  datetime(2022, 6, 27, 12, 38, 4))]
        peak4 = Fx[(Fx['TIME'] >= datetime(2022, 6, 27, 12, 0, 5)) & (Fx['TIME'] <=  datetime(2022, 6, 27, 12, 59, 39))]

        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        df_plume_peak3 = peak3.iloc[np.where(peak3['BC']>peak3['BC'].quantile(q=0.75))]
        df_plume_peak4 = peak4.iloc[np.where(peak4['BC']>peak4['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        df_bkg_peak3 = peak3.iloc[np.where(peak3['BC']<peak3['BC'].quantile(q=0.25))]
        df_bkg_peak4 = peak4.iloc[np.where(peak4['BC']<peak4['BC'].quantile(q=0.25))]
        
        Plume_F30 = pd.concat([df_plume_peak1, df_plume_peak2, df_plume_peak3, df_plume_peak4], ignore_index=True)
        Plume_F30.sort_values(by='TIME', inplace=True)
        Plume_F30.reset_index(drop=True, inplace=True)
        
        Bkg_F30 = pd.concat([df_bkg_peak1, df_bkg_peak2, df_bkg_peak3, df_bkg_peak4], ignore_index=True)
        Bkg_F30.sort_values(by='TIME', inplace=True)
        Bkg_F30.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F30.to_csv(dir_path_save_dfs+'F30_inplume.csv', sep = '\t',index=False)
        Bkg_F30.to_csv(dir_path_save_dfs+'F30_background.csv', sep = '\t',index=False)
    
    if j==5:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 6, 28, 11, 8, 6)) & (Fx['TIME'] <=  datetime(2022, 6, 28, 11, 30, 0))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 6, 28, 11, 30, 1)) & (Fx['TIME'] <=  datetime(2022, 6, 28, 11, 50, 59))]

        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        
        Plume_F31 = pd.concat([df_plume_peak1, df_plume_peak2], ignore_index=True)
        Plume_F31.sort_values(by='TIME', inplace=True)
        Plume_F31.reset_index(drop=True, inplace=True)
        
        Bkg_F31 = pd.concat([df_bkg_peak1, df_bkg_peak2], ignore_index=True)
        Bkg_F31.sort_values(by='TIME', inplace=True)
        Bkg_F31.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F31.to_csv(dir_path_save_dfs+'F31_inplume.csv', sep = '\t',index=False)
        Bkg_F31.to_csv(dir_path_save_dfs+'F31_background.csv', sep = '\t',index=False)
    
    if j==6:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 6, 29, 11, 7, 51)) & (Fx['TIME'] <=  datetime(2022, 6, 29, 12, 7, 33))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 6, 29, 12, 7, 34)) & (Fx['TIME'] <=  datetime(2022, 6, 29, 12, 40, 18))]
        
        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        
        Plume_F32 = pd.concat([df_plume_peak1, df_plume_peak2], ignore_index=True)
        Plume_F32.sort_values(by='TIME', inplace=True)
        Plume_F32.reset_index(drop=True, inplace=True)
        
        Bkg_F32 = pd.concat([df_bkg_peak1, df_bkg_peak2], ignore_index=True)
        Bkg_F32.sort_values(by='TIME', inplace=True)
        Bkg_F32.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F32.to_csv(dir_path_save_dfs+'F32_inplume.csv', sep = '\t',index=False)
        Bkg_F32.to_csv(dir_path_save_dfs+'F32_background.csv', sep = '\t',index=False)

    if j==7:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 7, 1, 11, 10, 37)) & (Fx['TIME'] <=  datetime(2022, 7, 1, 11, 43, 13))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 7, 1, 11, 36, 41)) & (Fx['TIME'] <=  datetime(2022, 7, 1, 12, 9, 7))]
        peak3 = Fx[(Fx['TIME'] >= datetime(2022, 7, 1, 12, 9, 8)) & (Fx['TIME'] <=  datetime(2022, 7, 1, 12, 47, 55))]
        peak4 = Fx[(Fx['TIME'] >= datetime(2022, 7, 1, 12, 47, 56)) & (Fx['TIME'] <=  datetime(2022, 7, 1, 13, 26, 59))]
                
        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        df_plume_peak3 = peak3.iloc[np.where(peak3['BC']>peak3['BC'].quantile(q=0.75))]
        df_plume_peak4 = peak4.iloc[np.where(peak4['BC']>peak4['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        df_bkg_peak3 = peak3.iloc[np.where(peak3['BC']<peak3['BC'].quantile(q=0.25))]
        df_bkg_peak4 = peak4.iloc[np.where(peak4['BC']<peak4['BC'].quantile(q=0.25))]
        
        Plume_F33 = pd.concat([df_plume_peak1, df_plume_peak2, df_plume_peak3, df_plume_peak4], ignore_index=True)
        Plume_F33.sort_values(by='TIME', inplace=True)
        Plume_F33.reset_index(drop=True, inplace=True)
        
        Bkg_F33 = pd.concat([df_bkg_peak1, df_bkg_peak2, df_bkg_peak3, df_bkg_peak4], ignore_index=True)
        Bkg_F33.sort_values(by='TIME', inplace=True)
        Bkg_F33.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F33.to_csv(dir_path_save_dfs+'F33_inplume.csv', sep = '\t',index=False)
        Bkg_F33.to_csv(dir_path_save_dfs+'F33_background.csv', sep = '\t',index=False)

    if j==8:        
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 7, 2, 11, 54, 50)) & (Fx['TIME'] <=  datetime(2022, 7, 2, 12, 34, 34))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 7, 2, 12, 34, 35)) & (Fx['TIME'] <=  datetime(2022, 7, 2, 13, 21, 59))]         
    
        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        
        Plume_F34 = pd.concat([df_plume_peak1, df_plume_peak2], ignore_index=True)
        Plume_F34.sort_values(by='TIME', inplace=True)
        Plume_F34.reset_index(drop=True, inplace=True)
        
        Bkg_F34 = pd.concat([df_bkg_peak1, df_bkg_peak2], ignore_index=True)
        Bkg_F34.sort_values(by='TIME', inplace=True)
        Bkg_F34.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F34.to_csv(dir_path_save_dfs+'F34_inplume.csv', sep = '\t',index=False)
        Bkg_F34.to_csv(dir_path_save_dfs+'F34_background.csv', sep = '\t',index=False)

    if j==9:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 7, 4, 11, 26, 6)) & (Fx['TIME'] <=  datetime(2022, 7, 4, 12, 15, 1))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 7, 4, 12, 15, 2)) & (Fx['TIME'] <=  datetime(2022, 7, 4, 13, 1, 59))]

        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        
        Plume_F35 = pd.concat([df_plume_peak1, df_plume_peak2], ignore_index=True)
        Plume_F35.sort_values(by='TIME', inplace=True)
        Plume_F35.reset_index(drop=True, inplace=True)
        
        Bkg_F35 = pd.concat([df_bkg_peak1, df_bkg_peak2], ignore_index=True)
        Bkg_F35.sort_values(by='TIME', inplace=True)
        Bkg_F35.reset_index(drop=True, inplace=True)
        
        ## --Saving the dfs-- ##
        Plume_F35.to_csv(dir_path_save_dfs+'F35_inplume.csv', sep = '\t',index=False)
        Bkg_F35.to_csv(dir_path_save_dfs+'F35_background.csv', sep = '\t',index=False)

    if j==10:
        Fx=df[j]
        peak1 = Fx[(Fx['TIME'] >= datetime(2022, 7, 5, 11, 3, 48)) & (Fx['TIME'] <=  datetime(2022, 7, 5, 11, 43, 13))]
        peak2 = Fx[(Fx['TIME'] >= datetime(2022, 7, 5, 11, 43, 14)) & (Fx['TIME'] <=  datetime(2022, 7, 5, 12, 18, 59))]

        df_plume_peak1 = peak1.iloc[np.where(peak1['BC']>peak1['BC'].quantile(q=0.75))]
        df_plume_peak2 = peak2.iloc[np.where(peak2['BC']>peak2['BC'].quantile(q=0.75))]
        
        df_bkg_peak1 = peak1.iloc[np.where(peak1['BC']<peak1['BC'].quantile(q=0.25))]
        df_bkg_peak2 = peak2.iloc[np.where(peak2['BC']<peak2['BC'].quantile(q=0.25))]
        
        Plume_F36 = pd.concat([df_plume_peak1, df_plume_peak2], ignore_index=True)
        Plume_F36.sort_values(by='TIME', inplace=True)
        Plume_F36.reset_index(drop=True, inplace=True)
        
        Bkg_F36 = pd.concat([df_bkg_peak1, df_bkg_peak2], ignore_index=True)
        Bkg_F36.sort_values(by='TIME', inplace=True)
        Bkg_F36.reset_index(drop=True, inplace=True)             

        ## --Saving the dfs-- ##
        Plume_F36.to_csv(dir_path_save_dfs+'F36_inplume.csv', sep = '\t',index=False)
        Bkg_F36.to_csv(dir_path_save_dfs+'F36_background.csv', sep = '\t',index=False)


# fig = plt.figure(figsize=(6.5,5))
# ax=plt.subplot(111)
# ax.set_title(label=r'In plume vs Bkg conditons')
# ax.plot(F28['TIME'],F28['BC'],'k',label='All')
# #ax.plot(F36_avg['TIME'],F36_avg['BC'],'k',label='All')
# ax.plot(Plume_F28['TIME'],Plume_F28['BC'],'.r',label='Plume')
# #ax.plot(F28_test['TIME'],F28_test['BC'],'*m',label='Previous_plume_points')
# ax.plot(Bkg_F28['TIME'],Bkg_F28['BC'],'.b',label='Bkg')
# ax.plot(Plume_F36['TIME'],Plume_F36['EXT_R']-Plume_F36['SCAT_R'],'o')

model = LinearRegression()


###----------- To compare with the ones before -------- ####

### ---- 2. Import SP2 for BC in plume condicitons ---- ###
#previous_dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/Updated_15042024_10s/'## 10s
previous_dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/1min/'#'/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/1min/'## 1min
###'/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/10sec/'

dataframes_list = [F25, F26, F28, F29, F30, F31, F32, F33, F34, F35, F36]

dataframes_plumes_list = [Plume_F25, Plume_F26, Plume_F28, Plume_F29, Plume_F30, Plume_F31, Plume_F32, Plume_F33, Plume_F34, Plume_F35, Plume_F36]
names_list = ['F25_inplume','F26_inplume','F28_inplume','F29_inplume', 'F30_inplume', 'F31_inplume','F32_inplume','F33_inplume','F34_inplume','F35_inplume','F36_inplume']

dataframes_bkg_list = [Bkg_F25, Bkg_F26, Bkg_F28, Bkg_F29, Bkg_F30, Bkg_F31, Bkg_F32, Bkg_F33, Bkg_F34, Bkg_F35, Bkg_F36]
names_bkg_list = ['F25_background','F26_background','F28_background','F29_background', 'F30_background', 'F31_background','F32_background','F33_background','F34_background','F35_background','F36_background']

date_form = mdates.DateFormatter("%H:%M")
save_path_figs="/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/"


for name_plume, name_bkg, dataframes_plume, dataframes_bkgs, full_flight in zip(names_list, names_bkg_list, dataframes_plumes_list, dataframes_bkg_list, dataframes_list):
    print('----------------------------------------------')
    print('----Start of the loop for flight #: ', name_plume[0:3], '---')
    
    # Definir el DataFrame inicial para el merge
    df_plume_updated = dataframes_plume
    df_bkg_updated = dataframes_bkgs
    
    df_plume_previous = pd.read_csv(previous_dir_path_save_dfs + name_plume + '.csv',sep='\t')
    df_plume_previous['TIME'] = pd.to_datetime(df_plume_previous['TIME'], format='%Y-%m-%d %H:%M:%S')
    
    df_bkg_previous = pd.read_csv(previous_dir_path_save_dfs + name_bkg + '.csv',sep='\t')
    df_bkg_previous['TIME'] = pd.to_datetime(df_bkg_previous['TIME'], format='%Y-%m-%d %H:%M:%S')
    
    ###-------- Stats -------- ##
    
    print(' Full flight in 1min :',full_flight['BC'].describe())
    print('Plume conditions:',df_plume_updated['BC'].describe())
    print('Background conditions:',df_bkg_updated['BC'].describe())
    #print('----------------------------------------------')
    
    ###--------- Plotting in plume points check --------#####
    
    fig = plt.figure(figsize=(6.5,5))
    ax=plt.subplot(111)
    plt.subplots_adjust(left=0.085, bottom=0.09, right=0.65, top=0.75, wspace=0, hspace=0)
    ax.plot(full_flight['TIME'], full_flight['BC'],'k',label='Full flight')
    
    ax.plot(df_plume_updated['TIME'], df_plume_updated['BC'],'*', color='salmon',label='Updated Plume',markersize=15)
    ax.plot(df_plume_previous['TIME'], df_plume_previous['BC'],'.r',label='Previous plume',markersize=10)
    
    ax.plot(df_bkg_updated['TIME'], df_bkg_updated['BC'],'*', color = 'cyan',label='Updated Background',markersize=15)
    ax.plot(df_bkg_previous['TIME'], df_bkg_previous['BC'],'.b',label='Previous Background',markersize=10)
    ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
    ax.set_title(name_plume[0:3])
    ax.xaxis.set_major_formatter(date_form)
    
    #plt.savefig(os.path.join(save_path_figs + name_plume[0:3]+'Time_series_1min' +'.png'),transparent=True)
    
    ##----------- Organonitrates ------- ####
    # if 'ONs' in full_flight.columns:
    #     fig = plt.figure(figsize=(6.5,5))
    #     ax=plt.subplot(111)
    #     plt.subplots_adjust(left=0.085, bottom=0.09, right=0.65, top=0.75, wspace=0, hspace=0)
    #     ax.plot(full_flight['TIME'], full_flight['BC'],'.-k',label='BC')
        
    #     ax2 = ax.twinx()
    #     ax2.plot(full_flight['TIME'], full_flight['ONs'],'.-r',label='Organo Nitrates')
    #     ax2.set_title(name_plume[0:3])
    #     ax2.xaxis.set_major_formatter(date_form)
    
    ### -------- Absorpiton in plume points check -----------###
    
    # fig = plt.figure(figsize=(6.5,5))
    # ax=plt.subplot(111)
    # plt.subplots_adjust(left=0.085, bottom=0.09, right=0.65, top=0.75, wspace=0, hspace=0)
    # ax.plot(full_flight['TIME'], full_flight['BC'],'.-k',label='BC')
    
    # ax2 = ax.twinx()
    # ax2.plot(full_flight['TIME'], full_flight['EXT_R']-full_flight['SCAT_R'],'.-r',label='Absorption 630nm')
    
    # # fig = plt.figure(figsize=(6.5,5))
    # # ax=plt.subplot(111)
    # # plt.subplots_adjust(left=0.085, bottom=0.09, right=0.65, top=0.75, wspace=0, hspace=0)
    # # ax.plot(full_flight['TIME'], full_flight['EXT_R']-full_flight['SCAT_R'],'k',label='Full flight')
    
    # # ax.plot(df_plume_updated['TIME'], df_plume_updated['EXT_R']-df_plume_updated['SCAT_R'],'*', color='salmon',label='Updated Plume',markersize=15)
    # # #ax.plot(df_plume_previous['TIME'], df_plume_previous['EXT_R']-df_plume_previous['SCAT_R'],'.r',label='Previous plume',markersize=10)
    
    # # ax.plot(df_bkg_updated['TIME'], df_bkg_updated['EXT_R']-df_bkg_updated['SCAT_R'],'*', color = 'cyan',label='Updated Background',markersize=15)
    # # #ax.plot(df_bkg_previous['TIME'], df_bkg_previous['EXT_R'],'.b',label='Previous Background',markersize=10)
    # # ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
    # ax.set_title(name_plume[0:3])
    # ax.xaxis.set_major_formatter(date_form)
    
    ### -------- Testing plume conditions trhesold -----------###
    
    # plume_peaks = full_flight.iloc[np.where(full_flight['BC']>full_flight['BC'].quantile(q=0.75))]
    # bkg_peaks = full_flight.iloc[np.where(full_flight['BC']<full_flight['BC'].quantile(q=0.25))]
    
    # fig = plt.figure(figsize=(6.5,5))
    # ax=plt.subplot(111)
    # plt.subplots_adjust(left=0.085, bottom=0.09, right=0.65, top=0.75, wspace=0, hspace=0)
    # ax.plot(full_flight['TIME'], full_flight['BC'],'.-k',label='Full flight')
    # ax.plot(plume_peaks['TIME'], plume_peaks['BC'],'.r',label='testing_plume')
    # ax.plot(bkg_peaks['TIME'], bkg_peaks['BC'],'.b',label='testing_background')
    # ax.set_title(name_plume[0:3])
    # ax.xaxis.set_major_formatter(date_form)
    
    ### --------- Quicklook for MAC with linear regression ---- ####
    # df = df_plume_updated.dropna()
    
    # x_plume = df[['BC']]
    # y_plume = df['EXT_R']-df['SCAT_R']
    # model.fit(x_plume,y_plume)
    # slope = model.coef_[0]
    # intercept = model.intercept_
    # y_predict = model.predict(x_plume)
    
    # fig = plt.figure(figsize=(6.5,5))
    # ax=plt.subplot(111)
    # ax.plot(df_plume_updated['BC'], df_plume_updated['ABS_R'],'*', color='salmon',label='Updated Plume',markersize=15)
    # ax.plot(df_bkg_updated['BC'], df_bkg_updated['ABS_R'],'.', color='blue',label='Updated Background',markersize=15)

    # # ax.plot(df_plume_updated['BC'], df_plume_updated['EXT_R']-df_plume_updated['SCAT_R'],'*', color='salmon',label='Updated Plume',markersize=15)
    # # ax.plot(df_bkg_updated['BC'], df_bkg_updated['EXT_R']-df_bkg_updated['SCAT_R'],'.', color='blue',label='Updated Background',markersize=15)
    # ax.set_title(name_plume[0:3])
    # #plt.plot(df['BC'], y_predict, color='red', label=f'Regresión lineal: y = {slope:.2f}x + {intercept:.2f}')
    # #plt.ylim(0)
    # plt.legend()

# stop

# F25_test=pd.read_csv(previous_dir_path_save_dfs+'F25_inplume.csv',sep='\t')
# F25_test['TIME']=pd.to_datetime(F25_test['TIME'], format='%Y-%m-%d %H:%M:%S')

# F28_test=pd.read_csv(previous_dir_path_save_dfs+'F28_inplume.csv',sep='\t')
# F28_test['TIME']=pd.to_datetime(F28_test['TIME'], format='%Y-%m-%d %H:%M:%S')

# F32_test=pd.read_csv(previous_dir_path_save_dfs+'F32_inplume.csv',sep='\t')
# F32_test['TIME']=pd.to_datetime(F32_test['TIME'], format='%Y-%m-%d %H:%M:%S')

# fig = plt.figure(figsize=(6.5,5))
# ax=plt.subplot(111)
# ax.set_title(label=r'In plume vs Bkg conditons')
# ax.plot(F28['TIME'],F28['BC'],'k',label='All')
# #ax.plot(F36_avg['TIME'],F36_avg['BC'],'k',label='All')
# ax.plot(Plume_F28['TIME'],Plume_F28['BC'],'.r',label='Plume',markersize=15)
# ax.plot(F28_test['TIME'],F28_test['BC'],'*',color='cyan',label='Previous_plume_points')
# ax.plot(Bkg_F28['TIME'],Bkg_F28['BC'],'.b',label='Bkg')
# ax.legend()

# fig = plt.figure(figsize=(6.5,5))
# ax=plt.subplot(111)
# ax.set_title(label=r'In plume vs Bkg conditons')
# ax.plot(F32['TIME'],F32['BC'],'k',label='All')
# #ax.plot(F36_avg['TIME'],F36_avg['BC'],'k',label='All')
# ax.plot(Plume_F32['TIME'],Plume_F32['BC'],'.r',label='Plume',markersize=15)
# ax.plot(F32_test['TIME'],F32_test['BC'],'*',color='cyan',label='Previous_plume_points')
# ax.plot(Bkg_F32['TIME'],Bkg_F32['BC'],'.b',label='Bkg')
# ax.legend()