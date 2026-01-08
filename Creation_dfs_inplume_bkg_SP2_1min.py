#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 18 11:19:32 2024

@author: velazqueza
"""
### -------------- This code belongs to the most recient versions of the codes for ACROSS----------- ##
### Date of modification: 18/07/2024

### *-*- Objective: Create from BC concentration dfs with "in_plume" vs "Background" times -*-*###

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

from sklearn.linear_model import LinearRegression

### ---- 1. Import SP2 for BC ---- ###

dir_path = '/home/velazqueza/ACROSS_spyder/SP2/nc_files_creation/NC_files_AERIS_updated/Updated_21032024/'
#'/home/velazqueza/ACROSS_spyder/SP2/nc_files_creation/NC_files_AERIS_updated/Updated_15092023/'
#dir_path = '/sx/home/velazqueza/ACROSS_AVG/SP2/Output/NC_files_AERIS/Updated_15092023/'

dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/In_plume_bkg_BC/'

list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
file_type='*.nc'
dir_files = glob.glob(dir_path+file_type)# dir_files.append(glob.glob(dir_path+file_type))
dir_files = sorted(dir_files)

def lit_fichier_SP2(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    df['Tmp'] = nc.variables['time'][:]
    df['TIME'] = pd.to_datetime(df['Tmp'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')# redondear los segundos
    
    # df['LAT'] = nc.variables['latitude'][:]
    # df['LON'] = nc.variables['longitude'][:]
    # df['ALT'] = nc.variables['altitude'][:]
    
    df['BC'] = nc.variables['rBC_MassConc_corrected'][:]
    df['rBC_NumbConc_corrected'] = nc.variables['rBC_NumbConc_corrected'][:]
    df['rBC_MassConc'] = nc.variables['rBC_MassConc'][:]
    df['rBC_NumbConc'] = nc.variables['rBC_NumbConc'][:]
    
    df.drop(columns=['Tmp','rBC_NumbConc_corrected','rBC_MassConc','rBC_NumbConc'],inplace=True)    
    #df.dropna(inplace=True)
    
    df.set_index('TIME',inplace=True)
    df=df.resample('1T').mean() 
    
    df.reset_index('TIME',inplace=True)
    return df


f25_SP2 = lit_fichier_SP2(dir_files[0],6,18)
f26_SP2 = lit_fichier_SP2(dir_files[1],6,21)
f28_SP2 = lit_fichier_SP2(dir_files[2],6,23)
f29_SP2 = lit_fichier_SP2(dir_files[3],6,25)
f30_SP2 = lit_fichier_SP2(dir_files[4],6,27)
f31_SP2 = lit_fichier_SP2(dir_files[5],6,28)
f32_SP2 = lit_fichier_SP2(dir_files[6],6,29)
f33_SP2 = lit_fichier_SP2(dir_files[7],7,1)
f34_SP2 = lit_fichier_SP2(dir_files[8],7,2)
f35_SP2 = lit_fichier_SP2(dir_files[9],7,4)
f36_SP2 = lit_fichier_SP2(dir_files[10],7,5)

# dfs_SP2 = [f25_SP2, f26_SP2, f28_SP2, f29_SP2, f30_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2, f36_SP2]

# fig, ax1 = plt.subplots(figsize=(6,4))
# ax1.plot(f28_SP2['TIME'],f28_SP2['BC'],'.-k')

df = [f25_SP2,f26_SP2,f28_SP2,f29_SP2,f30_SP2,f31_SP2,f32_SP2,f33_SP2,f34_SP2,f35_SP2,f36_SP2]
#df = [F25,F26,F28,F29,F30,F31,F32,F33,F34,F35,F36]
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



###****----------------------------- a. In plume with moving treshold----------------######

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

###----------- To compare with the ones before -------- ####

### ---- 2. Import SP2 for BC in plume condicitons ---- ###
#previous_dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/Updated_15042024_10s/'## 10s
previous_dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/1min/'#'/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/1min/'## 1min
###'/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/10sec/'

dataframes_list = [f25_SP2,f26_SP2,f28_SP2,f29_SP2,f30_SP2,f31_SP2,f32_SP2,f33_SP2,f34_SP2,f35_SP2,f36_SP2]#[F25, F26, F28, F29, F30, F31, F32, F33, F34, F35, F36]

dataframes_plumes_list = [Plume_F25, Plume_F26, Plume_F28, Plume_F29, Plume_F30, Plume_F31, Plume_F32, Plume_F33, Plume_F34, Plume_F35, Plume_F36]
names_list = ['F25_inplume','F26_inplume','F28_inplume','F29_inplume', 'F30_inplume', 'F31_inplume','F32_inplume','F33_inplume','F34_inplume','F35_inplume','F36_inplume']

dataframes_bkg_list = [Bkg_F25, Bkg_F26, Bkg_F28, Bkg_F29, Bkg_F30, Bkg_F31, Bkg_F32, Bkg_F33, Bkg_F34, Bkg_F35, Bkg_F36]
names_bkg_list = ['F25_background','F26_background','F28_background','F29_background', 'F30_background', 'F31_background','F32_background','F33_background','F34_background','F35_background','F36_background']

date_form = mdates.DateFormatter("%H:%M")
save_path_figs="/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Figures/In_plume_vs_bkg_conditions_1min/"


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
    ax.plot(full_flight['TIME'], full_flight['BC'],'.-k',label='Full flight')
    
    ax.plot(df_plume_updated['TIME'], df_plume_updated['BC'],'*', color='salmon',label='Updated Plume',markersize=15)
    ax.plot(df_plume_previous['TIME'], df_plume_previous['BC'],'.r',label='Previous plume',markersize=10)
    
    ax.plot(df_bkg_updated['TIME'], df_bkg_updated['BC'],'*', color = 'cyan',label='Updated Background',markersize=15)
    ax.plot(df_bkg_previous['TIME'], df_bkg_previous['BC'],'.b',label='Previous Background',markersize=10)
    ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
    ax.set_title(name_plume[0:3])
    ax.xaxis.set_major_formatter(date_form)
    
    #plt.savefig(os.path.join(save_path_figs + name_plume[0:3]+'Time_series_1min' +'.png'),transparent=True)