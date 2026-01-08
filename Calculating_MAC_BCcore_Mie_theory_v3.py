#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 15:32:43 2024

@author: velazqueza
"""

##----* The objective of the script is to calculate the MAC of BC core without coating... ----##

## *-*-* Importation of modules *-*-* ##
from collections import OrderedDict
import glob #from glob import glob
import os
import numpy as np
import struct
import numpy as np
import datetime
import pandas as pd
import matplotlib.pyplot as plt
import math as m
from statistics import median
# import SP2_fonctions_trt_data_brutes #->Sarah
#import SP2_functions_traitement_rawdata_AVG_v3
from pathlib import Path
import matplotlib.dates as mdates
from scipy.optimize import curve_fit
import datetime as dt
from matplotlib.pyplot import cm


# def line(x, a, b,c,a2,b2,c2):
#     return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))
# def line1(x, a, b,c,a2,b2,c2):
#     return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))

def line(x, a, b,c,a2,b2,c2,a3,b3,c3):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))+a3/(((2*3.14)**0.5)*np.log(c3))*np.exp(-(((np.log(x)-np.log(b3))**2)/(2*(np.log(c3)**2))))
def line1(x, a, b,c,a2,b2,c2):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))

def diametre_moyen(df, type_granulo,diam):##type and diam are in 'str'
    df=df.set_index(diam)
    #print(df.index)
    gm=0
    d=df.index.min()
    for d in df.index:
        gm+=df.loc[d, type_granulo]*m.log(d+1)
        d+=1
    return m.exp(gm/df[type_granulo].sum())


import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline

## *-*-* Importation of processed files *-*-* ##

## a. df_total = Mass and number concentration non resample (df_total) #

def lit_fichier_conc_total(chemin1):
    
    usecols0=[0,1,2,3,4,5,6,7,8]
    labels=['Height','ind','mass','flow','TIME','D','delta_t','sample_V','N']##AVG treat
    df= pd.read_csv( chemin1, sep='\t', header=0, usecols=usecols0, names=labels, na_values=[''], engine='python')#, skiprows=150 
    df=df.dropna()
    df['TIME'] = pd.to_datetime(df['TIME'], format='%Y-%m-%d %H:%M:%S.%f')
    #df['TIME'] = df['TIME'].dt.floor('s')
    #df=df.set_index('TIME')
    #df['D']=[float(df.iloc[i]['D'][1:5]) for i in range(0,len(df))]
    
    return df

## b. df_resampled = Mass and number concentration resample every 1s (result_conc) #

def lit_fichier_conc_resem(chemin1):
    
    usecols0=[0,1,2,3,4,5,6]
    labels=['Flow','Mass','Sample_V','N','TIME','C_mass','C_nb']##AVG treat
    df= pd.read_csv( chemin1, sep='\t', header=0, usecols=usecols0, names=labels, na_values=[''], engine='python')#, skiprows=150 
    df=df.dropna()
    df['TIME'] = pd.to_datetime(df['TIME'], format='%Y-%m-%d %H:%M:%S.%f')
    #df['TIME'] = df['TIME'].dt.floor('s')
    #df=df.set_index('TIME')
    
    return df

### c. df_total_range = Size distribution calculated (result_granulos_cible) # 

def lit_fichier_size(chemin1):
    
    usecols0=[0,1,2,3,4,5,6]
    labels=['D','N','Mass','C_mass','C_nb','dM','dN']##AVG treat
    df= pd.read_csv( chemin1, sep='\t', header=0, usecols=usecols0, names=labels, na_values=[''], engine='python')#, skiprows=150 
    df=df.dropna()
    #df=df.set_index('D')
    
    return df

## d. df_fitting = Fitting the modes of the size distribution (result_fitting)##
def lit_fichier_fitting(chemin1):
    
    usecols0=[0,1,2,3,4]
    #labels=['x','fM','f1M','f2M','f3M','fN','f1N','f2N']##AVG treat
    labels=['x','fM','f1M','f2M','fN','f1N','f2N']
    df= pd.read_csv( chemin1, sep='\t', header=0, usecols=usecols0, names=labels, na_values=[''], engine='python')#, skiprows=150 
    df=df.dropna()
    #df=df.set_index('D')
    
    return df

### *-*- Here we do a loop to download all the files from the whole campaigne -*-* ###

# dir_path_plume = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/4tresholds_quantiles_analysis_updated_12022025/4Flights/'#'/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/'#'/home/velazqueza/ACROSS_spyder/SP2/Outputs/Update_dataframes_ini_file_22Jan2024/'#'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'
# dir_path_bkg = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/4tresholds_quantiles_analysis_updated_12022025/4Flights/'#'/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/'

dir_path_plume = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/4tresholds_quantiles_analysis_updated_12022025/Hysplit_13062025/9Flights/'
dir_path_bkg = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/4tresholds_quantiles_analysis_updated_12022025/Hysplit_13062025/9Flights/'

dir_files_df_total_range_plume =[]
dir_files_df_fitting_plume = []
dir_files_df_total_range_bkg =[]
dir_files_df_fitting_bkg = []

list_intervals = ['0','1','2','3','4','5','6','7']
# df_conc_resem_name = 'result_conc_CLEAN.csv'
# df_total_name = 'df_total_CLEAN.csv' 
df_total_range_name = 'result_granulos_cible_'
df_fitting_name = 'result_fitting_'##<----Fitting the mass with the fit of mass concentration


for i in list_intervals :
    
    ## df ranged ##
    dir_files_df_total_range_plume.append(dir_path_plume+df_total_range_name+i+'.csv')
    dir_files_df_total_range_bkg.append(dir_path_bkg+df_total_range_name+i+'.csv')
    
    ##df_fitting##
    dir_files_df_fitting_plume.append(dir_path_plume+df_fitting_name+i+'.csv')
    dir_files_df_fitting_bkg.append(dir_path_bkg+df_fitting_name+i+'.csv')
    
    #print(dir_files_df_resem)


dir_files_df_total_range_plume = sorted(dir_files_df_total_range_plume)
#all_chemin_files_df_total_range = np.concatenate(dir_files_df_total_range)


dfTR_int_0_plume = lit_fichier_size(dir_files_df_total_range_plume[0])
dfTR_int_1_plume = lit_fichier_size(dir_files_df_total_range_plume[1])
dfTR_int_2_plume = lit_fichier_size(dir_files_df_total_range_plume[2])
dfTR_int_3_plume = lit_fichier_size(dir_files_df_total_range_plume[3])
# dfTR_int_4_plume = lit_fichier_size(dir_files_df_total_range_plume[4])
# dfTR_int_5_plume = lit_fichier_size(dir_files_df_total_range_plume[5])
# dfTR_int_6_plume = lit_fichier_size(dir_files_df_total_range_plume[6])
# dfTR_int_7_plume = lit_fichier_size(dir_files_df_total_range_plume[7])

dir_files_df_fitting_plume = sorted(dir_files_df_fitting_plume)
#all_chemin_files_df_fitting = np.concatenate(dir_files_df_fitting)


dfF_int_0_plume = lit_fichier_fitting(dir_files_df_fitting_plume[0])
dfF_int_1_plume = lit_fichier_fitting(dir_files_df_fitting_plume[1])
dfF_int_2_plume = lit_fichier_fitting(dir_files_df_fitting_plume[2])
dfF_int_3_plume = lit_fichier_fitting(dir_files_df_fitting_plume[3])
# dfF_int_4_plume = lit_fichier_fitting(dir_files_df_fitting_plume[4])
# dfF_int_5_plume = lit_fichier_fitting(dir_files_df_fitting_plume[5])
# dfF_int_6_plume = lit_fichier_fitting(dir_files_df_fitting_plume[6])
# dfF_int_7_plume = lit_fichier_fitting(dir_files_df_fitting_plume[7])

dir_files_df_total_range_bkg = sorted(dir_files_df_total_range_bkg)
#all_chemin_files_df_total_range = np.concatenate(dir_files_df_total_range)


dfTR_int_0_bkg = lit_fichier_size(dir_files_df_total_range_bkg[0])
dfTR_int_1_bkg = lit_fichier_size(dir_files_df_total_range_bkg[1])
dfTR_int_2_bkg = lit_fichier_size(dir_files_df_total_range_bkg[2])
dfTR_int_3_bkg = lit_fichier_size(dir_files_df_total_range_bkg[3])
# dfTR_int_4_bkg = lit_fichier_size(dir_files_df_total_range_bkg[4])
# dfTR_int_5_bkg = lit_fichier_size(dir_files_df_total_range_bkg[5])
# dfTR_int_6_bkg = lit_fichier_size(dir_files_df_total_range_bkg[6])
# dfTR_int_7_bkg = lit_fichier_size(dir_files_df_total_range_bkg[7])

dir_files_df_fitting_bkg = sorted(dir_files_df_fitting_bkg)
#all_chemin_files_df_fitting = np.concatenate(dir_files_df_fitting)


dfF_int_0_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[0])
dfF_int_1_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[1])
dfF_int_2_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[2])
dfF_int_3_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[3])
# dfF_int_4_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[4])
# dfF_int_5_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[5])
# dfF_int_6_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[6])
# dfF_int_7_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[7])

## ------------------------------------------------------------------------- ##
## -*-* Mean rBC diameter (Da) -*-* ##
## ------------------------------------------------------------------------- ##
##### Sarah def - Pic du Midid - ####

dfTR_plume = [dfTR_int_0_plume, dfTR_int_1_plume, dfTR_int_2_plume, dfTR_int_3_plume]#, dfTR_int_4_plume, dfTR_int_5_plume, dfTR_int_6_plume, dfTR_int_7_plume]
mean_Da_flights_plume = []

for j in range(len(dfTR_plume)):
    #mean_Da_vol25 = diametre_moyen(dfTR_SP2_vol25, 'dM','D')
    Da_avg_plume = diametre_moyen(dfTR_plume[j], 'dM','D')
    mean_Da_flights_plume.append(round(Da_avg_plume))
    

dfTR_bkg = [dfTR_int_0_bkg, dfTR_int_1_bkg, dfTR_int_2_bkg, dfTR_int_3_bkg]#, dfTR_int_4_bkg, dfTR_int_5_bkg, dfTR_int_6_bkg, dfTR_int_7_bkg]
mean_Da_flights_bkg = []

for j in range(len(dfTR_bkg)):
    #mean_Da_vol25 = diametre_moyen(dfTR_SP2_vol25, 'dM','D')
    Da_avg_bkg = diametre_moyen(dfTR_bkg[j], 'dM','D')
    mean_Da_flights_bkg.append(round(Da_avg_bkg))
    

# fig, ax = plt.subplots(figsize=(6,4))
# ax.plot(dfF_int_0_plume['x'],dfF_int_0_plume['fN'],'-r')##3
# #ax.plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dN']/dfTR_int_0_plume['dN'].sum(),'.-r')
# ax.plot(dfF_int_1_plume['x'],dfF_int_1_plume['fN'],'-b')##4
# ax.plot(dfF_int_2_plume['x'],dfF_int_2_plume['fN'],'-m')##5
# ax.plot(dfF_int_3_plume['x'],dfF_int_3_plume['fN'],'-c')##6
# ax.plot(dfF_int_4_plume['x'],dfF_int_4_plume['fN'],'-k')##7
# ax.plot(dfF_int_5_plume['x'],dfF_int_5_plume['fN'],'-y')##8
# ax.plot(dfF_int_6_plume['x'],dfF_int_6_plume['fN'],'-',color='orangered')##9
# ax.plot(dfF_int_7_plume['x'],dfF_int_7_plume['fN'],'-', color='darkred')##10
#ax.set_xscale('log')
## ------------------------------------------------------------------------- ##
## -*-* Table with Qabs values from Cyrielle -*-* ##
## ------------------------------------------------------------------------- ##

Table_Qabs_mie = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mie_theory_calculation_MAC_non_coated/Table_Qabs_Mie_Cyrielle.csv')
#Table_Qabs_mie = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mie_theory_calculation_MAC_non_coated/Table_Qabs_Mie_Cyrielle_v2.csv')#,sep='\t')

# Table_Qabs_mie = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mie_theory_calculation_MAC_non_coated/Table_Qabs_Mie_Cyrielle_test.csv')#,sep='\t')
# Table_Qabs_mie['Rayon'] = (Table_Qabs_mie['x']/2)*10**-9
# Table_Qabs_mie['dN']=Table_Qabs_mie['fN']*0.0202
# Table_Qabs_mie['N']=Table_Qabs_mie['dN']*10**6
# Table_Qabs_mie['dM'] = 4/3*m.pi*(Table_Qabs_mie['Rayon']**3)*1800*1000*(Table_Qabs_mie['N']*10**9)
# Table_Qabs_mie['Abs'] = m.pi*(Table_Qabs_mie['Rayon']**2)*Table_Qabs_mie['Qabs']*Table_Qabs_mie['N']
# Table_Qabs_mie['MAC_diam'] = (Table_Qabs_mie['Abs']/Table_Qabs_mie['dM'])*10**9

# Abs_plume0 = Table_Qabs_mie['Abs'].sum()
# MassTot_plume0 = Table_Qabs_mie['dM'].sum()

# MACcore = (Abs_plume0/MassTot_plume0)*10**9
# print('The MAC$_{BCcore}$ is: ',MACcore)

# fig, ax = plt.subplots(figsize=(6,4))
# ax.plot(Table_Qabs_mie['x'],Table_Qabs_mie['fN'],'-b')
# # #ax.plot(dfF_int_0_plume['x'],dfF_int_0_plume['fN'],'-r')
# # ax.plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dN'],'-r')

# fig, ax = plt.subplots(figsize=(6,4))
# ax.plot(Table_Qabs_mie['x'],Table_Qabs_mie['MAC_diam'],'-b')
# ax.set_xlim(10,950)

dfFit_plume = [dfF_int_0_plume, dfF_int_1_plume, dfF_int_2_plume, dfF_int_3_plume]#, dfF_int_4_plume, dfF_int_5_plume, dfF_int_6_plume, dfF_int_7_plume]
dfRaw_plume = [dfTR_int_0_plume, dfTR_int_1_plume, dfTR_int_2_plume, dfTR_int_3_plume]#, dfTR_int_4_plume, dfTR_int_5_plume, dfTR_int_6_plume, dfTR_int_7_plume]

colores = ["indigo","royalblue","teal",'goldenrod']
#colores = ['black','grey','tomato','darkolivegreen','darkviolet','pink','tomato','cyan']
labels = ['3hrs','5hrs','7hrs','9hrs']#['4hrs','5hrs','7hrs','9hrs']#,'7hrs','8hrs','9hrs','>=10hrs']

MACcore = []

# fig, ax = plt.subplots(1,2, figsize=(6,4))
# plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.75, top=0.9, wspace=0.35, hspace=0.38)
# ax[0].plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dN'],'-',color=colores[0], label=labels[0])##3
# #ax.plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dN']/dfTR_int_0_plume['dN'].sum(),'.-r')
# ax[0].plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dN'],'-',color=colores[1], label=labels[1])##4
# ax[0].plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dN'],'-',color=colores[2], label=labels[2])##5
# ax[0].plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dN'],'-',color=colores[3], label=labels[3])##6
# # ax[0].plot(dfTR_int_4_plume['D'],dfTR_int_4_plume['dN'],'-',color=colores[4], label=labels[4])##7
# # ax[0].plot(dfTR_int_5_plume['D'],dfTR_int_5_plume['dN'],'-',color=colores[5], label=labels[5])##8
# # ax[0].plot(dfTR_int_6_plume['D'],dfTR_int_6_plume['dN'],'-',color=colores[6], label=labels[6])##9
# # ax[0].plot(dfTR_int_7_plume['D'],dfTR_int_7_plume['dN'],'-',color=colores[7], label=labels[7])##10
# #ax[0].legend()

fig, ax = plt.subplots(1,2, figsize=(6,4))
plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.75, top=0.9, wspace=0.35, hspace=0.38)
ax[0].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fN']*dfTR_int_0_plume['dN'].sum(),'-',color=colores[0], label=labels[0])##3
#ax.plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dN']/dfTR_int_0_plume['dN'].sum(),'.-r')
ax[0].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fN']*dfTR_int_1_plume['dN'].sum(),'-',color=colores[1], label=labels[1])##4
ax[0].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fN']*dfTR_int_2_plume['dN'].sum(),'-',color=colores[2], label=labels[2])##5
ax[0].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fN']*dfTR_int_3_plume['dN'].sum(),'-',color=colores[3], label=labels[3])##6


ax[0].set_ylabel('dN/dlogDp$_{BCcore}$ [cm$^{-3}$]', size=12)
ax[0].set_xlabel('Dp$_{BCcore}$ [nm]', size=12)
ax[0].set_xlim(20,300)
ax[0].set_ylim(0,275)
ax[0].set_xscale('log')
#ax[0].set_title('In plume')


# for h in range(len(dfRaw_plume)):
    
    # dfRaw_plume[h]['D'] = round(dfRaw_plume[h]['D'])
    
    # dummy = Table_Qabs_mie.merge(dfRaw_plume[h], on='D')
    
    # dummy['Rayon'] = (dummy['D']/2)*10**-9
    # # dummy['dN_y']=dummy['dN']*0.0202 ##---> dN/dlogDp to dN but why 0.0202??
    # # dummy['N_y']=dummy['dN_y']*10**6 ##---> cm-3 to m-3
    # # dummy['dM_y'] = 4/3*m.pi*(dummy['Rayon']**3)*1800*1000*(dummy['N_y']*10**9) ---> number to mass
    
    # dummy['Ny'] = dummy['dN']*10**6 ##---> cm-3 to m-3
    # dummy['Abs'] = m.pi*(dummy['Rayon']**2)*dummy['Qabs']*dummy['Ny']
    # dummy['MAC_diam'] = (dummy['Abs']/dummy['dM'])*10**6 ##---> cm-3 to m-3
    
    # Abs_dummy = dummy['Abs'].sum()
    # MassTot_dummy = dummy['dM'].sum()
    
    # MAC = (Abs_dummy/MassTot_dummy)*10**6 ##---> cm-3 to m-3
    
    # MACcore.append(MAC)
    # print(h,' For in plume the MAC$_{BCcore}$ is: ',round(MAC,1))
    
    # ax[1].plot(dummy['D'],dummy['MAC_diam'],'-',color=colores[h], label=labels[h])

sizes =[8,6,5,4]

####---------------------------------- GOOD ! ------------------------------------------------#####
for h in range(len(dfFit_plume)):
    
    dfFit_plume[h]['fN'] = dfFit_plume[h]['fN']*dfRaw_plume[h]['dN'].sum()
    
    dummy = Table_Qabs_mie.merge(dfFit_plume[h], on='x')
    dummy.drop(columns=['f1M', 'f2M'],inplace=True)
    
    
    dummy['Rayon'] = (dummy['x']/2)*10**-9
    dummy['dN']=dummy['fN']*0.0202
    dummy['N']=dummy['dN']*10**6
    dummy['dM'] = 4/3*m.pi*(dummy['Rayon']**3)*1800*1000*(dummy['N']*10**9)
    dummy['Abs'] = m.pi*(dummy['Rayon']**2)*dummy['Qabs']*dummy['N']
    dummy['MAC_diam'] = (dummy['Abs']/dummy['dM'])*10**9
    
    Abs_dummy = dummy['Abs'].sum()
    MassTot_dummy = dummy['dM'].sum()
    
    MAC = (Abs_dummy/MassTot_dummy)*10**9
    
    MACcore.append(MAC)
    print(h,' For in plume the MAC$_{BCcore}$ is: ',round(MAC,2))
    
    ax[1].plot(dummy['x'],dummy['MAC_diam'],'o-',color=colores[h], label=labels[h], markersize=sizes[h])
   


# ax_twinx = ax[1].twinx()
# ax_twinx.vlines(mean_Da_flights_plume[0], 0, 0.03, color=colores[0], ls='-', lw=2, alpha=0.5)
# ax_twinx.vlines(mean_Da_flights_plume[7], 0, 0.03, color=colores[7], ls='-', lw=2, alpha=0.5)
# ax_twinx.set_ylim(0, 0.03)
# ax_twinx.set_yticks([])


ax[1].set_xlim(10,950)
ax[1].legend(bbox_to_anchor=(1.06, 1), loc='upper left',fontsize=12)
ax[1].set_ylabel('MAC$_{BCcore}$ [m$^{2}$ g$^{-1}$]', size=12)
ax[1].set_xlabel('Dp$_{BCcore}$ [nm]', size=12)
ax[1].set_xscale('log')


####-*-*-*-*-*-*-*-*  Background  *-*-*-*-*-*-*-*-*-*-*-*-#####

MACcore_bkg = []

dfFit_bkg = [dfF_int_0_bkg, dfF_int_1_bkg, dfF_int_2_bkg, dfF_int_3_bkg]#, dfF_int_4_bkg, dfF_int_5_bkg, dfF_int_6_bkg, dfF_int_7_bkg]
dfRaw_bkg = [dfTR_int_0_bkg, dfTR_int_1_bkg, dfTR_int_2_bkg, dfTR_int_3_bkg]#, dfTR_int_4_bkg, dfTR_int_5_bkg, dfTR_int_6_bkg, dfTR_int_7_bkg]

MACcore_bkg = []

fig, ax = plt.subplots(1,2, figsize=(6,4))
plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.75, top=0.9, wspace=0.35, hspace=0.38)
ax[0].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fN']*dfTR_int_0_plume['dN'].sum(),'-',color=colores[0], label=labels[0])##3
#ax.plot(dfTR_int_0_bkg['D'],dfTR_int_0_bkg['dN']/dfTR_int_0_plume['dN'].sum(),'.-r')
ax[0].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fN']*dfTR_int_1_plume['dN'].sum(),'-',color=colores[1], label=labels[1])##4
ax[0].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fN']*dfTR_int_2_plume['dN'].sum(),'-',color=colores[2], label=labels[2])##5
ax[0].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fN']*dfTR_int_3_plume['dN'].sum(),'-',color=colores[3], label=labels[3])##6
# ax[0].plot(dfF_int_4_bkg['x'],dfF_int_4_bkg['fN']*dfTR_int_4_plume['dN'].sum(),'-',color=colores[4], label=labels[4])##7
# ax[0].plot(dfF_int_5_bkg['x'],dfF_int_5_bkg['fN']*dfTR_int_5_plume['dN'].sum(),'-',color=colores[5], label=labels[5])##8
# ax[0].plot(dfF_int_6_bkg['x'],dfF_int_6_bkg['fN']*dfTR_int_6_plume['dN'].sum(),'-',color=colores[6], label=labels[6])##9
# ax[0].plot(dfF_int_7_bkg['x'],dfF_int_7_bkg['fN']*dfTR_int_7_plume['dN'].sum(),'-',color=colores[7], label=labels[7])##10
#ax[0].legend()
ax[0].set_ylabel('dN/dlogDp$_{BCcore}$ [cm$^{-3}$]', size=12)
ax[0].set_xlabel('Dp$_{BCcore}$ [nm]', size=12)
ax[0].set_xlim(20,300)
ax[0].set_ylim(0,275)
ax[0].set_xscale('log')
#ax[0].set_title('Backgound')

for h in range(len(dfFit_bkg)):
    
    dfFit_bkg[h]['fN'] = dfFit_bkg[h]['fN']*dfRaw_bkg[h]['dN'].sum()
    
    dummy = Table_Qabs_mie.merge(dfFit_bkg[h], on='x')
    dummy.drop(columns=['f1M', 'f2M'],inplace=True)
    
    
    dummy['Rayon'] = (dummy['x']/2)*10**-9
    dummy['dN']=dummy['fN']*0.0202
    dummy['N']=dummy['dN']*10**6
    dummy['dM'] = 4/3*m.pi*(dummy['Rayon']**3)*1800*1000*(dummy['N']*10**9)
    dummy['Abs'] = m.pi*(dummy['Rayon']**2)*dummy['Qabs']*dummy['N']
    dummy['MAC_diam'] = (dummy['Abs']/dummy['dM'])*10**9
    
    Abs_dummy = dummy['Abs'].sum()
    MassTot_dummy = dummy['dM'].sum()
    
    MAC = (Abs_dummy/MassTot_dummy)*10**9
    
    MACcore_bkg.append(MAC)
    print(h,' For bkg the MAC$_{BCcore}$ is: ',round(MAC,1))
    
    ax[1].plot(dummy['x'],dummy['MAC_diam'],'o-',color=colores[h], label=labels[h], markersize=sizes[h])
    

# ax_twinx = ax[1].twinx()
# ax_twinx.vlines(mean_Da_flights_bkg[0], 0, 0.03, color=colores[0], ls='-', lw=2, alpha=0.5)
# ax_twinx.vlines(mean_Da_flights_bkg[7], 0, 0.03, color=colores[7], ls='-', lw=2, alpha=0.5)
# ax_twinx.set_ylim(0, 0.03)
# ax_twinx.set_yticks([])

ax[1].set_xlim(10,950)
ax[1].legend(bbox_to_anchor=(1.06, 1), loc='upper left',fontsize=12)
ax[1].set_ylabel('MAC$_{BCcore}$ [m$^{2}$ g$^{-1}$]', size=12)
ax[1].set_xlabel('Dp$_{BCcore}$ [nm]', size=12)
ax[1].set_xscale('log')


# fig, ax = plt.subplots(1,2, figsize=(6,4))
# plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.75, top=0.9, wspace=0.35, hspace=0.38)
# ax[0].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fN'],'-',color=colores[0], label=labels[0])##3
# #ax.plot(dfTR_int_0_bkg['D'],dfTR_int_0_bkg['dN']/dfTR_int_0_plume['dN'].sum(),'.-r')
# ax[0].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fN'],'-',color=colores[1], label=labels[1])##4
# ax[0].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fN'],'-',color=colores[2], label=labels[2])##5
# ax[0].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fN'],'-',color=colores[3], label=labels[3])##6
# # ax[0].plot(dfF_int_4_bkg['x'],dfF_int_4_bkg['fN'],'-',color=colores[4], label=labels[4])##7
# # ax[0].plot(dfF_int_5_bkg['x'],dfF_int_5_bkg['fN'],'-',color=colores[5], label=labels[5])##8
# # ax[0].plot(dfF_int_6_bkg['x'],dfF_int_6_bkg['fN'],'-',color=colores[6], label=labels[6])##9
# # ax[0].plot(dfF_int_7_bkg['x'],dfF_int_7_bkg['fN'],'-',color=colores[7], label=labels[7])##10
# #ax[0].legend()
# ax[0].set_ylabel('dN/dlogDp [cm$^{-3}$]', size=12)
# ax[0].set_xlabel('Dp [nm]', size=12)
# #ax[0].set_xlim(0,300)
# ax[0].set_xscale('log')

# for h in range(len(dfFit_bkg)):
    
#     dummy = Table_Qabs_mie.merge(dfFit_bkg[h], on='x')
#     dummy.drop(columns=['f1M', 'f2M'],inplace=True)
    
    
#     dummy['Rayon'] = (dummy['x']/2)*10**-9
#     dummy['dN']=dummy['fN']*0.0202
#     dummy['N']=dummy['dN']*10**6
#     dummy['dM'] = 4/3*m.pi*(dummy['Rayon']**3)*1800*1000*(dummy['N']*10**9)
#     dummy['Abs'] = m.pi*(dummy['Rayon']**2)*dummy['Qabs']*dummy['N']
#     dummy['MAC_diam'] = (dummy['Abs']/dummy['dM'])*10**9
    
#     Abs_dummy = dummy['Abs'].sum()
#     MassTot_dummy = dummy['dM'].sum()
    
#     MAC = (Abs_dummy/MassTot_dummy)*10**9
    
#     MACcore_bkg.append(MAC)
#     print(h,' For bkg the MAC$_{BCcore}$ is: ',MAC)
    
#     ax[1].plot(dummy['x'],dummy['MAC_diam'],'-',color=colores[h], label=labels[h])
    

# ax[1].set_xlim(10,950)
# ax[1].legend(bbox_to_anchor=(1.06, 1), loc='upper left',fontsize=12)
# ax[1].set_ylabel('MAC$_{BCcore}$ [m$^{2}$ g$^{-1}$]', size=12)
# ax[1].set_xlabel('Dp [nm]', size=12)
# ax[1].set_xscale('log')




########################################################################################################

# plume_0 = Table_Qabs_mie.merge(dfF_int_0_plume, on='x')
# plume_0.drop(columns=['f1M', 'f2M'],inplace=True)

# plume_0['Rayon'] = (plume_0['x']/2)*10**-9
# plume_0['dN']=plume_0['fN']*0.0202
# plume_0['N']=plume_0['dN']*10**6
# plume_0['dM'] = 4/3*m.pi*(plume_0['Rayon']**3)*1800*1000*(plume_0['N']*10**9)
# plume_0['Abs'] = m.pi*(plume_0['Rayon']**2)*plume_0['Qabs']*plume_0['N']
# plume_0['MAC_diam'] = (plume_0['Abs']/plume_0['dM'])*10**9

# Abs_plume0 = plume_0['Abs'].sum()
# MassTot_plume0 = plume_0['dM'].sum()

# MACcore_0 = (Abs_plume0/MassTot_plume0)*10**9
# print('At => 3hrs the MAC$_{BCcore}$ is: ',MACcore_0)
