#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 27 10:22:07 2024

@author: velazqueza
"""

##----* The objective of the script is to draw the size distribution of all flights together... ----##
##----  at this point we had cleanned the time series from the launch, landing, vertical profiles and connection with HDTMA *----##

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
import SP2_functions_traitement_rawdata_AVG_v3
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

#dir_path_plume_unnormilized = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/NOT_normilized_fitting/'#'/home/velazqueza/ACROSS_spyder/SP2/Outputs/Update_dataframes_ini_file_22Jan2024/'#'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'

dir_path_plume = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/4tresholds_quantiles_analysis_updated_12022025/4Flights/'#/plume/#'/home/velazqueza/ACROSS_spyder/SP2/Outputs/Update_dataframes_ini_file_22Jan2024/'#'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'
dir_path_bkg = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/4tresholds_quantiles_analysis_updated_12022025/4Flights/'#'/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/'

dir_files_df_total_range_plume =[]
dir_files_df_fitting_plume = []
dir_files_df_total_range_bkg =[]
dir_files_df_fitting_bkg = []

list_intervals = ['0','1','2','3','4','5','6','7']
# df_conc_resem_name = 'result_conc_CLEAN.csv'
# df_total_name = 'df_total_CLEAN.csv' 
df_total_range_name = 'result_granulos_cible_'
df_fitting_name_Unmormilized = 'result_fitting_Unmormilized_'##<----Fitting the mass with the fit of mass concentration
df_fitting_name = 'result_fitting_'

for i in list_intervals :
    
    ## df ranged ##
    dir_files_df_total_range_plume.append(dir_path_plume+df_total_range_name+i+'.csv')
    dir_files_df_total_range_bkg.append(dir_path_bkg+df_total_range_name+i+'.csv')
    
    ##df_fitting##
    #dir_files_df_fitting_plume.append(dir_path_plume_unnormilized+df_fitting_name_Unmormilized+i+'.csv') <-- bad fit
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
    

# fig, ax = plt.subplots(figsize=(4,4))  # 1 filas, 2 columnas
# #plt.subplots_adjust(left=0.20, bottom=0.095, right=0.75, top=0.95, wspace=0.35, hspace=0.25)
# plt.subplots_adjust(left=0.18, bottom=0.15, right = 0.72, top=0.9, wspace=0, hspace=0)
# ax.tick_params(axis='both',labelsize=11)

# ax.plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='4h')
# ax.vlines(mean_Da_flights_plume[0], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='5h')
# ax.vlines(mean_Da_flights_plume[1], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='7h')
# ax.vlines(mean_Da_flights_plume[2], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='9h')
# ax.vlines(mean_Da_flights_plume[3], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# # ax.plot(dfF_int_4_plume['x'],dfF_int_4_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='<=3hrs')
# # ax.vlines(mean_Da_flights_plume[4], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# # ax.plot(dfF_int_5_plume['x'],dfF_int_5_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='<=3hrs')
# # ax.vlines(mean_Da_flights_plume[5], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# # ax.plot(dfF_int_6_plume['x'],dfF_int_6_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='<=3hrs')
# # ax.vlines(mean_Da_flights_plume[6], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)
# # ax.plot(dfF_int_7_plume['x'],dfF_int_7_plume['fM'],color='red', linestyle='solid', linewidth=1.5,label='<=3hrs')
# # ax.vlines(mean_Da_flights_plume[7], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[0], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[1], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[2], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[3], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_4_bkg['x'],dfF_int_4_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[4], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_5_bkg['x'],dfF_int_5_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[5], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_6_bkg['x'],dfF_int_6_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[6], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)
# ax.plot(dfF_int_7_bkg['x'],dfF_int_7_bkg['fM'],color='blue', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights_bkg[7], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)

# fig = plt.figure(figsize=(6,6))
# ax=plt.subplot(111)
# plt.subplots_adjust(left=0.18, bottom=0.09, right = 0.72, top=0.9, wspace=0, hspace=0)
# ax.tick_params(axis='both',labelsize=11)

# ax.plot(dfF_int_0['x'],dfF_int_0['fM'],color='forestgreen', linestyle='solid', linewidth=1.5,label='<=3hrs')
# ax.vlines(mean_Da_flights[0], 0, 0.03, color='forestgreen', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_1['x'],dfF_int_1['fM'],color='magenta', linestyle='solid', linewidth=1.5,label='4hrs')
# ax.vlines(mean_Da_flights[1], 0, 0.03, color='magenta', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_2['x'],dfF_int_2['fM'],color='red', linestyle='solid', linewidth=1.5,label='5hrs')
# ax.vlines(mean_Da_flights[2], 0, 0.03, color='red', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_3['x'],dfF_int_3['fM'],color='blue', linestyle='solid', linewidth=1.5,label='6hrs')
# ax.vlines(mean_Da_flights[3], 0, 0.03, color='blue', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_4['x'],dfF_int_4['fM'],color='slategray', linestyle='solid', linewidth=1.5,label='7hrs')
# ax.vlines(mean_Da_flights[4], 0, 0.03, color='slategray', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_5['x'],dfF_int_5['fM'],color='saddlebrown', linestyle='solid', linewidth=1.5,label='8hrs')
# ax.vlines(mean_Da_flights[5], 0, 0.03, color='saddlebrown', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_6['x'],dfF_int_6['fM'],color='orange', linestyle='solid', linewidth=1.5,label='9hrs')
# ax.vlines(mean_Da_flights[6], 0, 0.03, color='orange', ls='--', lw=2, alpha=0.5)

# ax.plot(dfF_int_7['x'],dfF_int_7['fM'],color='dodgerblue', linestyle='solid', linewidth=1.5,label='>=10hrs')
# ax.vlines(mean_Da_flights[7], 0, 0.03, color='dodgerblue', ls='--', lw=2, alpha=0.5)

# #(loc='upper right',fontsize=12)
# ax.set_xlim(xmin=30,xmax=1000)
# ax.set_ylim(ymin=0,ymax=0.020) 
# # plt.xlabel("D (nm)",size=14)
# # ax.set_ylabel("dM/dlog(Dp)/Mtot (µg/$m^3$)",size=14)
# plt.xlabel("$Dp_{rBCcore}$ (nm)",size=14)
# ax.set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ $(µg/m^3)$",size=14)
# plt.xscale('log')
# #plt.yscale('log')
# plt.grid(True)
stop
# nom_trace= '/home/velazqueza/ACROSS_spyder/SP2/Outputs/Figures/Fitting_size_distribution/Size_distribution_mean_Da_vFN.tiff'        
# plt.savefig(nom_trace)#,transparent=True)#Exporte. 

## ------------------------------------------------------------------------- ##
##-*** Here you plot the figure of mass concentration and size distribution ***-##
## ------------------------------------------------------------------------- ##

###---------> In plume vs Backgroound (NOT normilized)<---------###

colores = ['black','grey','tomato','darkolivegreen','darkviolet','pink','tomato','cyan']#colores = ['rosybrown','lightcoral','coral','tomato','orangered','indianred','brown','firebrick']

fig, ax = plt.subplots(1,2, figsize=(8,4))  # 1 filas, 2 columnas
#plt.subplots_adjust(left=0.20, bottom=0.095, right=0.75, top=0.95, wspace=0.35, hspace=0.25)
plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.75, top=0.9, wspace=0.38, hspace=0)

# ax[0].plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dM']/dfTR_int_0_plume['dM'].sum(), color=colores[0], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='<=3hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dM']/dfTR_int_1_plume['dM'].sum(), color=colores[1], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='4hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dM']/dfTR_int_2_plume['dM'].sum(), color=colores[2], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dM']/dfTR_int_3_plume['dM'].sum(), color=colores[3], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='6hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_4_plume['D'],dfTR_int_4_plume['dM']/dfTR_int_4_plume['dM'].sum(), color=colores[4], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_5_plume['D'],dfTR_int_5_plume['dM']/dfTR_int_5_plume['dM'].sum(), color=colores[5], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='8hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_6_plume['D'],dfTR_int_6_plume['dM']/dfTR_int_6_plume['dM'].sum(), color=colores[6], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_7_plume['D'],dfTR_int_7_plume['dM']/dfTR_int_7_plume['dM'].sum(), color=colores[7], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='>=10hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dM'], color=colores[0], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='4h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dM'], color=colores[1], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dM'], color=colores[2], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dM'], color=colores[3], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_4_plume['D'],dfTR_int_4_plume['dM'], color=colores[4], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_5_plume['D'],dfTR_int_5_plume['dM'], color=colores[5], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='8hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_6_plume['D'],dfTR_int_6_plume['dM'], color=colores[6], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# ax[0].plot(dfTR_int_7_plume['D'],dfTR_int_7_plume['dM'], color=colores[7], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='>=10hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])

#plt.legend(loc='upper right',fontsize=14)
ax[0].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM']*dfTR_int_0_plume['dM'].sum(),color=colores[0], linestyle='solid', linewidth=1.5,label='4h')
ax[0].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM']*dfTR_int_1_plume['dM'].sum(),color=colores[1], linestyle='solid', linewidth=1.5,label='5h')
ax[0].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM']*dfTR_int_2_plume['dM'].sum(),color=colores[2], linestyle='solid', linewidth=1.5,label='7h')
ax[0].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM']*dfTR_int_3_plume['dM'].sum(),color=colores[3], linestyle='solid', linewidth=1.5,label='9h')
# ax[0].plot(dfF_int_4_plume['x'],dfF_int_4_plume['fM']*dfTR_int_4_plume['dM'].sum(),color=colores[4], linestyle='solid', linewidth=1.5,label='7hrs')
# ax[0].plot(dfF_int_5_plume['x'],dfF_int_5_plume['fM']*dfTR_int_5_plume['dM'].sum(),color=colores[5], linestyle='solid', linewidth=1.5,label='8hrs')
# ax[0].plot(dfF_int_6_plume['x'],dfF_int_6_plume['fM']*dfTR_int_6_plume['dM'].sum(),color=colores[6], linestyle='solid', linewidth=1.5,label='9hrs')
# ax[0].plot(dfF_int_7_plume['x'],dfF_int_7_plume['fM']*dfTR_int_7_plume['dM'].sum(),color=colores[7], linestyle='solid', linewidth=1.5,label='>=10hrs')
ax[0].set_xlim(xmin=30,xmax=1000)
ax[0].set_ylim(ymin=0,ymax=0.20)# before 0.23 #0.20->Mtot 
ax[0].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
ax[0].set_ylabel("dM/dlog($D_{BCcore}$) [µg m$^{-3}$]",size=14)#/$M_{tot}$
ax[0].set_xscale('log')
#plt.yscale('log')
#ax[0].grid(True)
ax[0].tick_params(axis='both',labelsize=14)

ax[1].plot(dfTR_int_0_bkg['D'],dfTR_int_0_bkg['dM'], color=colores[0], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='4h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[1].plot(dfTR_int_1_bkg['D'],dfTR_int_1_bkg['dM'], color=colores[1], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[1].plot(dfTR_int_2_bkg['D'],dfTR_int_2_bkg['dM'], color=colores[2], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[1].plot(dfTR_int_3_bkg['D'],dfTR_int_3_bkg['dM'], color=colores[3], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])

ax[1].legend(bbox_to_anchor=(1.05, 1.0), loc='upper left',fontsize=14)

ax[1].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fM']*dfTR_int_0_bkg['dM'].sum(),color=colores[0], linestyle='solid', linewidth=1.5,label='4h')
ax[1].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fM']*dfTR_int_1_bkg['dM'].sum(),color=colores[1], linestyle='solid', linewidth=1.5,label='5h')
ax[1].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fM']*dfTR_int_2_bkg['dM'].sum(),color=colores[2], linestyle='solid', linewidth=1.5,label='7h')
ax[1].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fM']*dfTR_int_3_bkg['dM'].sum(),color=colores[3], linestyle='solid', linewidth=1.5,label='9h')
# ax[1].plot(dfF_int_4_bkg['x'],dfF_int_4_bkg['fM']*dfTR_int_4_bkg['dM'].sum(),color=colores[4], linestyle='solid', linewidth=1.5,label='7hrs')
# ax[1].plot(dfF_int_5_bkg['x'],dfF_int_5_bkg['fM']*dfTR_int_5_bkg['dM'].sum(),color=colores[5], linestyle='solid', linewidth=1.5,label='8hrs')
# ax[1].plot(dfF_int_6_bkg['x'],dfF_int_6_bkg['fM']*dfTR_int_6_bkg['dM'].sum(),color=colores[6], linestyle='solid', linewidth=1.5,label='9hrs')
# ax[1].plot(dfF_int_7_bkg['x'],dfF_int_7_bkg['fM']*dfTR_int_7_bkg['dM'].sum(),color=colores[7], linestyle='solid', linewidth=1.5,label='>=10hrs')

ax[1].set_xlim(xmin=30,xmax=1000)
ax[1].set_ylim(ymin=0,ymax=0.20) 
ax[1].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
#ax[1].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
ax[1].set_xscale('log')
#plt.yscale('log')
#ax[1].grid(True)
ax[1].tick_params(axis='both',labelsize=14)

###---------> In plume (NOT normilized vs Normalized)<---------###

colores = ['black','grey','tomato','darkolivegreen','darkviolet','pink','tomato','cyan']#colores = ['rosybrown','lightcoral','coral','tomato','orangered','indianred','brown','firebrick']

linestyles_dict = OrderedDict([
        ("solid", (0, ())),
        ("loosely dotted", (0, (1, 10))),
        ("dotted", (0, (1, 5))),
        ("densely dotted", (0, (1, 1))),
        ("loosely dashed", (0, (5, 10))),
        ("dashed", (0, (5, 5))),
        ("densely dashed", (0, (5, 1))),
        ("loosely dashdotted", (0, (3, 10, 1, 10))),
        ("dashdotted", (0, (3, 5, 1, 5))),
        ("densely dashdotted", (0, (3, 1, 1, 1))),
        ("loosely dashdotdotted", (0, (3, 10, 1, 10, 1, 10))),
        ("dashdotdotted", (0, (3, 5, 1, 5, 1, 5))),
        ("densely dashdotdotted", (0, (3, 1, 1, 1, 1, 1))),    ] )

fig, ax = plt.subplots(1,2, figsize=(8,4))  # 1 filas, 2 columnas
#plt.subplots_adjust(left=0.20, bottom=0.095, right=0.75, top=0.95, wspace=0.35, hspace=0.25)
plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.83, top=0.9, wspace=0.50, hspace=0)

ax[0].plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dM'], color=colores[0], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='4h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dM'], color=colores[1], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dM'], color=colores[2], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dM'], color=colores[3], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax[0].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM']*dfTR_int_0_plume['dM'].sum(),color=colores[0], linestyle='solid', linewidth=1.5,label='4h')
ax[0].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM']*dfTR_int_1_plume['dM'].sum(),color=colores[1], linestyle='solid', linewidth=1.5,label='5h')
ax[0].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM']*dfTR_int_2_plume['dM'].sum(),color=colores[2], linestyle='solid', linewidth=1.5,label='7h')
ax[0].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM']*dfTR_int_3_plume['dM'].sum(),color=colores[3], linestyle='solid', linewidth=1.5,label='9h')
ax[0].set_xlim(xmin=30,xmax=1000)
ax[0].set_ylim(ymin=0,ymax=0.20)# before 0.23 #0.20->Mtot 
ax[0].set_xlabel("$Dp_{BCcore}$ [nm]",size=14)
ax[0].set_ylabel("dM/dlog($D_{BCcore}$) [µg m$^{-3}$]",size=14)#/$M_{tot}$
ax[0].set_xscale('log')
#plt.yscale('log')
#ax[0].grid(True)
ax[0].tick_params(axis='both',labelsize=14)

ax[1].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM'],color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4h')
ax[1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM'],color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5h')
ax[1].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM'],color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7h')
ax[1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM'],color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9h')
ax[1].legend(bbox_to_anchor=(1.05, 1.0), loc='upper left',fontsize=14)
ax[1].set_xlim(xmin=30,xmax=1000)
ax[1].set_ylim(ymin=0,ymax=0.020) 
ax[1].set_xlabel("$Dp_{BCcore}$ [nm]",size=14)
ax[1].set_ylabel("dM/dlog($D_{BCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
ax[1].set_xscale('log')
#plt.yscale('log')
#ax[1].grid(True)
ax[1].tick_params(axis='both',labelsize=14)
ax[1].vlines(mean_Da_flights_plume[0], 0, 0.20, color=colores[0], ls='--', lw=2, alpha=0.5)
ax[1].vlines(mean_Da_flights_plume[1], 0, 0.20, color=colores[1], ls='--', lw=2, alpha=0.5)
ax[1].vlines(mean_Da_flights_plume[2], 0, 0.20, color=colores[2], ls='--', lw=2, alpha=0.5)
ax[1].vlines(mean_Da_flights_plume[3], 0, 0.20, color=colores[3], ls='--', lw=2, alpha=0.5)

#%% ## ----------- For the paper -------------###
colores = ["indigo","royalblue","teal",'gold']

j=0

fig, ax = plt.subplots(figsize=(3,3))
plt.subplots_adjust(left=0.25, bottom=0.2, right=0.90, top=0.88)
ax.plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dM'], color=colores[j], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='4h')
ax.plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM']*dfTR_int_0_plume['dM'].sum(),color=colores[j], linestyle='solid', linewidth=1.5,label='4h')
ax.set_xlim(xmin=30,xmax=1000)
ax.set_ylim(ymin=0,ymax=0.20)# before 0.23 #0.20->Mtot 
ax.set_xlabel("$Dp_{BCcore}$ (nm)",size=12)
ax.set_ylabel("dM/dlog($D_{BCcore}$) (µg m$^{-3}$)",size=12)#/$M_{tot}$
ax.set_xscale('log')
#ax.tick_params(axis='both',labelsize=14)

plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/BC_core'+str(j)+'.png', dpi=300)#,transparent=True)

j=1

fig, ax = plt.subplots(figsize=(3,3))
plt.subplots_adjust(left=0.25, bottom=0.2, right=0.90, top=0.88)
ax.plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dM'], color=colores[j], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')
ax.plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM']*dfTR_int_1_plume['dM'].sum(),color=colores[j], linestyle='solid', linewidth=1.5,label='5h')
ax.set_xlim(xmin=30,xmax=1000)
ax.set_ylim(ymin=0,ymax=0.20)# before 0.23 #0.20->Mtot 
ax.set_xlabel("$Dp_{BCcore}$ (nm)",size=12)
ax.set_ylabel("dM/dlog($D_{BCcore}$) (µg m$^{-3}$)",size=12)#/$M_{tot}$
ax.set_xscale('log')
#ax.tick_params(axis='both',labelsize=14)

plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/BC_core'+str(j)+'.png', dpi=300)#,transparent=True)

j=2

fig, ax = plt.subplots(figsize=(3,3))
plt.subplots_adjust(left=0.25, bottom=0.2, right=0.90, top=0.88)
ax.plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dM'], color=colores[j], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')
ax.plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM']*dfTR_int_2_plume['dM'].sum(),color=colores[j], linestyle='solid', linewidth=1.5,label='5h')
ax.set_xlim(xmin=30,xmax=1000)
ax.set_ylim(ymin=0,ymax=0.20)# before 0.23 #0.20->Mtot 
ax.set_xlabel("$Dp_{BCcore}$ (nm)",size=12)
ax.set_ylabel("dM/dlog($D_{BCcore}$) (µg m$^{-3}$)",size=12)#/$M_{tot}$
ax.set_xscale('log')
#ax.tick_params(axis='both',labelsize=14)

plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/BC_core'+str(j)+'.png', dpi=300)#,transparent=True)

j=3

fig, ax = plt.subplots(figsize=(3,3))
plt.subplots_adjust(left=0.25, bottom=0.2, right=0.90, top=0.88)
ax.plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dM'], color=colores[j], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')
ax.plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM']*dfTR_int_3_plume['dM'].sum(),color=colores[j], linestyle='solid', linewidth=1.5,label='5h')
ax.set_xlim(xmin=30,xmax=1000)
ax.set_ylim(ymin=0,ymax=0.20)# before 0.23 #0.20->Mtot 
ax.set_xlabel("$Dp_{BCcore}$ (nm)",size=12)
ax.set_ylabel("dM/dlog($D_{BCcore}$) (µg m$^{-3}$)",size=12)#/$M_{tot}$
ax.set_xscale('log')
#ax.tick_params(axis='both',labelsize=14)

plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/BC_core'+str(j)+'.png', dpi=300)#,transparent=True)


#%% ##
###########################################################################################################################
###############################################################################################################################
#############################################################################################################################

# stop

# #colores = ['rosybrown','lightcoral','coral','tomato','orangered','indianred','brown','firebrick']
# colores = ['black','grey','tomato','darkolivegreen','darkviolet','pink','tomato','cyan']#colores = ['plum','violet','orchid','mediumorchid','slateblue','mediumslateblue','mediumpurple','darkslateblue']


# fig, ax = plt.subplots(figsize=(6,4))  # 1 filas, 2 columnas
# #plt.subplots_adjust(left=0.20, bottom=0.095, right=0.75, top=0.95, wspace=0.35, hspace=0.25)
# plt.subplots_adjust(left=0.20, bottom=0.20, right = 0.68, top=0.9, wspace=0.38, hspace=0)

# # ax.plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dM']/dfTR_int_0_plume['dM'].sum(), color=colores[0], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='4h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dM']/dfTR_int_1_plume['dM'].sum(), color=colores[1], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='5h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dM']/dfTR_int_2_plume['dM'].sum(), color=colores[2], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dM']/dfTR_int_3_plume['dM'].sum(), color=colores[3], marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9h')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_4_plume['D'],dfTR_int_4_plume['dM']/dfTR_int_4_plume['dM'].sum(), color='slategray', marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='7hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_5_plume['D'],dfTR_int_5_plume['dM']/dfTR_int_5_plume['dM'].sum(), color='saddlebrown', marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='8hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_6_plume['D'],dfTR_int_6_plume['dM']/dfTR_int_6_plume['dM'].sum(), color='darkorange', marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='9hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# # ax.plot(dfTR_int_7_plume['D'],dfTR_int_7_plume['dM']/dfTR_int_7_plume['dM'].sum(), color='dodgerblue', marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='>=10hrs')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
# #plt.legend(loc='upper right',fontsize=14)
# ax.plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM'],color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4h')
# ax.plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM'],color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5h')
# ax.plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM'],color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7h')
# ax.plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM'],color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9h')
# # ax.plot(dfF_int_4_plume['x'],dfF_int_4_plume['fM'],color=colores[4], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7hrs')
# # ax.plot(dfF_int_5_plume['x'],dfF_int_5_plume['fM'],color=colores[5], linestyle=linestyles_dict["solid"], linewidth=1.5,label='8hrs')
# # ax.plot(dfF_int_6_plume['x'],dfF_int_6_plume['fM'],color=colores[6], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9hrs')
# # ax.plot(dfF_int_7_plume['x'],dfF_int_7_plume['fM'],color=colores[7], linestyle=linestyles_dict["solid"], linewidth=1.5,label='>=10hrs')
# ax.set_xlim(xmin=30,xmax=1000)
# ax.set_ylim(ymin=0,ymax=0.020) 
# ax.set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# ax.set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax.set_xscale('log')
# #plt.yscale('log')
# #ax[0].grid(True)
# ax.tick_params(axis='both',labelsize=14)
# #ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left',fontsize=14)
# ax.legend(loc='upper right',fontsize=14)

# ax.vlines(mean_Da_flights_plume[0], 0, 0.20, color=colores[0], ls='--', lw=2, alpha=0.5)
# ax.vlines(mean_Da_flights_plume[1], 0, 0.20, color=colores[1], ls='--', lw=2, alpha=0.5)
# ax.vlines(mean_Da_flights_plume[2], 0, 0.20, color=colores[2], ls='--', lw=2, alpha=0.5)
# ax.vlines(mean_Da_flights_plume[3], 0, 0.20, color=colores[3], ls='--', lw=2, alpha=0.5)



# colores = ['black','grey','tomato','darkolivegreen','darkviolet','pink','tomato','cyan']

# fig, ax = plt.subplots(1,2, figsize=(4,4))  # 1 filas, 2 columnas
# plt.subplots_adjust(left=0.15, bottom=0.18, right = 0.85, top=0.9, wspace=0.55, hspace=0.38)
# ax[0].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM']*dfTR_int_0_plume['dM'].sum(),color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4h')
# ax[0].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM']*dfTR_int_1_plume['dM'].sum(),color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5h')
# ax[0].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM']*dfTR_int_2_plume['dM'].sum(),color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7h')
# ax[0].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM']*dfTR_int_3_plume['dM'].sum(),color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9h')
# # ax[0].plot(dfF_int_4_plume['x'],dfF_int_4_plume['fM']*dfTR_int_4_plume['dM'].sum(),color=colores[4], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7hrs')
# # ax[0].plot(dfF_int_5_plume['x'],dfF_int_5_plume['fM']*dfTR_int_5_plume['dM'].sum(),color=colores[5], linestyle=linestyles_dict["solid"], linewidth=1.5,label='8hrs')
# # ax[0].plot(dfF_int_6_plume['x'],dfF_int_6_plume['fM']*dfTR_int_6_plume['dM'].sum(),color=colores[6], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9hrs')
# # ax[0].plot(dfF_int_7_plume['x'],dfF_int_7_plume['fM']*dfTR_int_7_plume['dM'].sum(),color=colores[7], linestyle=linestyles_dict["solid"], linewidth=1.5,label='>=10hrs')
# ax[0].set_xlim(xmin=30,xmax=1000)
# ax[0].set_ylim(ymin=0,ymax=0.25) 
# ax[0].set_xlabel("$Dp_{BCcore}$ [nm]",size=14)
# ax[0].set_ylabel("dM/dlog($D_{rBCcore}$) [µg m$^{-3}$]",size=14)
# ax[0].set_xscale('log')
# #plt.yscale('log')
# #ax[1].grid(True)
# ax[0].tick_params(axis='both',labelsize=14)

# ax[1].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM'],color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4h')
# ax[1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM'],color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5h')
# ax[1].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM'],color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7h')
# ax[1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM'],color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9h')
# ax[1].set_xlim(xmin=30,xmax=1000)
# ax[1].set_ylim(ymin=0,ymax=0.25) 
# ax[1].set_xlabel("$Dp_{BCcore}$ [nm]",size=14)
# ax[1].set_ylabel("dM/dlog($D_{rBCcore}$) [µg m$^{-3}$]",size=14)
# #ax[1].set_xscale('log')
# #plt.yscale('log')
# #ax[1].grid(True)
# ax[1].tick_params(axis='both',labelsize=14)
# ax[1].legend(bbox_to_anchor=(0.65, 1.0), loc='upper left',fontsize=12)#1.05

# ax[0].vlines(mean_Da_flights_plume[0], 0, 0.20, color=colores[0], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[1], 0, 0.20, color=colores[1], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[2], 0, 0.20, color=colores[2], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[3], 0, 0.20, color=colores[3], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[4], 0, 0.20, color=colores[4], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[5], 0, 0.20, color=colores[5], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[6], 0, 0.20, color=colores[6], ls='--', lw=2, alpha=0.5)
# ax[0].vlines(mean_Da_flights_plume[7], 0, 0.20, color=colores[7], ls='--', lw=2, alpha=0.5)
##-----------------------------------------------------------------####
# fig, ax = plt.subplots(2,2, figsize=(8,8))  # 1 filas, 2 columnas
# #plt.subplots_adjust(left=0.20, bottom=0.095, right=0.75, top=0.95, wspace=0.35, hspace=0.25)
# plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.85, top=0.9, wspace=0.55, hspace=0.38)
# ax[0, 0].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fM']*dfTR_int_0_plume['dM'].sum(),color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='<=3hrs')
# ax[0, 0].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fM']*dfTR_int_2_plume['dM'].sum(),color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5hrs')
# ax[0, 0].plot(dfF_int_4_plume['x'],dfF_int_4_plume['fM']*dfTR_int_4_plume['dM'].sum(),color=colores[4], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7hrs')
# ax[0, 0].set_xlim(xmin=30,xmax=1000)
# ax[0, 0].set_ylim(ymin=0,ymax=0.18) 
# ax[0, 0].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[0, 0].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[0, 0].set_ylabel("dM/dlog($D_{rBCcore}$) [µg m$^{-3}$]",size=14)
# ax[0, 0 ].set_xscale('log')
# #plt.yscale('log')
# #ax[0].grid(True)
# ax[0, 0].tick_params(axis='both',labelsize=14)
# ax[0, 0].legend(bbox_to_anchor=(0.60, 1), loc='upper left',fontsize=12)


# ax[0, 1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fM']*dfTR_int_1_plume['dM'].sum(),color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4hrs')
# ax[0, 1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fM']*dfTR_int_3_plume['dM'].sum(),color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='6hrs')
# ax[0, 1].plot(dfF_int_5_plume['x'],dfF_int_5_plume['fM']*dfTR_int_5_plume['dM'].sum(),color=colores[5], linestyle=linestyles_dict["solid"], linewidth=1.5,label='8hrs')
# ax[0, 1].plot(dfF_int_6_plume['x'],dfF_int_6_plume['fM']*dfTR_int_6_plume['dM'].sum(),color=colores[6], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9hrs')
# ax[0, 1].plot(dfF_int_7_plume['x'],dfF_int_7_plume['fM']*dfTR_int_7_plume['dM'].sum(),color=colores[7], linestyle=linestyles_dict["solid"], linewidth=1.5,label='>=10hrs')
# ax[0, 1].set_xlim(xmin=30,xmax=1000)
# ax[0, 1].set_ylim(ymin=0,ymax=0.18) 
# ax[0, 1].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[1].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[0, 1].set_xscale('log')
# #plt.yscale('log')
# #ax[1].grid(True)
# ax[0, 1].tick_params(axis='both',labelsize=14)
# ax[0, 1].legend(bbox_to_anchor=(0.65, 1.0), loc='upper left',fontsize=12)#1.05


# ax[1, 0].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fM']*dfTR_int_0_bkg['dM'].sum(),color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='<=3hrs')
# ax[1, 0].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fM']*dfTR_int_2_bkg['dM'].sum(),color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5hrs')
# ax[1, 0].plot(dfF_int_4_bkg['x'],dfF_int_4_bkg['fM']*dfTR_int_4_bkg['dM'].sum(),color=colores[4], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7hrs')
# ax[1, 0].set_xlim(xmin=30,xmax=1000)
# ax[1, 0].set_ylim(ymin=0,ymax=0.18) 
# ax[1, 0].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[1, 0].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[1, 0].set_ylabel("dM/dlog($D_{rBCcore}$) [µg m$^{-3}$]",size=14)
# ax[1, 0 ].set_xscale('log')
# #plt.yscale('log')
# #ax[0].grid(True)
# ax[1, 0].tick_params(axis='both',labelsize=14)
# ax[1, 0].legend(bbox_to_anchor=(0.60, 1), loc='upper left',fontsize=12)

# ax[1, 1].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fM']*dfTR_int_1_bkg['dM'].sum(),color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4hrs')
# ax[1, 1].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fM']*dfTR_int_2_bkg['dM'].sum(),color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='6hrs')
# ax[1, 1].plot(dfF_int_5_bkg['x'],dfF_int_5_bkg['fM']*dfTR_int_3_bkg['dM'].sum(),color=colores[5], linestyle=linestyles_dict["solid"], linewidth=1.5,label='8hrs')
# ax[1, 1].plot(dfF_int_6_bkg['x'],dfF_int_6_bkg['fM']*dfTR_int_4_bkg['dM'].sum(),color=colores[6], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9hrs')
# ax[1, 1].plot(dfF_int_7_bkg['x'],dfF_int_7_bkg['fM']*dfTR_int_5_bkg['dM'].sum(),color=colores[7], linestyle=linestyles_dict["solid"], linewidth=1.5,label='>=10hrs')
# ax[1, 1].set_xlim(xmin=30,xmax=1000)
# ax[1, 1].set_ylim(ymin=0,ymax=0.18) 
# ax[1, 1].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[1].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[1, 1].set_xscale('log')
# #plt.yscale('log')
# #ax[1].grid(True)
# ax[1, 1].tick_params(axis='both',labelsize=14)
# ax[1, 1].legend(bbox_to_anchor=(0.65, 1.0), loc='upper left',fontsize=12)

# ###-----------------------------###
# fig, ax = plt.subplots(2,2, figsize=(8,8))  # 1 filas, 2 columnas
# #plt.subplots_adjust(left=0.20, bottom=0.095, right=0.75, top=0.95, wspace=0.35, hspace=0.25)
# plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.85, top=0.9, wspace=0.55, hspace=0.38)
# ax[0, 0].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fN']*dfTR_int_0_plume['dN'].sum(),color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='<=3hrs')
# ax[0, 0].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fN']*dfTR_int_2_plume['dN'].sum(),color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5hrs')
# ax[0, 0].plot(dfF_int_4_plume['x'],dfF_int_4_plume['fN']*dfTR_int_4_plume['dN'].sum(),color=colores[4], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7hrs')
# ax[0, 0].set_xlim(xmin=30,xmax=1000)
# ax[0, 0].set_ylim(ymin=0,ymax=350) 
# ax[0, 0].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[0, 0].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[0, 0].set_ylabel("dN/dlog($D_{rBCcore}$) [cm$^{-3}$]",size=14)
# ax[0, 0 ].set_xscale('log')
# #plt.yscale('log')
# #ax[0].grid(True)
# ax[0, 0].tick_params(axis='both',labelsize=14)
# ax[0, 0].legend(bbox_to_anchor=(0.60, 1), loc='upper left',fontsize=12)


# ax[0, 1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fN']*dfTR_int_1_plume['dN'].sum(),color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4hrs')
# ax[0, 1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fN']*dfTR_int_3_plume['dN'].sum(),color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='6hrs')
# ax[0, 1].plot(dfF_int_5_plume['x'],dfF_int_5_plume['fN']*dfTR_int_5_plume['dN'].sum(),color=colores[5], linestyle=linestyles_dict["solid"], linewidth=1.5,label='8hrs')
# ax[0, 1].plot(dfF_int_6_plume['x'],dfF_int_6_plume['fN']*dfTR_int_6_plume['dN'].sum(),color=colores[6], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9hrs')
# ax[0, 1].plot(dfF_int_7_plume['x'],dfF_int_7_plume['fN']*dfTR_int_7_plume['dN'].sum(),color=colores[7], linestyle=linestyles_dict["solid"], linewidth=1.5,label='>=10hrs')
# ax[0, 1].set_xlim(xmin=30,xmax=1000)
# ax[0, 1].set_ylim(ymin=0,ymax=350) 
# ax[0, 1].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[1].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[0, 1].set_xscale('log')
# #plt.yscale('log')
# #ax[1].grid(True)
# ax[0, 1].tick_params(axis='both',labelsize=14)
# ax[0, 1].legend(bbox_to_anchor=(0.65, 1.0), loc='upper left',fontsize=12)#1.05


# ax[1, 0].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fN']*dfTR_int_0_bkg['dN'].sum(),color=colores[0], linestyle=linestyles_dict["solid"], linewidth=1.5,label='<=3hrs')
# ax[1, 0].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fN']*dfTR_int_2_bkg['dN'].sum(),color=colores[2], linestyle=linestyles_dict["solid"], linewidth=1.5,label='5hrs')
# ax[1, 0].plot(dfF_int_4_bkg['x'],dfF_int_4_bkg['fN']*dfTR_int_4_bkg['dN'].sum(),color=colores[4], linestyle=linestyles_dict["solid"], linewidth=1.5,label='7hrs')
# ax[1, 0].set_xlim(xmin=30,xmax=1000)
# ax[1, 0].set_ylim(ymin=0,ymax=120) 
# ax[1, 0].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# ax[1, 0].set_ylabel("dN/dlog($D_{rBCcore}$) [cm$^{-3}$]",size=14)
# ax[1, 0 ].set_xscale('log')
# #plt.yscale('log')
# #ax[0].grid(True)
# ax[1, 0].tick_params(axis='both',labelsize=14)
# ax[1, 0].legend(bbox_to_anchor=(0.60, 1), loc='upper left',fontsize=12)

# ax[1, 1].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fN']*dfTR_int_1_bkg['dN'].sum(),color=colores[1], linestyle=linestyles_dict["solid"], linewidth=1.5,label='4hrs')
# ax[1, 1].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fN']*dfTR_int_2_bkg['dN'].sum(),color=colores[3], linestyle=linestyles_dict["solid"], linewidth=1.5,label='6hrs')
# ax[1, 1].plot(dfF_int_5_bkg['x'],dfF_int_5_bkg['fN']*dfTR_int_3_bkg['dN'].sum(),color=colores[5], linestyle=linestyles_dict["solid"], linewidth=1.5,label='8hrs')
# ax[1, 1].plot(dfF_int_6_bkg['x'],dfF_int_6_bkg['fN']*dfTR_int_4_bkg['dN'].sum(),color=colores[6], linestyle=linestyles_dict["solid"], linewidth=1.5,label='9hrs')
# ax[1, 1].plot(dfF_int_7_bkg['x'],dfF_int_7_bkg['fN']*dfTR_int_5_bkg['dN'].sum(),color=colores[7], linestyle=linestyles_dict["solid"], linewidth=1.5,label='>=10hrs')
# ax[1, 1].set_xlim(xmin=30,xmax=1000)
# ax[1, 1].set_ylim(ymin=0,ymax=120) 
# ax[1, 1].set_xlabel("$Dp_{BCcore}$ (nm)",size=14)
# #ax[1].set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ [µg m$^{-3}$]",size=14)
# ax[1, 1].set_xscale('log')
# #plt.yscale('log')
# #ax[1].grid(True)
# ax[1, 1].tick_params(axis='both',labelsize=14)
# ax[1, 1].legend(bbox_to_anchor=(0.65, 1.0), loc='upper left',fontsize=12)
