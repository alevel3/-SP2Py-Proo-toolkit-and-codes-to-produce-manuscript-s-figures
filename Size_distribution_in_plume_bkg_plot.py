#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  1 15:24:37 2024

@author: velazqueza
"""

##----* The objective of the script is to draw the size distribution of all flights together... ----##
##----  at this point we had cleanned the time series from the launch, landing, vertical profiles and connection with HDTMA *----##

## *-*-* Importation of modules *-*-* ##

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


import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline

## *-*-* Importation of processed files *-*-* ##
# df_total_range_name = 'result_granulos_cible.csv'
# df_fitting_name = 'result_fitting.csv

df_total_range_plume=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_granulos_cible_plume.csv',sep='\t')
df_fitting_plume=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_fitting_plume.csv',sep='\t')


df_total_range_bkg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_granulos_cible_bkg.csv',sep='\t')
df_fitting_bkg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_fitting_bkg.csv',sep='\t')


## ------------------------------------------------------------------------- ##
## -*-* Mean rBC diameter (Da) -*-* ##
## ------------------------------------------------------------------------- ##
##### Sarah def - Pic du Midid - ####
# def diametre_moyen(df, type_granulo):
#     df['D']=pd.to_numeric(df['D'])#d=pd.to_numeric(df['D'])
#     gm=0
#     d=df['D'].min()
#     for d in df['D']:
#         gm+=df.loc[d, type_granulo]*m.log(d+1)
#         d+=1
#     return m.exp(gm/df[type_granulo].sum())

def diametre_moyen(df, type_granulo,diam):##type and diam are in 'str'
    df=df.set_index(diam)
    #print(df.index)
    gm=0
    d=df.index.min()
    for d in df.index:
        gm+=df.loc[d, type_granulo]*m.log(d+1)
        d+=1
    return m.exp(gm/df[type_granulo].sum())

dfTR = [df_total_range_plume, df_total_range_bkg]
mean_Da_flights = []

for j in range(len(dfTR)):
    #mean_Da_vol25 = diametre_moyen(dfTR_SP2_vol25, 'dM','D')
    Da_avg = diametre_moyen(dfTR[j], 'dM','D')
    mean_Da_flights.append(Da_avg)
    

## *-*-*-* Here we plot the mean Da with the fit *-*-* ##
fig, ax = plt.subplots(figsize=(6.5,4))
plt.subplots_adjust(left=0.25, bottom=0.25, right=0.85, top=0.85, wspace=0, hspace=0)
ax.tick_params(axis='both',labelsize=16)

ax.plot(df_fitting_plume['D'],df_fitting_plume['dM/Mtot'],color='red', linestyle='solid', linewidth=1.5,label='Plume')
ax.vlines(mean_Da_flights[0], 0, 0.019, color='red', ls='--', lw=2, alpha=0.5)

ax.plot(df_fitting_bkg['D'],df_fitting_bkg['dM/Mtot'],color='blue', linestyle='solid', linewidth=1.5,label='Bkg')
ax.vlines(mean_Da_flights[1], 0, 0.019, color='blue', ls='--', lw=2, alpha=0.5)

ax.legend(loc='upper right',fancybox=True, shadow=True, fontsize=12)
ax.set_xlim(xmin=50,xmax=1001)
ax.set_ylim(ymin=0,ymax=0.019) 
# plt.xlabel("D (nm)",size=14)
# ax.set_ylabel("dM/dlog(Dp)/Mtot (µg/$m^3$)",size=14)
plt.xlabel("$Dp_{rBCcore}$ (nm)",size=15)
ax.set_ylabel("dM/dlog($D_{rBCcore}$)/$M_{tot}$ $(µg/m^3)$",size=15)
plt.xscale('log')
#plt.yscale('log')
plt.grid(True)

# nom_trace= '/home/velazqueza/ACROSS_spyder/SP2/Outputs/Figures/Fitting_size_distribution/Size_distribution_mean_Da_vFN.tiff'        
# plt.savefig(nom_trace)#,transparent=True)#Exporte. 

## ------------------------------------------------------------------------- ##
##-*** Here you plot the figure of mass concentration and size distribution ***-##
## ------------------------------------------------------------------------- ##

fig, ax = plt.subplots(figsize=(6.5,4))
plt.subplots_adjust(left=0.18, bottom=0.25, right=0.65, top=0.85, wspace=0, hspace=0)
ax.tick_params(axis='both',labelsize=14)

ax.plot(df_total_range_plume['D'],df_total_range_plume['dM'], color='red', marker='o',linestyle='solid',linewidth=0.5, markersize=1,label='Raw data')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax.plot(df_total_range_bkg['D'],df_total_range_bkg['dM'], df_total_range_bkg['dM'].sum(), color='blue', marker='o', linestyle='solid',linewidth=0.5, markersize=1,label='Raw data')#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
ax.plot(df_fitting_plume['D'],df_fitting_plume['dM/Mtot']*df_total_range_plume['dM'].sum(),color='red', linestyle='solid', linewidth=1.5, label='Fit In plume')
ax.plot(df_fitting_bkg['D'],df_fitting_bkg['dM/Mtot']*df_total_range_bkg['dM'].sum(),color='blue', linestyle='solid', linewidth=1.5,label='Fit Background')
ax.vlines(mean_Da_flights[0], 0, 0.130, color='red', ls='-', lw=2, alpha=0.5)
ax.vlines(mean_Da_flights[1], 0, 0.130, color='blue', ls='-', lw=2, alpha=0.5)#loc='upper right',fancybox=True, shadow=True,fontsize=12)
plt.xlabel("$Dp_{BCcore}$ [nm]",size=14)
ax.set_ylabel("dM/dlog($Dp_{BCcore}$) [µg/m$^3$]",size=14)
plt.xscale('log')
ax.set_xlim(xmin=50,xmax=1000)
ax.set_ylim(ymin=0,ymax=0.127) 
ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left',fontsize=12)