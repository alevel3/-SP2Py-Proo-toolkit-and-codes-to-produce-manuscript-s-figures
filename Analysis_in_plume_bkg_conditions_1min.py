#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 31 16:25:23 2024

@author: velazqueza
"""

### -### -------------- This code belongs to the most recient versions of the codes for ACROSS----------- ##
### Date of modification: 31/07/2024

### *-*- Objective: Calculate the distance from Paris center, classify and group into 7 transects -*-*###

###---------------------------------------* Importation of modules *--------------------------------------------##
import math
import os
import glob
import pandas as pd
import netCDF4
import numpy as np
from datetime import date, datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import geopandas as gpd
from shapely.geometry import Point
from scipy.optimize import curve_fit

from scipy.stats import linregress

from matplotlib.dates import DateFormatter,DayLocator
from matplotlib import cm
import shapely
import cartopy.feature as ftr
import netCDF4
import scipy.interpolate as interpolate
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from cartopy.io.img_tiles import OSM
import cartopy.io.img_tiles as cimgt
import cartopy.geodesic as cgeo

from collections import OrderedDict
import matplotlib.text as mtext
from sklearn.metrics import r2_score
### -------------- Funciones utiles ----------------------- ###
###*-*- a. Modelo de regresion lineal simple -*-* ###
def affine_free(x,a,b):
    return a*x+b

def affine(x,a):
    return a*x

###*-*- b. Conversion a condiciones estandar de T and P -*-* ###
def convert_concentration_to_ref_temp_pres(concentration_ambient, ambient_temp_K, ambient_pressure_Pa, ref_temp_K, ref_pressure_Pa):
    concentration_ref = (concentration_ambient * ref_pressure_Pa / ambient_pressure_Pa) * (ambient_temp_K / ref_temp_K)
    return concentration_ref

# def celsius_to_kelvin(celsius):
#     kelvin = celsius + 273.15
#     return kelvin

ref_temp_K = 273.15#°C 293.15 is Temperatura de referecia for 20°C #273.15 is Temperatura de referencia en Kelvin for 0°C
ref_pressure_Pa = 1013.25#hPa #100000  # Presión de referencia en Pascales (100 kPa)

def haversine(lat1, lon1, lat2, lon2):
    # Radio de la Tierra en kilómetros
    R = 6371.0 
    
    # Convertir latitudes y longitudes de grados a radianes
    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)
    
    # Diferencia de latitud y longitud
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    # Fórmula haversine
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    # Distancia en kilómetros
    distance = R * c
    
    return distance


###---------------------------------------* Importation of files *--------------------------------------------------------###

#-> Previous version <-#
# dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Dataframes/In_plume_vs_bkg_1min/'#-> 1min avg
# dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Dataframes/In_plume_vs_bkg_10s/'#-> 10s avg
# save_path = "/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Figures/Evolution_LACs_properties/Updates_04072024/10s/"#'/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Dataframes/Distance_calculation_from_Paris_1min/'


#dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/SP2/Outputs/DataFrames/BC_dfs_plume_bkg/Updated_15042024_10s/'
#'/home/velazqueza/ACROSS_spyder/All_variables/Transport_time_dfs_calc_updated_15042024/'
#"/home/velazqueza/ACROSS_spyder/All_variables/Transport_time_dfs_calc/"

# -> Updated version <- #
dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/'
save_path = "/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/In_plume_bkg_1min/"#'/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Dataframes/Distance_calculation_from_Paris_1min/'


F25_plume = pd.read_csv(dir_path_save_dfs+'F25_inplume.csv',sep='\t')
F26_plume = pd.read_csv(dir_path_save_dfs+'F26_inplume.csv',sep='\t')
F28_plume = pd.read_csv(dir_path_save_dfs+'F28_inplume.csv',sep='\t')
F29_plume = pd.read_csv(dir_path_save_dfs+'F29_inplume.csv',sep='\t')
F30_plume = pd.read_csv(dir_path_save_dfs+'F30_inplume.csv',sep='\t')
F31_plume = pd.read_csv(dir_path_save_dfs+'F31_inplume.csv',sep='\t')
F32_plume = pd.read_csv(dir_path_save_dfs+'F32_inplume.csv',sep='\t')
F33_plume = pd.read_csv(dir_path_save_dfs+'F33_inplume.csv',sep='\t')
F34_plume = pd.read_csv(dir_path_save_dfs+'F34_inplume.csv',sep='\t')
F35_plume = pd.read_csv(dir_path_save_dfs+'F35_inplume.csv',sep='\t')
F36_plume = pd.read_csv(dir_path_save_dfs+'F36_inplume.csv',sep='\t')

F25_plume['TIME']=pd.to_datetime(F25_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F26_plume['TIME']=pd.to_datetime(F26_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F28_plume['TIME']=pd.to_datetime(F28_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F29_plume['TIME']=pd.to_datetime(F29_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F30_plume['TIME']=pd.to_datetime(F30_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F31_plume['TIME']=pd.to_datetime(F31_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F32_plume['TIME']=pd.to_datetime(F32_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F33_plume['TIME']=pd.to_datetime(F33_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F34_plume['TIME']=pd.to_datetime(F34_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F35_plume['TIME']=pd.to_datetime(F35_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F36_plume['TIME']=pd.to_datetime(F36_plume['TIME'], format='%Y-%m-%d %H:%M:%S')

F25_plume['Flight']='F25'
F26_plume['Flight']='F26'
F28_plume['Flight']='F28'
F29_plume['Flight']='F29'
F30_plume['Flight']='F30'
F31_plume['Flight']='F31'
F32_plume['Flight']='F32'
F33_plume['Flight']='F33'
F34_plume['Flight']='F34'
F35_plume['Flight']='F35'
F36_plume['Flight']='F36'

F25_bkg = pd.read_csv(dir_path_save_dfs+'F25_background.csv',sep='\t')
F26_bkg = pd.read_csv(dir_path_save_dfs+'F26_background.csv',sep='\t')
F28_bkg = pd.read_csv(dir_path_save_dfs+'F28_background.csv',sep='\t')
F29_bkg = pd.read_csv(dir_path_save_dfs+'F29_background.csv',sep='\t')
F30_bkg = pd.read_csv(dir_path_save_dfs+'F30_background.csv',sep='\t')
F31_bkg = pd.read_csv(dir_path_save_dfs+'F31_background.csv',sep='\t')
F32_bkg = pd.read_csv(dir_path_save_dfs+'F32_background.csv',sep='\t')
F33_bkg = pd.read_csv(dir_path_save_dfs+'F33_background.csv',sep='\t')
F34_bkg = pd.read_csv(dir_path_save_dfs+'F34_background.csv',sep='\t')
F35_bkg = pd.read_csv(dir_path_save_dfs+'F35_background.csv',sep='\t')
F36_bkg = pd.read_csv(dir_path_save_dfs+'F36_background.csv',sep='\t')

F25_bkg['TIME']=pd.to_datetime(F25_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F26_bkg['TIME']=pd.to_datetime(F26_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F28_bkg['TIME']=pd.to_datetime(F28_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F29_bkg['TIME']=pd.to_datetime(F29_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F30_bkg['TIME']=pd.to_datetime(F30_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F31_bkg['TIME']=pd.to_datetime(F31_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F32_bkg['TIME']=pd.to_datetime(F32_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F33_bkg['TIME']=pd.to_datetime(F33_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F34_bkg['TIME']=pd.to_datetime(F34_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F35_bkg['TIME']=pd.to_datetime(F35_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F36_bkg['TIME']=pd.to_datetime(F36_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')

# F25_bkg['Flight']='F25'
# F26_bkg['Flight']='F26'
###---------------------------------------* Calculation of distance *--------------------------------------------------------###

LAT_Paris = 48.864716
LON_Paris = 2.349014
vols = ['F26','F28','F29','F30','F32','F33','F34','F35','F36']#--Shiping influence -> F25,F31
colors = ['forestgreen','magenta','slategray','saddlebrown','orange','dodgerblue','darkmagenta','lime','black']

flights_plume = [F26_plume,F28_plume,F29_plume,F30_plume,F32_plume,F33_plume,F34_plume,F35_plume,F36_plume]

for j in range(len(flights_plume)):
    print('---- Starting: ',vols[j],' ------')
    #F_vols = vols[j]
    #Fx = flights[j]
    
    flights_plume[j]['dist'] = np.nan
    flights_plume[j]['tmp_hrs'] = np.nan
    #stop
    
    for i in range(len(flights_plume[j])):
        #print(i)
        #print(flights[j]['LAT'][i])
        
        flights_plume[j]['dist'][i] = haversine(LAT_Paris, LON_Paris, flights_plume[j]['LAT'][i], flights_plume[j]['LON'][i])# in kilómetros
        
        flights_plume[j]['tmp_hrs'][i] = ((round(flights_plume[j]['dist'][i],2)*1000)/flights_plume[j]['WS'][i])/3600
        
        
    

del j,i

flights_bkg = [F26_bkg,F28_bkg,F29_bkg,F30_bkg,F32_bkg,F33_bkg,F34_bkg,F35_bkg,F36_bkg]

for j in range(len(flights_bkg)):
    print('---- Starting: ',vols[j],' ------')
    #F_vols = vols[j]
    #Fx = flights[j]
    
    flights_bkg[j]['dist'] = np.nan
    flights_bkg[j]['tmp_hrs'] = np.nan
    #stop
    
    for i in range(len(flights_plume[j])):
        #print(i)
        #print(flights[j]['LAT'][i])
        
        flights_bkg[j]['dist'][i] = haversine(LAT_Paris, LON_Paris, flights_bkg[j]['LAT'][i], flights_bkg[j]['LON'][i])# in kilómetros
        
        flights_bkg[j]['tmp_hrs'][i] = ((round(flights_bkg[j]['dist'][i],2)*1000)/flights_bkg[j]['WS'][i])/3600
        
        
    


plume = pd.concat(flights_plume)
bkg = pd.concat(flights_bkg)

plume['ABS_R'] = plume['EXT_R'] - plume['SCAT_R']
bkg['ABS_R'] = bkg['EXT_R'] - bkg['SCAT_R']

bkg.loc[bkg['ABS_R'] >= 3, 'ABS_R'] = np.nan
plume.loc[plume['ABS_R'] <= 0, 'ABS_R'] = np.nan

plume['ABS_B'] = plume['EXT_B'] - plume['SCAT_B']
bkg['ABS_B'] = bkg['EXT_B'] - bkg['SCAT_B']
bkg.loc[bkg['ABS_B'] <= 0, 'ABS_B'] = np.nan

# m_plume = np.sum(plume['BC_STP'] * plume['ABS_R']) / np.sum(plume['BC_STP'] ** 2)
# y_pred_plume = m_plume * plume['BC_STP']
# m_bkg = np.sum(bkg['BC_STP'] * bkg['ABS_R']) / np.sum(bkg['BC_STP'] ** 2)
# y_pred_bkg = m_bkg * bkg['BC_STP']

# plume.dropna(inplace=True)
# bkg.dropna(inplace=True)

# slope, intercept, r_value, p_value, std_err = linregress(plume['ABS_R'], plume['BC_STP'])
# y_pred_plume2 = slope * plume['ABS_R'] + intercept
# slope2, intercept2, r_value, p_value, std_err = linregress(bkg['ABS_R'], bkg['BC_STP'])
# y_pred_bkg2 = slope2 * bkg['ABS_R'] + intercept2

# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.25, bottom=0.25, right=0.85, top=0.95, wspace=0, hspace=0)
# ax1.plot(plume['BC_STP'],plume['ABS_R'],'or',label='in plume')
# ax1.plot(plume['BC_STP'], y_pred_plume, color='red', label=f'(Slope={m_plume:.2f})')
# #ax1.plot(plume['ABS_R'], y_pred_plume2, color='red', label=f'Línea de Regresión (y={slope:.2f}x + {intercept:.2f})')
# ax1.plot(bkg['BC_STP'],bkg['ABS_R'],'.b',label='background')
# ax1.plot(bkg['BC_STP'], y_pred_bkg, color='blue', label=f'(Slope={m_bkg:.2f})')
# #ax1.plot(bkg['ABS_R'], y_pred_bkg2, color='blue', label=f'Línea de Regresión (y={slope2:.2f}x + {intercept2:.2f})')
# plt.legend()
# ax1.set_xlabel('BC (µg m-3)',size=12)
# ax1.set_ylabel('Coeff absoprtion 630nm (Mm-1)',size=12)
# ax1.set_xlim(0,0.5)
# ax1.set_ylim(0,5)


bkg.loc[bkg['Temp'] <= 14] = np.nan
bkg.loc[bkg['BC_STP'] <= 0.022] = np.nan

plume['MAC'] = plume['ABS_R']/plume['BC_STP']
bkg['MAC'] = bkg['ABS_R']/bkg['BC_STP']

bkg.loc[bkg['MAC'] <= 0, 'MAC'] = np.nan
plume.loc[plume['MAC'] <= 0, 'MAC'] = np.nan
#bkg.loc[bkg['MAC'] >= 34, 'MAC'] = np.nan

plume['SSA_R'] = plume['SCAT_R']/plume['EXT_R']
bkg['SSA_R'] = bkg['SCAT_R']/bkg['EXT_R']

plume['SSA_B'] = plume['SCAT_B']/plume['EXT_B']
bkg['SSA_B'] = bkg['SCAT_B']/bkg['EXT_B']

plume['PM1'] = plume['BC_STP']+plume['Org']+plume['SO4']+plume['NO3']+plume['NH4']+plume['Chl']#plume[['BC_STP','Org','NH4','NO3','SO4','Chl',]].sum(axis=1)
bkg['PM1'] = bkg['BC_STP']+bkg['Org']+bkg['SO4']+bkg['NO3']+bkg['NH4']+bkg['Chl']#bkg[['BC_STP','Org','NH4','NO3','SO4','Chl',]].sum(axis=1)

plume['SIA'] = plume[['NH4','NO3','SO4','Chl',]].sum(axis=1)
bkg['SIA'] = bkg[['NH4','NO3','SO4','Chl',]].sum(axis=1)

plume['LAC'] = plume['BC_STP']+plume['Org']#plume[['BC_STP','Org']].sum(axis=1)
bkg['LAC'] = bkg['BC_STP']+bkg['Org']#bkg[['BC_STP','Org']].sum(axis=1)

plume['NRPM_BC'] = plume[['Org','NH4','NO3','Chl',]].sum(axis=1)/plume['BC_STP']
bkg['NRPM_BC'] = bkg[['Org','NH4','NO3','Chl',]].sum(axis=1)/bkg['BC_STP']

plume.loc[plume['PM1'] <= 0, 'PM1'] = np.nan
bkg.loc[bkg['PM1'] <= 0, 'PM1'] = np.nan

plume.loc[plume['SIA'] <= 0, 'SIA'] = np.nan
bkg.loc[bkg['SIA'] <= 0, 'SIA'] = np.nan

# plume.loc[plume['LAC'] <= 0, 'LAC'] = np.nan
# bkg.loc[bkg['LAC'] <= 0, 'LAC'] = np.nan

plume.loc[plume['NRPM_BC'] <= 0, 'NRPM_BC'] = np.nan
bkg.loc[bkg['NRPM_BC'] <= 0, 'NRPM_BC'] = np.nan


plume['AAE']= -np.log(plume['ABS_B']/plume['ABS_R'])/np.log(450/630)
plume.loc[plume['AAE'] <= 0, 'AAE'] = np.nan
plume.replace([np.inf, -np.inf],np.nan, inplace=True)

plume.loc[plume['AAE'] >= 10, 'MAC'] = np.nan

plume['PCA'] = np.log10(plume['O3']/(plume['NO']+plume['NO2']))


bkg['AAE']= -np.log(bkg['ABS_B']/bkg['ABS_R'])/np.log(450/630)
bkg.loc[bkg['AAE'] <= 0, 'AAE'] = np.nan
bkg.replace([np.inf, -np.inf],np.nan, inplace=True)

bkg['PCA'] = np.log10(bkg['O3']/(bkg['NO']+bkg['NO2']))


plume['SAE']= -np.log(plume['SCAT_B']/plume['SCAT_R'])/np.log(450/630)
plume.loc[plume['SAE'] < -1, 'SAE'] = np.nan
plume.loc[plume['SAE'] > 2.5, 'SAE'] = np.nan
plume.replace([np.inf, -np.inf],np.nan, inplace=True)


bkg['SAE']= -np.log(bkg['SCAT_B']/bkg['SCAT_R'])/np.log(450/630)
bkg.loc[bkg['SAE'] < -1, 'SAE'] = np.nan
bkg.loc[bkg['SAE'] > 2.5, 'SAE'] = np.nan
bkg.replace([np.inf, -np.inf],np.nan, inplace=True)

# plume.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Plume_dfs.csv', index=False)
# bkg.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Bkg_dfs.csv', index=False)

# fig, ax1 = plt.subplots(figsize=(6,4))
# sc=ax1.scatter(plume['PCA'],plume['MAC'], s=50, c=plume['TIME'], cmap='jet')#, vmin=1, vmax=54)#1,100
# cbar = plt.colorbar(sc)
# cbar.ax.set_yticklabels(pd.to_datetime(cbar.get_ticks()).strftime(date_format='%m-%d %H:%M:%S'))

# fig, ax1 = plt.subplots(figsize=(6,4))
# #sc=ax1.scatter(plume['SAE'],plume['AAE'], s=50, c=plume['MAC'], cmap='jet')#, vmin=1, vmax=54)
# #sc=ax1.scatter(bkg['BC_STP'],bkg['ABS_R'], s=50, c=bkg['MAC'], cmap='jet', vmin=1.68, vmax=64.77)
# sc=ax1.scatter(bkg['BC_STP'],bkg['MAC'], s=50, c=bkg['PM1'], cmap='jet', vmin=1, vmax=5)
# cbar = plt.colorbar(sc)
# cbar.set_label('MAC')

################------------------------------------------- MAC vs variables---------------------------------------###############
## 1. Meteorological values ##
# Crear figura y subplots
fig, axs = plt.subplots(2, 2, figsize=(8,4))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)

# Subplot 1: Temperature
axs[0, 0].scatter(plume['Temp'], plume['MAC'], color='red')
axs[0, 0].plot(bkg['Temp'], bkg['MAC'], '.',color='blue')
#axs[0, 0].set_title('Temperature')
axs[0, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 0].set_xlabel('Temperature [$°C$]')

# Subplot 2: RH
axs[0, 1].scatter(plume['RH'], plume['MAC'], color='red')
axs[0, 1].plot(bkg['RH'], bkg['MAC'], '.',color='blue')
axs[0, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 1].set_xlabel('Relative Humidity [ % ]')

# Subplot 3: Pressure
axs[1, 0].scatter(plume['Press'], plume['MAC'], color='red')
axs[1, 0].plot(bkg['Press'], bkg['MAC'], '.',color='blue')
axs[1, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 0].set_xlabel('Pressure [$hPa$]')

# Subplot 4: Wind speed
axs[1, 1].scatter(plume['WS'], plume['MAC'], color='red')
axs[1, 1].plot(bkg['WS'], bkg['MAC'], '.',color='blue')
axs[1, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 1].set_xlabel('Wind speed [m $s^{-1}$]')

## 2. Optical parameters ##
fig, axs = plt.subplots(2, 2, figsize=(8,6))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.12, bottom=0.12, right=0.90, top=0.90, wspace=0.35, hspace=0.50)

# Subplot 1: SSA 630nm
mask_plume = ~np.isnan(plume['SSA_R']) & ~np.isnan(plume['MAC'])
x_clean = plume['SSA_R'][mask_plume]
y_clean = plume['MAC'][mask_plume]
slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
y_pred_plume = slope_plume* x_clean + intercept_plume

axs[0, 0].scatter(plume['SSA_R'], plume['MAC'], color='red')
axs[0, 0].plot(x_clean, y_pred_plume, color='red', label=f'(y={slope_plume:.2f}x + {intercept_plume:.2f} & r={r_value_plume: .2f})')
#axs[0, 0].plot(bkg['SSA_R'], bkg['MAC'], '.',color='blue')
#axs[0, 0].set_title('Temperature')
axs[0, 0].set_ylabel('MAC$_{BC}$ at 630 nm [$m^{2}$ $g^{-1}$]', size=13)
axs[0, 0].set_xlabel('$SSA_{630 nm}$', size=13)
axs[0, 0].legend(loc='center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=11)
axs[0, 0].tick_params(axis='both',labelsize=11)

# Subplot 2: SSA 450nm

mask_plume = ~np.isnan(plume['SSA_B']) & ~np.isnan(plume['MAC'])
x_clean = plume['SSA_B'][mask_plume]
y_clean = plume['MAC'][mask_plume]
slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
y_pred_plume = slope_plume* x_clean + intercept_plume

axs[0, 1].scatter(plume['SSA_B'], plume['MAC'], color='red')
axs[0, 1].plot(x_clean, y_pred_plume, color='red', label=f'(y={slope_plume:.2f}x + {intercept_plume:.2f} & r={r_value_plume: .2f})')
#axs[0, 1].plot(bkg['SSA_B'], bkg['MAC'], '.',color='blue')
axs[0, 1].set_ylabel('MAC$_{BC}$ [$m^{2}$ $g^{-1}$]', size=13)
axs[0, 1].set_xlabel('$SSA_{450 nm}$', size=13)
axs[0, 1].legend(loc='center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=11)
axs[0, 1].tick_params(axis='both',labelsize=11)

# Subplot 3: AAE

mask_plume = ~np.isnan(plume['AAE']) & ~np.isnan(plume['MAC'])
x_clean = plume['AAE'][mask_plume]
y_clean = plume['MAC'][mask_plume]
slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
y_pred_plume = slope_plume* x_clean + intercept_plume

axs[1, 0].scatter(plume['AAE'], plume['MAC'], color='red')
axs[1, 0].plot(x_clean, y_pred_plume, color='red', label=f'(y={slope_plume:.2f}x + {intercept_plume:.2f} & r={r_value_plume: .2f})')
#axs[1, 0].plot(bkg['AAE'], bkg['MAC'], '.',color='blue')
axs[1, 0].set_ylabel('MAC$_{BC}$ at 630 nm [$m^{2}$ $g^{-1}$]', size=13)
axs[1, 0].set_xlabel('$AAE_{450 -630 nm}$', size=13)
axs[1, 0].legend(loc='center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=11)
axs[1, 0].tick_params(axis='both',labelsize=11)

# Subplot 4: SAE

mask_plume = ~np.isnan(plume['SAE']) & ~np.isnan(plume['MAC'])
x_clean = plume['SAE'][mask_plume]
y_clean = plume['MAC'][mask_plume]
slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
y_pred_plume = slope_plume* x_clean + intercept_plume

axs[1, 1].scatter(plume['SAE'], plume['MAC'], color='red')
axs[1, 1].plot(x_clean, y_pred_plume, color='red', label=f'(y={slope_plume:.2f}x + {intercept_plume:.2f} & r={r_value_plume: .2f})')
#axs[1, 1].plot(bkg['SAE'], bkg['MAC'], '.',color='blue')
axs[1, 1].set_ylabel('MAC$_{BC}$ at 630 nm [$m^{2}$ $g^{-1}$]', size=13)
axs[1, 1].set_xlabel('$SAE_{450 -630 nm}$', size=13)
axs[1, 1].legend(loc='center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=11)
axs[1, 1].tick_params(axis='both',labelsize=11)


## 3. PM ##
fig, axs = plt.subplots(2, 2, figsize=(8,4))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)

# Subplot 1: SSA 630nm
axs[0, 0].scatter(plume['PM1'], plume['MAC'], color='red')
axs[0, 0].plot(bkg['PM1'], bkg['MAC'], '.',color='blue')
#axs[0, 0].set_title('Temperature')
axs[0, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 0].set_xlabel('$PM_{1}$ [µg $m^{-3}$]')
axs[0, 0].set_xlim(1,10)

# Subplot 2: SSA 450nm
axs[0, 1].scatter(plume['NRPM_BC'], plume['MAC'], color='red')
axs[0, 1].plot(bkg['NRPM_BC'], bkg['MAC'], '.',color='blue')
axs[0, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 1].set_xlabel('[$NRPM_{1}$]/[BC]')

# Subplot 3: Pressure
axs[1, 0].scatter(plume['SIA']/plume['PM1'], plume['MAC'], color='red')
axs[1, 0].plot(bkg['SIA']/bkg['PM1'], bkg['MAC'], '.',color='blue')
axs[1, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 0].set_xlabel('[Inorganic aerosols]/[$PM_1$]')
axs[1, 0].set_xlim(0.2,0.8)

# Subplot 4: Wind speed
axs[1, 1].scatter(plume['LAC']/plume['PM1'], plume['MAC'], color='red')
axs[1, 1].plot(bkg['LAC']/bkg['PM1'], bkg['MAC'], '.',color='blue')
axs[1, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 1].set_xlabel('[Carbonaceous aerosols]/[$PM_1$]')
axs[1, 1].set_xlim(0.2,0.8)

## 3. AMS Chemical species ##
fig, axs = plt.subplots(2, 2, figsize=(8,4))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)

# Subplot 1: Organics
axs[0, 0].scatter(plume['Org'], plume['MAC'], color='red')
axs[0, 0].plot(bkg['Org'], bkg['MAC'], '.',color='blue')
#axs[0, 0].set_title('Temperature')
axs[0, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 0].set_xlabel('Organics [µg $m^{-3}$]')
axs[0, 0].set_xlim(0.8,3.5)

# Subplot 2: SO4
axs[0, 1].scatter(plume['SO4'], plume['MAC'], color='red')
axs[0, 1].plot(bkg['SO4'], bkg['MAC'], '.',color='blue')
axs[0, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 1].set_xlabel('SO$_{4}$ [µg $m^{-3}$]')

# Subplot 3: NO3
axs[1, 0].scatter(plume['NO3'], plume['MAC'], color='red')
axs[1, 0].plot(bkg['NO3'], bkg['MAC'], '.',color='blue')
axs[1, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 0].set_xlabel('NO$_{3}$ [µg $m^{-3}$]')
axs[1, 0].set_xlim(0.11,0.8)

# Subplot 4: NH4
axs[1, 1].scatter(plume['NH4'], plume['MAC'], color='red')
axs[1, 1].plot(bkg['NH4'], bkg['MAC'], '.',color='blue')
axs[1, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 1].set_xlabel('NH$_{4}$ [µg $m^{-3}$]')
#axs[1, 1].set_xlim(0.15,0.8)

## 4. Gas species ##
fig, axs = plt.subplots(2, 2, figsize=(8,4))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)

# Subplot 1: Organics
axs[0, 0].scatter(plume['PCA'], plume['MAC'], color='red')
axs[0, 0].plot(bkg['PCA'], bkg['MAC'], '.',color='blue')
#axs[0, 0].set_title('Temperature')
axs[0, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 0].set_xlabel('Photochemical age proxy [Log$_{10}$(O$_{3}$/NO$_{x}$)]')
axs[0, 0].set_xlim(0.85,1.52)#.set_xlim(0.8,3.5)

# Subplot 2: SO4
axs[0, 1].scatter(plume['ONs'], plume['MAC'], color='red')
axs[0, 1].plot(bkg['ONs'], bkg['MAC'], '.',color='blue')
axs[0, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[0, 1].set_xlabel('Organo-nitrates [ppb]')
axs[0, 1].set_xlim(0,2.5)

# Subplot 3: NO3
axs[1, 0].scatter(plume['NO'], plume['MAC'], color='red')
axs[1, 0].plot(bkg['NO'], bkg['MAC'], '.',color='blue')
axs[1, 0].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 0].set_xlabel('NO [ppb]')
#axs[1, 0].set_xlim(0.11,0.8)

# Subplot 4: NH4
axs[1, 1].scatter(plume['O3'], plume['MAC'], color='red')
axs[1, 1].plot(bkg['O3'], bkg['MAC'], '.',color='blue')
axs[1, 1].set_ylabel('MAC [$m^{2}$ $g^{-1}$]')
axs[1, 1].set_xlabel('O$_{3}$ [ppb]')
#axs[1, 1].set_xlim(0.85,1.5)


###-------------------- BC: CO ratio -----------------------###
list_exc_co=[]
Ratio_BC_CO_exc = []
rsquared=[]
xx=np.arange(0,100)

##**** plume*****###
x=plume['CO']#plume['CO']
y=plume['BC_STP']*1000#plume['BC_STP']* 1000

mask_plume = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_plume]
y_clean = y[mask_plume]

slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
#list_exc_co.append(exc_co)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_plume = y_clean/(x_clean-exc_co)#(x_clean)/(y_clean-exc_co)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_plume = x_clean-exc_co
y_plume = y_clean

popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
print(*popt_a_plume)



###****-- bkg --****###
x=bkg['CO']#plume['CO']
y=bkg['BC_STP']*1000#plume['BC_STP']* 1000

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value_bkg, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_bkg = y_clean/(x_clean-exc_co)#(x_clean)/(y_clean-exc_co)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_bkg = x_clean-exc_co
y_bkg = y_clean

popt_a_bkg, pcov_a_bkg = curve_fit(affine, x_bkg, y_bkg)
print(*popt_a_bkg)
print('--------------------------')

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

fig = plt.figure(figsize=(7.8,5.8))
plt.subplots_adjust(left=0.10, bottom=0.15, right=0.50, top=0.95, wspace=0, hspace=0)
#plt.title('rBC/ΔCO in-plume conditions',fontsize=17,pad=10)#
ax=plt.subplot(111)

ax.plot(x_plume, y_plume, 'o', color= 'red',label='In plume')
ax.plot(xx, popt_a_plume*xx, '-', color= 'red', label=f'y={popt_a_plume[0]:.2f}')#& Rsquared:{r_value_plume:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
ax.plot(x_bkg, y_bkg, '.', color= 'blue',label='Background')
ax.plot(xx, popt_a_bkg*xx, '-', color= 'blue', label=f'y={popt_a_bkg[0]:.2f}')#  & Rsquared:{r_value_bkg:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
ax.legend()
plt.plot(xx, 7.5*xx, linestyle=linestyles_dict["loosely dashdotdotted"], color= 'black', label='Andreae et Merlet 2001 (Biofuel: 7.5)')
plt.plot(xx, 1.4*xx, '--', color= 'black', label='Baugmgartner et al. 2007 (urban, Mexico city: 1.4)')
plt.plot(xx, 7.6*xx, linestyle=linestyles_dict["densely dashdotted"], color= 'black', label='Spackman et al. 2008 (urban, Huston-USA: 7.6)')
plt.plot(xx, 0.8*xx, ':', color= 'black', label='McMeeking et al. 2010 (urban, Cabauw, Netherlands: 0.8)')
plt.plot(xx, 3.5*xx, ':', color= 'black', label='McMeeking et al. 2010 (urban, NW-Europe: 3.5)')
plt.plot(xx, 4.9*xx, ':', color= 'black', label='McMeeking et al. 2010 (urban, Northern Germany: 4.9)')
plt.plot(xx, 0.5*xx, '-.', color= 'black', label='Liu et al. 2010 (LRT, Switzerland: 0.5)')
plt.plot(xx, 5.7*xx, linestyle=linestyles_dict["loosely dotted"], color= 'black', label='Kondo et al. 2010 (Fossil Fuel, Japon: 5.7)')
plt.plot(xx, 3.1*xx, linestyle=linestyles_dict["densely dashed"], color= 'black', label='Sahu et al. 2012 (urban, California-USA: 3.1)')
plt.plot(xx, 5.6*xx, linestyle=linestyles_dict["solid"], color= 'black', label='Shores et al. 2013 (urban, Tijuana: 5.6)')
plt.plot(xx, 8.0*xx, linestyle=linestyles_dict["solid"], color= 'black', label='Pai et al. 2019 (mixed pollution, China: 8.0)')

ax.set_ylabel('ΔBC [ng $m^{-3}$]',color='black',size=15)
ax.set_xlabel('ΔCO [ppb]',color='black',size=15)
ax.set_ylim(0,400)
ax.set_xlim(0,90)
ax.tick_params(axis='y', labelsize=13)
ax.tick_params(axis='x', labelsize=13)

# Legend
class LegendTitle(object):
    def __init__(self, text_props=None):
        self.text_props = text_props or {}
        super(LegendTitle, self).__init__()

    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        x0, y0 = handlebox.xdescent, handlebox.ydescent
        title = mtext.Text(x0, y0, orig_handle, usetex=True, **self.text_props)
        handlebox.add_artist(title)
        return title
        

# legend_text_props = {'fontsize': 12} 

handles, labels = ax.get_legend_handles_labels()
handles.insert(0, 'This work:')
labels.insert(0, '')

handles.insert(5, 'References:')
labels.insert(5, '')

legend=ax.legend(handles, labels, handler_map={str: LegendTitle({'fontsize': 14, 'fontstyle':'oblique'})},bbox_to_anchor=(1.02,1.02), loc="upper left", frameon=False)

for text in legend.texts:
    text.set_fontsize(12)

#ax.legend(bbox_to_anchor=(1.02,1.02), loc="upper left")

# save_path = '/home/velazqueza/ACROSS_spyder/All_variables/Scatterplot'
# plt.savefig(os.path.join(save_path,"BC_COexcess_inplume_updated_a_ini_30january2024.png"),transparent=True,dpi=300)

# fig, ax = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.25, bottom=0.25, right=0.85, top=0.95, wspace=0, hspace=0)
# ax.plot(x_plume, y_plume, 'o', color= 'red',label='In plume')
# ax.plot(xx, popt_a_plume*xx, '-', color= 'red', label=f'y={popt_a_plume[0]:.2f} & R^2:{r_value_plume:.2f}')#'y=' + str(round(popt_a_plume[0],2)))
# ax.plot(x_bkg, y_bkg, '.', color= 'blue',label='Background')
# ax.plot(xx, popt_a_bkg*xx, '--', color= 'blue', label=f'y={popt_a_bkg[0]:.2f} & R^2:{r_value_bkg:.2f}')#'y=' + str(round(popt_a_plume[0],2)))
# ax.legend()
# ax.set_ylim(0,400)
# ax.set_xlim(0,90)
# ax.set_ylabel('BC [µg m$^{-3}$]')
# ax.set_xlabel('ΔCO [ppbv$^{-1}$]')


Ratio_plume = y_plume/x_plume
Ratio_bkg = y_bkg/x_bkg


###-----    MAC vs BC:CO -------- ####

MAC_plume = plume['MAC'][mask_plume]
MAC_bkg = bkg['MAC'][mask_bkg]

mask = ~np.isnan(MAC_plume)
MAC_plume = MAC_plume[mask]
Ratio_plume = Ratio_plume[mask]

slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(Ratio_plume, MAC_plume)
y_pred_plume = slope_plume* Ratio_plume + intercept_plume

round(np.corrcoef(Ratio_plume, MAC_plume)[0,1],3)## ---> same as r_value

m_plume = np.sum(Ratio_plume * MAC_plume) / np.sum(Ratio_plume ** 2)
y_pred_plume = m_plume * Ratio_plume

#r_squared = r2_score(MAC_plume, y_pred)

mask2 = ~np.isnan(MAC_bkg)
MAC_bkg = MAC_bkg[mask2]
Ratio_bkg = Ratio_bkg[mask2]

slope_bkg, intercept_bkg, r_value_bkg, p_value, std_err = linregress(Ratio_bkg, MAC_bkg)
y_pred_bkg = slope_bkg* Ratio_bkg + intercept_bkg

fig, ax1 = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.15, bottom=0.25, right=0.75, top=0.95, wspace=0, hspace=0)
ax1.plot(Ratio_plume, MAC_plume,'or',label='in plume')
ax1.plot(Ratio_plume, y_pred_plume, color='red', label=f'y={slope_plume:.2f}x + {intercept_plume:.2f} & r={r_value_plume: .2f}')
#ax1.plot(Ratio_bkg, MAC_bkg,'ob',label='background')
# ax1.plot(Ratio_bkg, y_pred_bkg, color='blue', label=f'Lineal regression (y={slope_bkg:.2f}x + {intercept_bkg:.2f} & r={r_value_bkg: .2f})')
plt.legend(bbox_to_anchor=(0.40, 1), loc='upper left',fontsize=12)
ax1.set_xlabel('ΔBC/ΔCO [ng $m^{-3}$ ppb]',color='black',size=15)#v$^{-1}$
ax1.set_ylabel('MAC$_{BC}$ 630nm [$m^{2}$ $g^{-1}$]',color='black',size=15)
ax1.set_ylim(0,33)
ax1.set_xlim(1.2,6.5)
ax1.tick_params(axis='y', labelsize=13)
ax1.tick_params(axis='x', labelsize=13)

stop

# Var_plume = plume['WD'][mask_plume]
# Var_bkg = bkg['PCA'][mask_bkg]

# mask = ~np.isnan(Var_plume)
# Var_plume = Var_plume[mask]
# Ratio_plume = Ratio_plume[mask]

# slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(Ratio_plume, Var_plume)
# y_pred_plume = slope_plume* Ratio_plume + intercept_plume

# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.15, bottom=0.15, right=0.85, top=0.95, wspace=0, hspace=0)
# #sns.scatterplot(data=data, x='x', y='y', hue='Flight')
# sc=ax1.scatter(x_plume, y_plume, s=50, c=Var_plume, cmap='jet', vmin=Var_plume.dropna().quantile(0.25), vmax=Var_plume.dropna().quantile(0.75))
# ax1.plot(xx, popt_a_plume*xx, '-', color= 'black')
# cbar = plt.colorbar(sc)
# #cbar.ax.set_yticklabels(pd.to_datetime(cbar.get_ticks()).strftime(date_format='%m-%d %H:%M:%S'))
# ax1.set_ylabel('BC [ng $m^{-3}$]',color='black',size=15)
# ax1.set_xlabel('ΔCO [ppbv]',color='black',size=15)
# ax1.set_ylim(0,400)
# ax1.set_xlim(0,90)
# ax1.tick_params(axis='y', labelsize=13)
# ax1.tick_params(axis='x', labelsize=13)


# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.15, bottom=0.25, right=0.75, top=0.95, wspace=0, hspace=0)
# ax1.plot(Ratio_plume, Var_plume,'or',label='in plume')
# ax1.plot(Ratio_plume, y_pred_plume, color='red', label=f'Lineal regression (y={slope_plume:.2f}x + {intercept_plume:.2f} & r={r_value_plume: .2f})')
# # ax1.plot(Ratio_bkg, MAC_bkg,'ob',label='background')
# # ax1.plot(Ratio_bkg, y_pred_bkg, color='blue', label=f'Lineal regression (y={slope_bkg:.2f}x + {intercept_bkg:.2f} & r={r_value_bkg: .2f})')
# plt.legend(bbox_to_anchor=(0.50, 1), loc='upper left',fontsize=12)
# ax1.set_xlabel('BC:ΔCO [ppbv ng $m^{-3}$]',color='black',size=15)
# ax1.set_ylabel('Log$_{10}$(O$_{3}$/NOx)',color='black',size=15)
# #ax1.set_ylim(0,45)
# ax1.set_xlim(0,8)
# ax1.tick_params(axis='y', labelsize=13)
# ax1.tick_params(axis='x', labelsize=13)


###------------------------------------------------------- Plotting by flight ---------------------------####
vuelos = ['F26','F28','F29','F30','F32','F33','F34','F35','F36']

for j in range(len(flights_plume)):
    print('---- Starting: ',vuelos[j],' ------')
    #F_vols = vols[j]
    flights_plume[j]['ABS_R'] = flights_plume[j]['EXT_R']-flights_plume[j]['SCAT_R']
    flights_plume[j].loc[flights_plume[j]['ABS_R'] <= 0, 'ABS_R'] = np.nan
    
    flights_plume[j]['MAC'] = flights_plume[j]['ABS_R']/flights_plume[j]['BC_STP']
    
    flights_plume[j]['SSA_R'] = flights_plume[j]['SCAT_R']/flights_plume[j]['EXT_R']
    flights_plume[j].loc[flights_plume[j]['SSA_R'] > 1 , 'SSA_R'] = np.nan
    
    
    if flights_plume[j]['EXT_B'].count() > 0:
        print('good')
        flights_plume[j]['ABS_B'] = flights_plume[j]['EXT_B']-flights_plume[j]['SCAT_B']
        flights_plume[j].loc[flights_plume[j]['ABS_B'] <= 0, 'ABS_B'] = np.nan
        
        flights_plume[j]['AAE']= -np.log(flights_plume[j]['ABS_B']/flights_plume[j]['ABS_R'])/np.log(450/630)
        flights_plume[j].loc[flights_plume[j]['AAE'] <= 0, 'AAE'] = np.nan
        flights_plume[j].replace([np.inf, -np.inf],np.nan, inplace=True)
        
        flights_plume[j]['SSA_B'] = flights_plume[j]['SCAT_B']/flights_plume[j]['EXT_B']
        
    if 'NO2' in flights_plume[j]:
        flights_plume[j]['PCA'] = np.log10(flights_plume[j]['O3']/(flights_plume[j]['NO']+flights_plume[j]['NO2']))
    


for j in range(len(flights_bkg)):
    print('---- Starting: ',vuelos[j],' ------')
    
    flights_bkg[j].loc[flights_bkg[j]['Temp'] <= 14] = np.nan
    flights_bkg[j].loc[flights_bkg[j]['BC_STP'] <= 0.022] = np.nan
    
    #F_vols = vols[j]
    flights_bkg[j]['ABS_R'] = flights_bkg[j]['EXT_R']-flights_bkg[j]['SCAT_R']
    flights_bkg[j].loc[flights_bkg[j]['ABS_R'] <= 0, 'ABS_R'] = np.nan
    
    flights_bkg[j]['MAC'] = flights_bkg[j]['ABS_R']/flights_bkg[j]['BC_STP']
    
    flights_bkg[j]['SSA_R'] = flights_bkg[j]['SCAT_R']/flights_bkg[j]['EXT_R']
    flights_bkg[j].loc[flights_bkg[j]['SSA_R'] > 1, 'SSA_R'] = np.nan
    
    
    if flights_bkg[j]['EXT_B'].count() > 0:
        print('good')
        flights_bkg[j]['ABS_B'] = flights_bkg[j]['EXT_B']-flights_bkg[j]['SCAT_B']
        flights_bkg[j].loc[flights_bkg[j]['ABS_B'] <= 0, 'ABS_B'] = np.nan
        
        flights_bkg[j]['AAE']= -np.log(flights_bkg[j]['ABS_B']/flights_bkg[j]['ABS_R'])/np.log(450/630)
        flights_bkg[j].loc[flights_bkg[j]['AAE'] <= 0, 'AAE'] = np.nan
        flights_bkg[j].replace([np.inf, -np.inf],np.nan, inplace=True)
        
        flights_bkg[j]['SSA_B'] = flights_bkg[j]['SCAT_B']/flights_bkg[j]['EXT_B']
        
    if 'NO2' in flights_bkg[j]:
        flights_bkg[j]['PCA'] = np.log10(flights_bkg[j]['O3']/(flights_bkg[j]['NO']+flights_bkg[j]['NO2']))
    
    


stop

colores = ['red','magenta','forestgreen','purple','grey','saddlebrown','orange','dodgerblue','darkmagenta','lime','black']

list_exc_co_plume=[]
list_exc_co_bkg=[]
Ratio_BC_CO_exc_plume = []
Ratio_BC_CO_exc_bkg = []
rsquared_plume=[]
rsquared_bkg=[]
xx=np.arange(0,100)


###---------- CO to BC ratio -------------###
fig, ax = plt.subplots( figsize=(6,4))
plt.subplots_adjust(left=0.12, bottom=0.15, right=0.50, top=0.95, wspace=0, hspace=0)
#plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.75, top=0.9, wspace=0.35, hspace=0.38)
fig2, ax2 = plt.subplots( figsize=(4,4))
plt.subplots_adjust(left=0.25, bottom=0.15, right=0.95, top=0.95, wspace=0, hspace=0)

for j in range(len(flights_plume)):
    
    if 'CO' in flights_plume[j]:
        
        ####-------------------** IN PLUME **-----------------------------###
        df=flights_plume[j]
        
        x=flights_plume[j]['CO']#plume['CO']
        y=flights_plume[j]['BC_STP']*1000#plume['BC_STP']* 1000
        
        mask_plume = ~np.isnan(x) & ~np.isnan(y)
        x_clean = x[mask_plume]
        y_clean = y[mask_plume]
        
        slope_plume, intercept_plume, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
        y_pred_plume = slope_plume * x_clean + intercept_plume
        
        popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
        print(*popt_a)
        
        ###------------ Excess calculation ---------##
        exc_co = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
        
        list_exc_co_plume.append(exc_co)
        rsquared_plume.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))
        
        BC_COexc_co = (x_clean)/(y_clean-exc_co)
        Ratio_BC_CO_exc_plume.append(BC_COexc_co.mean())
        
        x_plume = x_clean-exc_co
        y_plume = y_clean
        
        popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
        print(*popt_a_plume)
        
        ####-------------------** BKG **-----------------------------###
        df2=flights_bkg[j]
        
        x=flights_bkg[j]['CO']#plume['CO']
        y=flights_bkg[j]['BC_STP']*1000#plume['BC_STP']* 1000
        
        mask_bkg = ~np.isnan(x) & ~np.isnan(y)
        x_clean = x[mask_bkg]
        y_clean = y[mask_bkg]
        
        slope_bkg, intercept_bkg, r_value_bkg, p_value, std_err = linregress(x_clean, y_clean)
        y_pred_bkg = slope_bkg * x_clean + intercept_bkg
        
        popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
        print(*popt_a)
        
        ###------------ Excess calculation ---------##
        exc_co = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
        
        list_exc_co_bkg.append(exc_co)
        rsquared_bkg.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))
        
        BC_COexc_co = (x_clean)/(y_clean-exc_co)
        Ratio_BC_CO_exc_bkg.append(BC_COexc_co.mean())
        
        x_bkg = x_clean-exc_co
        y_bkg = y_clean
        
        popt_a_bkg, pcov_a_bkg = curve_fit(affine, x_bkg, y_bkg)
        print(*popt_a_bkg)
        
        if rsquared_plume[j] > 0.25 and 'AAE' in flights_plume[j]:
            #Var_plume = flights_plume[j]['PCA'][mask_plume]
            ax.plot(x_plume, y_plume, 'o', color= colores[j],label=vuelos[j])
            ax.plot(xx, popt_a_plume*xx, '-', color= colores[j], label=f'y={popt_a_plume[0]:.2f}')
            #sc=ax.scatter(x_plume, y_plume, s=50, c= Var_plume , cmap='jet', vmin=Var_plume.dropna().quantile(0.25), vmax=Var_plume.dropna().quantile(0.75))
            ax2.plot(y_plume/x_plume,flights_plume[j]['AAE'][mask_plume], 'o', color= colores[j],label=vuelos[j])
            
        if rsquared_bkg[j] > 0.25 and 'AAE' in flights_bkg[j]:
            #Var_bkg = flights_bkg[j]['PCA'][mask_bkg]
            ax.plot(x_bkg, y_bkg, '.', color= colores[j] ,label=vuelos[j])
            ax.plot(xx, popt_a_bkg*xx, '--', color= colores[j], label=f'y={popt_a_bkg[0]:.2f}')#
            #sc=ax.scatter(x_bkg, y_bkg, s=50, c=Var_bkg, cmap='jet', vmin=Var_bkg.dropna().quantile(0.25), vmax=Var_bkg.dropna().quantile(0.75))
            ax2.plot(y_bkg/x_bkg,flights_bkg[j]['AAE'][mask_bkg], '.', color= colores[j] ,label=vuelos[j])
            
        
        # ax.plot(x_plume, y_plume, 'o', color= colores[j],label='In plume')
        # ax.plot(xx, popt_a_plume*xx, '-', color= colores[j], label=f'y={popt_a_plume[0]:.2f}')#& Rsquared:{r_value_plume:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
        # ax.plot(x_bkg, y_bkg, '.', color= colores[j] ,label='Background')
        # ax.plot(xx, popt_a_bkg*xx, '-', color= colores[j], label=f'y={popt_a_bkg[0]:.2f}')#  & Rsquared:{r_value_bkg:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
        
    else:
        print('not PICARRO data availible')
        
        

# ax.plot(xx, 1.4*xx, '--', color= 'black', label='Baugmgartner et al. 2007 (urban, Mexico)')
# ax.plot(xx, 0.8*xx, ':', color= 'black', label='McMeeking et al. 2010 (urban, NW-Europe)')
# ax.plot(xx, 6.2*xx, ':', color= 'black', label='McMeeking et al. 2010 (urban, NW-Europe)')#Netherlands
# ax.plot(xx, 0.5*xx, '-.', color= 'black', label='Liu et al. 2010 (LRT, Switzerland)')
# ax.plot(xx, 10*xx, linestyle=linestyles_dict["loosely dashdotdotted"], color= 'black', label='Warneke et al. 2009 (BB,Kazakhstan)')
# ax.plot(xx, 7.6*xx, linestyle=linestyles_dict["densely dashdotted"], color= 'black', label='Denjean et al. 2020 (BB, Africa)')

#cbar = plt.colorbar(sc)
#cbar.set_label('AAE$_{450-630nm}$')
ax.set_ylabel('BC [ng $m^{-3}$]',color='black',size=15)
ax.set_xlabel('ΔCO [ppbv]',color='black',size=15)
ax.set_ylim(0,400)
ax.set_xlim(0,90)
ax.tick_params(axis='y', labelsize=13)
ax.tick_params(axis='x', labelsize=13)
ax.legend(bbox_to_anchor=(1.45, 1), loc='upper left',fontsize=12,ncol=2)

ax2.set_xlabel('BC/ΔCO [ng $m^{-3}$]',color='black',size=15)
ax2.set_ylabel('AAE$_{450-630nm}$',color='black',size=15)
#ax2.set_ylim(0.75,1)
ax.set_xlim(0,8)
ax2.tick_params(axis='y', labelsize=13)
ax2.tick_params(axis='x', labelsize=13)
# ax.legend(bbox_to_anchor=(1.45, 1), loc='upper left',fontsize=12,ncol=2)


##------ Boxplots -------###

#flights_plume = [F26_plume,F28_plume,F29_plume,F30_plume,F32_plume,F33_plume,F34_plume,F35_plume,F36_plume]

# MAC_bkg6 = flights_bkg[6]['MAC'].dropna(inplace=True)
# MAC_bkg6.dropna(inplace=True)


plume_BC = [flights_plume[0]['BC_STP'][~np.isnan(flights_plume[0]['BC_STP'])],flights_plume[1]['BC_STP'][~np.isnan(flights_plume[1]['BC_STP'])],flights_plume[2]['BC_STP'][~np.isnan(flights_plume[2]['BC_STP'])],flights_plume[3]['BC_STP'][~np.isnan(flights_plume[3]['BC_STP'])],flights_plume[4]['BC_STP'][~np.isnan(flights_plume[4]['BC_STP'])],flights_plume[5]['BC_STP'][~np.isnan(flights_plume[5]['BC_STP'])],
            flights_plume[6]['BC_STP'][~np.isnan(flights_plume[6]['BC_STP'])],flights_plume[7]['BC_STP'][~np.isnan(flights_plume[7]['BC_STP'])],flights_plume[8]['BC_STP'][~np.isnan(flights_plume[8]['BC_STP'])]]

bkg_BC = [flights_bkg[0]['BC_STP'][~np.isnan(flights_bkg[0]['BC_STP'])],flights_bkg[1]['BC_STP'][~np.isnan(flights_bkg[1]['BC_STP'])],flights_bkg[2]['BC_STP'][~np.isnan(flights_bkg[2]['BC_STP'])],flights_bkg[3]['BC_STP'][~np.isnan(flights_bkg[3]['BC_STP'])],flights_bkg[4]['BC_STP'][~np.isnan(flights_bkg[4]['BC_STP'])],flights_bkg[5]['BC_STP'][~np.isnan(flights_bkg[5]['BC_STP'])],
          flights_bkg[6]['BC_STP'][~np.isnan(flights_bkg[6]['BC_STP'])],flights_bkg[7]['BC_STP'][~np.isnan(flights_bkg[7]['BC_STP'])],flights_bkg[8]['BC_STP'][~np.isnan(flights_bkg[8]['BC_STP'])]]

plume_abs630 = [flights_plume[0]['ABS_R'][~np.isnan(flights_plume[0]['ABS_R'])],flights_plume[1]['ABS_R'][~np.isnan(flights_plume[1]['ABS_R'])],flights_plume[2]['ABS_R'][~np.isnan(flights_plume[2]['ABS_R'])],flights_plume[3]['ABS_R'][~np.isnan(flights_plume[3]['ABS_R'])],flights_plume[4]['ABS_R'][~np.isnan(flights_plume[4]['ABS_R'])],
                flights_plume[5]['ABS_R'][~np.isnan(flights_plume[5]['ABS_R'])],flights_plume[6]['ABS_R'][~np.isnan(flights_plume[6]['ABS_R'])],flights_plume[7]['ABS_R'][~np.isnan(flights_plume[7]['ABS_R'])],flights_plume[8]['ABS_R'][~np.isnan(flights_plume[8]['ABS_R'])]]

bkg_abs630 = [flights_bkg[0]['ABS_R'][~np.isnan(flights_bkg[0]['ABS_R'])],flights_bkg[1]['ABS_R'][~np.isnan(flights_bkg[1]['ABS_R'])],flights_bkg[2]['ABS_R'][~np.isnan(flights_bkg[2]['ABS_R'])],flights_bkg[3]['ABS_R'][~np.isnan(flights_bkg[3]['ABS_R'])],flights_bkg[4]['ABS_R'][~np.isnan(flights_bkg[4]['ABS_R'])],
              flights_bkg[5]['ABS_R'][~np.isnan(flights_bkg[5]['ABS_R'])],flights_bkg[6]['ABS_R'][~np.isnan(flights_bkg[6]['ABS_R'])],flights_bkg[7]['ABS_R'][~np.isnan(flights_bkg[7]['ABS_R'])],flights_bkg[8]['ABS_R'][~np.isnan(flights_bkg[8]['ABS_R'])]]

plume_MAC = [flights_plume[0]['MAC'],flights_plume[1]['MAC'],flights_plume[2]['MAC'],flights_plume[3]['MAC'],flights_plume[4]['MAC'],flights_plume[5]['MAC'][~np.isnan(flights_plume[5]['MAC'])],flights_plume[6]['MAC'][~np.isnan(flights_plume[6]['MAC'])],flights_plume[7]['MAC'][~np.isnan(flights_plume[7]['MAC'])],flights_plume[8]['MAC']]

bkg_MAC = [flights_bkg[0]['MAC'][~np.isnan(flights_bkg[0]['MAC'])],flights_bkg[1]['MAC'][~np.isnan(flights_bkg[1]['MAC'])],flights_bkg[2]['MAC'][~np.isnan(flights_bkg[2]['MAC'])],flights_bkg[3]['MAC'][~np.isnan(flights_bkg[3]['MAC'])],flights_bkg[4]['MAC'][~np.isnan(flights_bkg[4]['MAC'])],flights_bkg[5]['MAC'][~np.isnan(flights_bkg[5]['MAC'])],
           flights_bkg[6]['MAC'][~np.isnan(flights_bkg[6]['MAC'])],flights_bkg[7]['MAC'][~np.isnan(flights_bkg[7]['MAC'])],flights_bkg[8]['MAC'][~np.isnan(flights_bkg[8]['MAC'])]]

plume_SSA = [flights_plume[0]['SSA_R'][~np.isnan(flights_plume[0]['SSA_R'])],flights_plume[1]['SSA_R'][~np.isnan(flights_plume[1]['SSA_R'])],flights_plume[2]['SSA_R'][~np.isnan(flights_plume[2]['SSA_R'])],flights_plume[3]['SSA_R'][~np.isnan(flights_plume[3]['SSA_R'])],flights_plume[4]['SSA_R'][~np.isnan(flights_plume[4]['SSA_R'])],flights_plume[5]['SSA_R'][~np.isnan(flights_plume[5]['SSA_R'])],
             flights_plume[6]['SSA_R'][~np.isnan(flights_plume[6]['SSA_R'])],flights_plume[7]['SSA_R'][~np.isnan(flights_plume[7]['SSA_R'])],flights_plume[8]['SSA_R'][~np.isnan(flights_plume[8]['SSA_R'])]]

bkg_SSA = [flights_bkg[0]['SSA_R'][~np.isnan(flights_bkg[0]['SSA_R'])],flights_bkg[1]['SSA_R'][~np.isnan(flights_bkg[1]['SSA_R'])],flights_bkg[2]['SSA_R'][~np.isnan(flights_bkg[2]['SSA_R'])],flights_bkg[3]['SSA_R'][~np.isnan(flights_bkg[3]['SSA_R'])],flights_bkg[4]['SSA_R'][~np.isnan(flights_bkg[4]['SSA_R'])],flights_bkg[5]['SSA_R'][~np.isnan(flights_bkg[5]['SSA_R'])],
           flights_bkg[6]['SSA_R'][~np.isnan(flights_bkg[6]['SSA_R'])],flights_bkg[7]['SSA_R'][~np.isnan(flights_bkg[7]['SSA_R'])],flights_bkg[8]['SSA_R'][~np.isnan(flights_bkg[8]['SSA_R'])]]

test = flights_plume[6]['AAE'][flights_plume[6]['AAE']<5]##->7 points should remove

# plume_AAE = [flights_plume[0]['AAE'][~np.isnan(flights_plume[0]['AAE'])],flights_plume[2]['AAE'][~np.isnan(flights_plume[2]['AAE'])],flights_plume[3]['AAE'][~np.isnan(flights_plume[3]['AAE'])],flights_plume[4]['AAE'][~np.isnan(flights_plume[4]['AAE'])],
#              flights_plume[5]['AAE'][~np.isnan(flights_plume[5]['AAE'])],flights_plume[6]['AAE'][~np.isnan(flights_plume[6]['AAE'])],flights_plume[7]['AAE'][~np.isnan(flights_plume[7]['AAE'])],flights_plume[8]['AAE'][~np.isnan(flights_plume[8]['AAE'])]]

plume_AAE = [flights_plume[0]['AAE'][~np.isnan(flights_plume[0]['AAE'])],flights_plume[2]['AAE'][~np.isnan(flights_plume[2]['AAE'])],flights_plume[3]['AAE'][~np.isnan(flights_plume[3]['AAE'])],flights_plume[4]['AAE'][~np.isnan(flights_plume[4]['AAE'])],
             flights_plume[5]['AAE'][~np.isnan(flights_plume[5]['AAE'])],test[~np.isnan(test)],flights_plume[7]['AAE'][~np.isnan(flights_plume[7]['AAE'])],flights_plume[8]['AAE'][~np.isnan(flights_plume[8]['AAE'])]]

bkg_AAE = [flights_bkg[0]['AAE'][~np.isnan(flights_bkg[0]['AAE'])],flights_bkg[2]['AAE'][~np.isnan(flights_bkg[2]['AAE'])],flights_bkg[3]['AAE'][~np.isnan(flights_bkg[3]['AAE'])],flights_bkg[4]['AAE'][~np.isnan(flights_bkg[4]['AAE'])],flights_bkg[5]['AAE'][~np.isnan(flights_bkg[5]['AAE'])],
           flights_bkg[6]['AAE'][~np.isnan(flights_bkg[6]['AAE'])],flights_bkg[7]['AAE'][~np.isnan(flights_bkg[7]['AAE'])],flights_bkg[8]['AAE'][~np.isnan(flights_bkg[8]['AAE'])]]

intervalos= ['F26','F28','F29','F30','F32','F33','F34','F35','F36']
x = np.arange(len(intervalos))


fig, axs = plt.subplots(1, 3, figsize=(8,5))  # x filas, x columnas
plt.subplots_adjust(left=0.09, bottom=0.25, right=0.90, top=0.95, wspace=0.45, hspace=0.53)

# Subplot 1: Boxplot con eje y a la izquierda
boxes = axs[0].boxplot(plume_SSA, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3], labels=vuelos ,showfliers=False, patch_artist=True, medianprops=dict(color='white'))
#axs[0].axhline(y = plume['SSA_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'purple', linestyle ='--', label = 'Median')
#axs[0, 0].set_title('In plume')
axs[0].set_ylabel('SSA$_{aer}$ $_{630nm}$', color='purple',size =14)
axs[0].tick_params(axis='y', labelcolor='purple',labelsize= 13)
#axs[0].set_xticks([])
axs[0].set_ylim(0.65,1.13)
axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.2f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "purple")
axs[0].set_xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical',size =14)

# Subplot 2: Boxplot con eje y a la derecha
boxes = axs[1].boxplot(plume_AAE, positions=[1,3,4,5,6,7,8,9], showfliers=False, patch_artist=True, medianprops=dict(color='white'))
#axs[1].axhline(y = plume['AAE'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'navy', linestyle ='--', label = 'Median')
axs[1].axhline(y = 1, xmin=x[0], xmax=x[-1], color = 'navy', linestyle ='--', label = 'BC$_{pure}$')
#axs[0, 1].set_title('In plume')
axs[1].set_ylabel('AAE$_{aer}$ $_{450 - 630 nm}$', color='darkblue',size =14)
axs[1].tick_params(axis='y', labelcolor='darkblue',labelsize= 13)
#axs[1].set_xticks([])
axs[1].set_ylim(0,5.2)
axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "darkblue")
axs[1].set_xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical',size =14)
#axs[1].legend()

boxes = axs[2].boxplot(plume_MAC, labels=vuelos, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
#axs[2].axhline(y = plume['MAC'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[2].axhline(y = 6.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Bond and Bergstrom (2008)')
axs[2].set_ylabel('MAC$_{BC}$ $_{630nm}$ [$m^{2}$ $g^{-1}$]', color='black',size =14)
axs[2].set_ylim(-4,40)
axs[2].tick_params(axis='y', labelcolor='black',labelsize= 13)
for box in boxes["boxes"]:
    box.set(facecolor = "black")
#axs[2].legend()
# ax_tiwn = axs[2].twinx()
# ax_tiwn.axhline(y = 6.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Bond and Bergstrom (2008)')
# ax_tiwn.axhline(y = 7.7, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Schwarz et al. (2008)')
# ax_tiwn.axhline(y = 10.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Subramanian et al. (2010)')
# ax_tiwn.axhline(y = 13.4, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'McMeeking et al. (2011)')
# ax_tiwn.axhline(y = 12.1, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Laborde et al. (2013)')
# ax_tiwn.set_ylabel('', color='black',size =14)
# ax_tiwn.tick_params(axis='y', labelsize=14)
# ax_tiwn.set_yticks([])
# ax_tiwn.set_ylim(0,32)
axs[2].set_xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical',size =14)

stop


fig, axs = plt.subplots(1, 3, figsize=(8,5))  # x filas, x columnas
plt.subplots_adjust(left=0.09, bottom=0.25, right=0.90, top=0.95, wspace=0.45, hspace=0.53)

# Subplot 1: Boxplot con eje y a la izquierda
boxes = axs[0].boxplot(bkg_SSA, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3], labels=vuelos ,showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[0].axhline(y = bkg['SSA_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'purple', linestyle ='--', label = 'Median')
#axs[0, 0].set_title('In plume')
axs[0].set_ylabel('SSA$_{630nm}$', color='purple',size =14)
axs[0].tick_params(axis='y', labelcolor='purple',labelsize= 13)
#axs[0].set_xticks([])
axs[0].set_ylim(0.75,1.02)
axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.2f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "purple")
axs[0].set_xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical',size =14)

# Subplot 2: Boxplot con eje y a la derecha
boxes = axs[1].boxplot(bkg_AAE, positions=[1,3,4,5,6,7,8,9], showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[1].axhline(y = bkg['AAE'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'navy', linestyle ='--', label = 'Median')
#axs[0, 1].set_title('In plume')
axs[1].set_ylabel('AAE$_{630-450 nm}$', color='darkblue',size =14)
axs[1].tick_params(axis='y', labelcolor='darkblue',labelsize= 13)
#axs[1].set_xticks([])
axs[1].set_ylim(0,12)
axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "darkblue")
axs[1].set_xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical',size =14)

boxes = axs[2].boxplot(bkg_MAC, labels=vuelos, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[2].axhline(y = bkg['MAC'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[2].set_ylabel('MAC$_{630 nm}$ [$m^{2}$ $g^{-1}$]', color='black',size =14)
axs[2].set_ylim(0,50)
axs[2].tick_params(axis='y', labelcolor='black',labelsize= 13)
for box in boxes["boxes"]:
    box.set(facecolor = "black")

# ax_tiwn = axs[2].twinx()
# ax_tiwn.axhline(y = 6.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Bond and Bergstrom (2008)')
# ax_tiwn.axhline(y = 7.7, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Schwarz et al. (2008)')
# ax_tiwn.axhline(y = 10.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Subramanian et al. (2010)')
# ax_tiwn.axhline(y = 13.4, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'McMeeking et al. (2011)')
# ax_tiwn.axhline(y = 12.1, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Laborde et al. (2013)')
# ax_tiwn.set_ylabel('', color='black',size =14)
# ax_tiwn.tick_params(axis='y', labelsize=14)
# ax_tiwn.set_yticks([])
# ax_tiwn.set_ylim(0,32)
axs[2].set_xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical',size =14)

######################################################################################################################

fig, axs = plt.subplots(2, 2, figsize=(8,5))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.09, bottom=0.15, right=0.90, top=0.95, wspace=0.45, hspace=0.53)

# Subplot 1: Boxplot con eje y a la izquierda
boxes = axs[0, 0].boxplot(plume_BC, labels=vuelos, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[0, 0].axhline(y = plume['BC_STP'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[0, 0].set_title('In plume')
axs[0, 0].set_ylabel('BC [µg m$^{-3}$]', color='black')
axs[0, 0].tick_params(axis='y', labelcolor='black')
axs[0, 0].set_xticks([])
axs[0, 0].set_ylim(0,0.5)
axs[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "black")

ax2 = axs[0, 0].twinx()
boxes = ax2.boxplot(plume_abs630, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
ax2.axhline(y = plume['ABS_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'red', linestyle ='--', label = 'Median')
ax2.set_ylabel('$Absorption_{630 nm}$', color='red')
ax2.tick_params(axis='y', labelcolor='red')
ax2.set_ylim(0,6)
ax2.set_xticks([])
for box in boxes["boxes"]:
    box.set(facecolor = "red")
plt.xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical')

# Subplot 2: Boxplot con eje y a la derecha
boxes = axs[0, 1].boxplot(bkg_BC, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[0, 1].axhline(y = bkg['BC_STP'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[0, 1].set_title('Background')
axs[0, 1].set_ylabel('BC [µg m$^{-3}$]', color='black')
axs[0, 1].tick_params(axis='y', labelcolor='black')
axs[0, 1].set_xticks([])
axs[0, 1].set_ylim(0,0.5)
axs[0, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "black")

ax4 = axs[0, 1].twinx()
boxes = ax4.boxplot(bkg_abs630, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
ax4.axhline(y = bkg['ABS_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'red', linestyle ='--', label = 'Median')
ax4.set_ylabel('$Absorption_{630 nm}$', color='red')
ax4.tick_params(axis='y', labelcolor='red')
ax4.set_ylim(0,6)
ax4.set_xticks([])
for box in boxes["boxes"]:
    box.set(facecolor = "red")
plt.xticks([1,2,3,4,5,6,7,8,9], vols, rotation ='vertical')

# Subplot 3: Boxplot con eje y a la izquierda
boxes = axs[1, 0].boxplot(plume_MAC, labels=vuelos, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[1, 0].axhline(y = plume['MAC'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'orangered', linestyle ='--', label = 'Median')
axs[1, 0].set_ylabel('MAC$_{630 nm}$ [$m^{2}$ $g^{-1}$]', color='black')
axs[1, 0].set_ylim(0,53)
axs[1, 0].tick_params(axis='y', labelcolor='black')
for box in boxes["boxes"]:
    box.set(facecolor = "black")

ax_tiwn = axs[1, 0].twinx()
ax_tiwn.axhline(y = 6.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Bond and Bergstrom (2008)')
ax_tiwn.axhline(y = 7.7, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Schwarz et al. (2008)')
ax_tiwn.axhline(y = 10.5, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Subramanian et al. (2010)')
ax_tiwn.axhline(y = 13.4, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'McMeeking et al. (2011)')
ax_tiwn.axhline(y = 12.1, xmin=x[0], xmax=x[-1], color = 'black', linestyle ='dotted', label = 'Laborde et al. (2013)')
ax_tiwn.set_ylabel('', color='black',size =14)
ax_tiwn.tick_params(axis='y', labelsize=14)
ax_tiwn.set_yticks([])
ax_tiwn.set_ylim(0,53)


# Subplot 4: Boxplot con eje y a la derecha
boxes = axs[1, 1].boxplot(bkg_MAC,  labels=vuelos, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[1, 1].axhline(y = bkg['MAC'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[1, 1].set_ylabel('MAC$_{630 nm}$ [$m^{2}$ $g^{-1}$]', color='black')
axs[1, 1].set_ylim(0,53)
axs[1, 1].tick_params(axis='y', labelcolor='black')
for box in boxes["boxes"]:
    box.set(facecolor = "black")
    




fig, axs = plt.subplots(2, 2, figsize=(8,5))  # 2 filas, 2 columnas
plt.subplots_adjust(left=0.09, bottom=0.15, right=0.90, top=0.95, wspace=0.45, hspace=0.53)

# Subplot 1: Boxplot con eje y a la izquierda
boxes = axs[0, 0].boxplot(plume_BC, labels=vuelos, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[0, 0].axhline(y = plume['BC_STP'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[0, 0].set_title('In plume')
axs[0, 0].set_ylabel('BC [µg m$^{-3}$]', color='black')
axs[0, 0].tick_params(axis='y', labelcolor='black')
axs[0, 0].set_xticks([])
axs[0, 0].set_ylim(0,0.5)
axs[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "black")

ax2 = axs[0, 0].twinx()
boxes = ax2.boxplot(plume_abs630, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
ax2.axhline(y = plume['ABS_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'red', linestyle ='--', label = 'Median')
ax2.set_ylabel('$Absorption_{630 nm}$', color='red')
ax2.tick_params(axis='y', labelcolor='red')
ax2.set_xticks([])
ax2.set_ylim(0,6)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "red")

# ax3 = axs[0, 0].twinx()
# boxes = ax3.boxplot(plume_MAC, labels=vuelos, positions=[1.8,2.8,3.8,4.8,5.8,6.8,7.8,8.8,9.8],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
# ax3.set_ylabel('$Mass Absoprtion Coeff_{630 nm}$ [$m^{2}$ $g^{-1}$]', color='pink')
# ax3.tick_params(axis='y', labelcolor='pink')
# ax3.set_xticks([])
# for box in boxes["boxes"]:
#     box.set(facecolor = "pink")

# Subplot 2: Boxplot con eje y a la derecha
boxes = axs[0, 1].boxplot(bkg_BC, positions=[1,2,3,4,5,6,7,8,9],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[0, 1].axhline(y = bkg['BC_STP'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'black', linestyle ='--', label = 'Median')
axs[0, 1].set_title('Background')
axs[0, 1].set_ylabel('BC [µg m$^{-3}$]', color='black')
axs[0, 1].tick_params(axis='y', labelcolor='black')
axs[0, 1].set_xticks([])
axs[0, 1].set_ylim(0,0.5)
axs[0, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "black")

ax4 = axs[0, 1].twinx()
boxes = ax4.boxplot(bkg_abs630, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
ax4.axhline(y = bkg['ABS_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'red', linestyle ='--', label = 'Median')
ax4.set_ylabel('$Absorption_{630 nm}$', color='red')
ax4.tick_params(axis='y', labelcolor='red')
ax4.set_xticks([])
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
ax4.set_ylim(0,6)
for box in boxes["boxes"]:
    box.set(facecolor = "red")

# ax5 = axs[0, 1].twinx()
# boxes = ax5.boxplot(bkg_MAC,  labels=vuelos, positions=[1.8,2.8,3.8,4.8,5.8,6.8,7.8,8.8,9.8],showfliers=False, patch_artist=True, medianprops=dict(color='white'))
# ax5.set_ylabel('$Mass Absoprtion Coeff_{630 nm}$ [$m^{2}$ $g^{-1}$]', color='pink')
# ax5.tick_params(axis='y', labelcolor='pink')
# ax5.set_xticks([])
# for box in boxes["boxes"]:
#     box.set(facecolor = "pink")
    

# Subplot 3: Boxplot con eje y a la izquierda
boxes = axs[1, 0].boxplot(plume_AAE, positions=[1,3,4,5,6,7,8,9], showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[1, 0].axhline(y = plume['AAE'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'navy', linestyle ='--', label = 'Median')
axs[1, 0].set_ylabel('AAE$_{630-450 nm}$', color='darkblue')
axs[1, 0].tick_params(axis='y', labelcolor='darkblue')
axs[1, 0].set_xticks([])
axs[1, 0].set_ylim(0,8.2)
axs[1, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "darkblue")

ax6 = axs[1, 0].twinx()
boxes = ax6.boxplot(plume_SSA, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3], labels=vuelos ,showfliers=False, patch_artist=True, medianprops=dict(color='white'))
ax6.axhline(y = plume['SSA_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'purple', linestyle ='--', label = 'Median')
ax6.set_ylabel('SSA$_{630nm}$', color='purple')
ax6.tick_params(axis='y', labelcolor='purple')
ax6.set_ylim(0.75,1.02)
ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.2f}'))
plt.xticks([1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3], vols, rotation ='vertical')
for box in boxes["boxes"]:
    box.set(facecolor = "purple")

# Subplot 4: Boxplot con eje y a la derecha
boxes = axs[1, 1].boxplot(bkg_AAE, positions=[1,3,4,5,6,7,8,9], showfliers=False, patch_artist=True, medianprops=dict(color='white'))
axs[1, 1].axhline(y = bkg['AAE'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'navy', linestyle ='--', label = 'Median')
axs[1, 1].set_ylabel('AAE$_{630-450 nm}$', color='darkblue')
axs[1, 1].tick_params(axis='y', labelcolor='darkblue')
axs[1, 1].set_xticks([])
axs[1, 1].set_ylim(0,8.2)
axs[1, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}'))
for box in boxes["boxes"]:
    box.set(facecolor = "darkblue")
    

ax7 = axs[1, 1].twinx()
boxes = ax7.boxplot(bkg_SSA, positions=[1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3], labels=vuelos, showfliers=False, patch_artist=True, medianprops=dict(color='white'))
ax7.axhline(y = bkg['SSA_R'].dropna().quantile(0.50), xmin=x[0], xmax=x[-1], color = 'purple', linestyle ='--', label = 'Median')
ax7.set_ylabel('SSA$_{630nm}$', color='purple')
ax7.tick_params(axis='y', labelcolor='purple')
ax7.set_ylim(0.75,1.02)
ax7.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.2f}'))
plt.xticks([1.3,2.3,3.3,4.3,5.3,6.3,7.3,8.3,9.3], vols, rotation ='vertical')
for box in boxes["boxes"]:
    box.set(facecolor = "purple")


stop
###---------------------------------- * End *------------------------------------####

# unique_categories = np.unique(Var_plume)  # Encuentra categorías únicas
# category_to_num = {category: num for num, category in enumerate(unique_categories)}  # Asignar número a cada categoría

# # Convertir las categorías a números
# colors = np.array([category_to_num[cat] for cat in Var_plume])

# # Crear un colormap (puedes ajustar los colores según tus preferencias)
# cmap = plt.get_cmap('jet', len(unique_categories))

# # Graficar
# fig, ax1 = plt.subplots()
# sc = ax1.scatter(x_plume, y_plume, s=50, c=colors, cmap=cmap)


# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.25, bottom=0.25, right=0.85, top=0.95, wspace=0, hspace=0)
# ax1.plot(plume['SSA_R'],plume['MAC'],'or',label='in plume')
# #ax1.plot(plume['SSA_R'], y_pred_plume, color='red', label=f'Línea de Regresión (m={m_plume:.2f})')
# ax1.plot(bkg['SSA_R'],bkg['MAC'],'.b',label='background')
# #ax1.plot(bkg['ABS_R'], y_pred_bkg, color='blue', label=f'Línea de Regresión (m={m_bkg:.2f})')
# plt.legend()
# ax1.set_ylabel('MAC (µg m-3)',size=12)
# ax1.set_xlabel('SSA 630nm',size=12)
# ax1.set_ylim(0,38)
# ax1.set_xlim(0.75,1)

# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.25, bottom=0.25, right=0.85, top=0.95, wspace=0, hspace=0)
# ax1.plot(plume['NRPM_BC'],plume['MAC'],'or',label='in plume')
# #ax1.plot(plume['SSA_R'], y_pred_plume, color='red', label=f'Línea de Regresión (m={m_plume:.2f})')
# ax1.plot(bkg['NRPM_BC'],bkg['MAC'],'.b',label='background')
# #ax1.plot(bkg['ABS_R'], y_pred_bkg, color='blue', label=f'Línea de Regresión (m={m_bkg:.2f})')
# plt.legend()
# ax1.set_ylabel('MAC (µg m-3)',size=12)
# ax1.set_xlabel('NR-PM1/ BC',size=12)


# m_plume = np.sum(plume['ABS_R'] * plume['BC_STP']) / np.sum(plume['ABS_R'] ** 2)
# y_pred_plume = m_plume * plume['ABS_R']

# m_bkg = np.sum(bkg['ABS_R'] * bkg['BC_STP']) / np.sum(bkg['ABS_R'] ** 2)
# y_pred_bkg = m_bkg * bkg['ABS_R']

# # plume.dropna(inplace=True)
# # bkg.dropna(inplace=True)

# # slope, intercept, r_value, p_value, std_err = linregress(plume['ABS_R'], plume['BC_STP'])
# # y_pred_plume2 = slope * plume['ABS_R'] + intercept
# # slope2, intercept2, r_value, p_value, std_err = linregress(bkg['ABS_R'], bkg['BC_STP'])
# # y_pred_bkg2 = slope2 * bkg['ABS_R'] + intercept2

# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.25, bottom=0.25, right=0.85, top=0.95, wspace=0, hspace=0)
# ax1.plot(plume['ABS_R'],plume['BC_STP'],'or',label='in plume')
# ax1.plot(plume['ABS_R'], y_pred_plume, color='red', label=f'Línea de Regresión (m={m_plume:.2f})')
# #ax1.plot(plume['ABS_R'], y_pred_plume2, color='red', label=f'Línea de Regresión (y={slope:.2f}x + {intercept:.2f})')
# ax1.plot(bkg['ABS_R'],bkg['BC_STP'],'.b',label='background')
# ax1.plot(bkg['ABS_R'], y_pred_bkg, color='blue', label=f'Línea de Regresión (m={m_bkg:.2f})')
# #ax1.plot(bkg['ABS_R'], y_pred_bkg2, color='blue', label=f'Línea de Regresión (y={slope2:.2f}x + {intercept2:.2f})')
# plt.legend()
# ax1.set_ylabel('BC (µg m-3)',size=12)
# ax1.set_xlabel('Coeff absoprtion 630nm (Mm-1)',size=12)
# ax1.set_ylim(0,0.5)
# ax1.set_xlim(0,5)

# x=F25_plume['CO']
# y=F25_plume['BC_STP']* 1000

# mask = ~np.isnan(x) & ~np.isnan(y)
# x_clean = x[mask]
# y_clean = y[mask]

# popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
# print(*popt_a)
# exc_co=-popt_a[1]/popt_a[0]#a et b (first order coefficients) 
# list_exc_co.append(exc_co)
# rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

# BC_COexc_co = (y_clean* 1000)/(x_clean-exc_co)
# Ratio_BC_CO_exc.append(BC_COexc_co.mean())


# # x=x_clean-exc_co
# # #y=intervalos[j]['BC_STP']* 1000

# # mask = ~np.isnan(x) & ~np.isnan(y)
# # x_clean = x[mask]
# # y_clean = y[mask]

# fig, ax1 = plt.subplots(figsize=(6,4))
# popt_a, pcov_a = curve_fit(affine, x_clean, y_clean)
# ax1.plot(x_clean, y_clean, '.')
# ax1.plot(xx, popt_a[0]*xx, '-', color= 'red', label='y=' + str(round(popt_a[0],2)))

fig, ax1 = plt.subplots(figsize=(6,4))
ax1.plot(F25_plume['CO'],F25_plume['BC_STP']*1000,'.',color=colors[0],label='F25')
ax1.plot(F26_plume['CO'],F26_plume['BC_STP']*1000,'.',color=colors[1],label='F26')
ax1.plot(F28_plume['CO'],F28_plume['BC_STP']*1000,'.',color=colors[2],label='F28')
ax1.plot(F29_plume['CO'],F29_plume['BC_STP']*1000,'.',color=colors[3],label='F29')
ax1.plot(F30_plume['CO'],F30_plume['BC_STP']*1000,'.',color=colors[4],label='F30')
plt.legend()

plume_BC = [F26_plume['BC_STP'],F28_plume['BC_STP'],F29_plume['BC_STP'],F30_plume['BC_STP'],F32_plume['BC_STP'],F33_plume['BC_STP'],F34_plume['BC_STP'],F35_plume['BC_STP'],F36_plume['BC_STP']]
bkg_BC = [F26_bkg['BC_STP'],F28_bkg['BC_STP'],F29_bkg['BC_STP'],F30_bkg['BC_STP'],F32_bkg['BC_STP'],F33_bkg['BC_STP'],F34_bkg['BC_STP'],F35_bkg['BC_STP'],F36_bkg['BC_STP']]

plume_abs630 = [F26_plume['ABS_R'],F28_plume['ABS_R'],F29_plume['ABS_R'],F30_plume['ABS_R'],F32_plume['ABS_R'],F33_plume['ABS_R'],F34_plume['ABS_R'],F35_plume['ABS_R'],F36_plume['ABS_R']]
bkg_abs630 = [F26_bkg['ABS_R'],F28_bkg['ABS_R'],F29_bkg['ABS_R'],F30_bkg['ABS_R'],F32_bkg['ABS_R'],F33_bkg['ABS_R'],F34_bkg['ABS_R'],F35_bkg['ABS_R'],F36_bkg['ABS_R']]

plume_MAC = [F26_plume['MAC'],F28_plume['MAC'],F29_plume['MAC'],F30_plume['MAC'],F32_plume['MAC'],F33_plume['MAC'],F34_plume['MAC'],F35_plume['MAC'],F36_plume['MAC']]
bkg_MAC = [F26_bkg['MAC'],F28_bkg['MAC'],F29_bkg['MAC'],F30_bkg['MAC'],F32_bkg['MAC'],F33_bkg['MAC'],F34_bkg['MAC'],F35_bkg['MAC'],F36_bkg['MAC']]

plume_SSA = [F26_plume['SSA_R'],F28_plume['SSA_R'],F29_plume['SSA_R'],F30_plume['SSA_R'],F32_plume['SSA_R'],F33_plume['SSA_R'],F34_plume['SSA_R'],F35_plume['SSA_R'],F36_plume['SSA_R']]
bkg_SSA = [F26_bkg['SSA_R'],F28_bkg['SSA_R'],F29_bkg['SSA_R'],F30_bkg['SSA_R'],F32_bkg['SSA_R'],F33_bkg['SSA_R'],F34_bkg['SSA_R'],F35_bkg['SSA_R'],F36_bkg['SSA_R']]

plume_AAE = [F26_plume['AAE'],F29_plume['AAE'],F30_plume['AAE'],F32_plume['AAE'],F33_plume['AAE'],F34_plume['AAE'],F35_plume['AAE'],F36_plume['AAE']]
bkg_AAE = [F26_bkg['AAE'],F29_bkg['AAE'],F30_bkg['AAE'],F32_bkg['AAE'],F33_bkg['AAE'],F34_bkg['AAE'],F35_bkg['AAE'],F36_bkg['AAE']]



fig = plt.figure(figsize=(10,5))

#plt.title(f"ACROSS: {title}",fontsize=20,pad=10)
plt.axis('off')

ax2 = fig.add_subplot(1,1,1)
ax2.set_axis_off()

#extent = (x.min(),x.max(),y.min(),y.max())

# if i == 0:#25
#     extend = (1.8,4.1,48.7,50.1)
# if i == 1:#26
#     extend = (-0.25,2.6,47.7,49.18)
# if i == 2:#28
#     extend = (1.9,4.1,48.7,50.4)
# if i == 3:#29
#     extend = (1.9,3.57,48.7,49.75)
# if i == 4 or i== 5:#30 & 31
#     extend = (0.23,2.5,48.7,50.2)        
# if i == 6:#32
#     extend = (1.98,4.05,48.7,50.2)        
# if i == 7:#33
#     extend = (1.98,4.68,48.32,49.51)
# if i == 8:#34
extent = (1.98,4.06,48.7,50.36)
# if i == 9:#35
#     extend = (1.6,3.95,47.5,49.07)
# if i == 10:#36
#     extend = (1.6,3.55,47.5,49.1)        

# extent = (-0.51,4.67,47.39,50.35) #extent = (-1,5,47,50.5)    #extent = (data2['LON'].min(),data2['LON'].max(),data2['LAT'].min(),data2['LAT'].max()) #extent = (x.min()+0.05,x.max()+0.05,y.min()+0.05,y.max()+0.05)     

z=flights_plume[6]['AAE']
x=flights_plume[6]['LON']
y=flights_plume[6]['LAT']


lat_Pontoise, lon_Pontoise=49.0548,2.0227
lat_Rambouillet, lon_Rambouillet=48.686669, 1.704354
# image satellite de fond
imagery = cimgt.QuadtreeTiles()  
ax1 = plt.axes(projection=imagery.crs) # project using coordinate reference system (CRS) of street map
ax1.set_extent(extent)
ax1.set_axis_off()
ax1.add_image(imagery,10) # plus c'est grand, plus c'est précis, plus ça prend du temps
ax1.set_ylabel('Latitute', fontsize=16, color='k')
ax1.set_xlabel('Longitude', fontsize=16, color='k')
# tracé
plt.scatter(x,y,s=50,c=z,cmap='jet',transform=ccrs.PlateCarree())
#plt.clim(0,50) 
plt.clim(z.quantile(0.05),z.quantile(0.95))

# add circles and text
lat,lon = 48.856614, 2.3522219
ccol,lw = 'gainsboro',1.6

# add PONTOISE and a point
ax1.scatter(lon_Pontoise,lat_Pontoise, edgecolor='k', marker='s', facecolor='white',s=50, linewidth=2,transform=ccrs.PlateCarree())
ax1.scatter(lon_Rambouillet,lat_Rambouillet, edgecolor='k', marker='s', facecolor='white',s=50, linewidth=2,transform=ccrs.PlateCarree())

ax1.text(lon_Pontoise+0.2,lat_Pontoise-0.05,'Pontoise',color='white',fontsize=10, ha='right',va='top',transform=ccrs.PlateCarree())
ax1.text(lon-0.23,lat-0.05,'Paris',color='white',fontsize=10, transform=ccrs.PlateCarree())
ax1.text(lon_Rambouillet+0.1,lat_Rambouillet-0.1,'Rambouillet',color='white',fontsize=10, transform=ccrs.PlateCarree())

# colorbar 
cb=plt.colorbar(orientation="vertical",shrink=1,pad=0.2)## <= bbox
cb.ax.tick_params(labelsize=10)
cb.set_label('CO',fontsize=10)

# add different circles
list_r = [5000,18000,50000,100000,150000,200000]
for radius in list_r : 
    circle_points = cgeo.Geodesic().circle(lon=lon, lat=lat, radius=radius)
    geom = shapely.geometry.Polygon(circle_points)
    ax1.add_geometries((geom,), crs=ccrs.PlateCarree(),edgecolor=ccol, facecolor='none', linestyle = '-.',linewidth=lw)
    stroke = [pe.Stroke(linewidth=5, foreground='black'), pe.Normal()]

# affichage des bords et de la grille:
gl = ax1.gridlines(draw_labels=True, crs=ccrs.PlateCarree(),color='k',lw=0.4)
gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
gl.xlabels_top = False
gl.ylabels_left = False

