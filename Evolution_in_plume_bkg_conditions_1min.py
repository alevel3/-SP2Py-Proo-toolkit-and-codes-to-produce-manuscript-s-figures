#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug  7 12:52:47 2024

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

import geopandas as gpd
from shapely.geometry import Point
from scipy.optimize import curve_fit

from scipy.stats import linregress

from matplotlib.dates import DateFormatter,DayLocator
from matplotlib import cm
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

def clasificar_puntos_dist(row):
    intervalos = [(0, 60), (60, 80), (80,100), (100,120), (120,140), (140,160), (160,250)]#intervalos = [(0, 0.6), (0.6, 0.8), (0.8, 1.0)]
    for i, (min_intervalo, max_intervalo) in enumerate(intervalos):
        # print(i)
        # print(min_intervalo,max_intervalo)
        # print(intervalos[i])
        if min_intervalo <= row['dist'] < max_intervalo:
            return f'Intervalo_{i}'
    return 'Otro'

def clasificar_puntos_PCA(row):
    intervalos = [(0, 0.95),(0.95, 1.12), (1.12, 1.30), (1.30, 1.50)]
    for i, (min_intervalo, max_intervalo) in enumerate(intervalos):
        # print(i)
        # print(min_intervalo,max_intervalo)
        # print(intervalos[i])
        if min_intervalo <= row['PCA'] < max_intervalo:
            return f'Intervalo_{i}'
    return 'Otro'


def clasificar_puntos_tmp(row):
    intervalos = [(0, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]
    for i, (min_intervalo, max_intervalo) in enumerate(intervalos):
        # print(i)
        # print(min_intervalo,max_intervalo)
        # print(intervalos[i])
        if min_intervalo <= row['tmp_hrs'] < max_intervalo:
            return f'Intervalo_{i}'
    return 'Otro'

def clasificar_puntos_NR_PM1(row):
    intervalos = [(0, 15), (15, 25), (25, 35), (35, 45)]
    for i, (min_intervalo, max_intervalo) in enumerate(intervalos):
        # print(i)
        # print(min_intervalo,max_intervalo)
        # print(intervalos[i])
        if min_intervalo <= row['NRPM_BC'] < max_intervalo:
            return f'Intervalo_{i}'
    return 'Otro'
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

stop

##### ----------------------**-*-*-*-* Classificacion by time *-*-*-*-*-*-------------------------#####

plume['intervalo_tiempo'] = plume.apply(clasificar_puntos_tmp, axis=1)
bkg['intervalo_tiempo'] = bkg.apply(clasificar_puntos_tmp, axis=1)


# Crear un diccionario para almacenar los grupos
grupos_plume = {}
grupos_bkg = {}

# Usar groupby para agrupar los datos según la columna 'intervalo_distancia'
for nombre_grupo, grupo in plume.groupby('intervalo_tiempo'):
    grupos_plume[nombre_grupo] = grupo
    

for nombre_grupo, grupo in bkg.groupby('intervalo_tiempo'):
    grupos_bkg[nombre_grupo] = grupo
    

plume_int0 = grupos_plume['Intervalo_0']
plume_int1 = grupos_plume['Intervalo_1']
plume_int2 = grupos_plume['Intervalo_2']
plume_int3 = grupos_plume['Intervalo_3']
plume_int4 = grupos_plume['Intervalo_4']
plume_int5 = grupos_plume['Intervalo_5']
plume_int6 = grupos_plume['Intervalo_6']
plume_int7 = grupos_plume['Otro'] 

plume_int0.set_index('TIME', inplace=True)
plume_int1.set_index('TIME', inplace=True)
plume_int2.set_index('TIME', inplace=True)
plume_int3.set_index('TIME', inplace=True)
plume_int4.set_index('TIME', inplace=True)
plume_int5.set_index('TIME', inplace=True)
plume_int6.set_index('TIME', inplace=True)
plume_int7.set_index('TIME', inplace=True)

bkg_int0 = grupos_bkg['Intervalo_0']
bkg_int1 = grupos_bkg['Intervalo_1']
bkg_int2 = grupos_bkg['Intervalo_2']
bkg_int3 = grupos_bkg['Intervalo_3']
bkg_int4 = grupos_bkg['Intervalo_4']
bkg_int5 = grupos_bkg['Intervalo_5']
bkg_int6 = grupos_bkg['Intervalo_6']
bkg_int7 = grupos_bkg['Otro'] 

bkg_int0.set_index('TIME', inplace=True)
bkg_int1.set_index('TIME', inplace=True)
bkg_int2.set_index('TIME', inplace=True)
bkg_int3.set_index('TIME', inplace=True)
bkg_int4.set_index('TIME', inplace=True)
bkg_int5.set_index('TIME', inplace=True)
bkg_int6.set_index('TIME', inplace=True)
bkg_int7.set_index('TIME', inplace=True)


intervalos_plume = [plume_int0, plume_int1, plume_int2, plume_int3, plume_int4, plume_int5, plume_int6, plume_int7 ]
intervalos_bkg = [bkg_int0, bkg_int1, bkg_int2, bkg_int3, bkg_int4, bkg_int5, bkg_int6, bkg_int7 ]

x = [1, 2, 3, 4, 5, 6, 7, 8]

colors = ['forestgreen','magenta','red','blue','slategray','saddlebrown','darkorange','dodgerblue']
intervalos = ['<=3','4','5','6','7','8','9','>=10']

# Variables = [BC_stats,ABSR_stats,MAC_stats, PCA_stats, SSA_R_stats, SSA_B_stats, AAE_stats,Isoprene_stats,Toluene_stats,ON_stats,CO_stats,
#              PM1_stats, BC_fraction_stats, OA_fraction_stats, SIA_stats]
# number_points_variables = [count_BC,count_ABSR,count_MAC, count_PCA, count_SSA_R, count_SSA_B, count_AAE, count_Isoprene, count_Toluene, count_ON,count_CO,
#                            count_PM1, count_BC_fraction, count_OA_fraction, count_SIA]
color_var = ['black','red','black','orange','purple','blue','navy','lime']#,'grey','green','pink','darkcyan','black','lawngreen','navy']
name_var = ['BC','ABS$_{630 nm}$','MAC$_{630 nm}$','Log$_{10}$(O$_{3}$/NO$_{x}$','SSA$_{630 nm}$','SSA$_{450 nm}$','AAE$_{450-630 nm}$','[NRPM$_1$]/BC']#,'Isoprene','Toluene','Organo nitrates','CO','PM1(AMS+sp2)','BC_PM1','OA_PM1', 'SIA_PM1']

variables = ['BC_STP','ABS_R','MAC','PCA','SSA_R','SSA_B','AAE','NRPM_BC']

counter_plume = []
Parameters_plume = []
Transect_plume = []

counter_bkg = []
Parameters_bkg = []
Transect_bkg = []

# Diccionario para almacenar los resultados
results = {}
results_bkg = {}

for j in range(len(intervalos)):
    print('Starting: ', intervalos[j])
    
    results[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    results_bkg[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    
    for var in variables:
        print(var)
        
        Transect_plume = intervalos_plume[j][var]
        Transect_plume.dropna(inplace=True)
        
        percentiles = np.percentile(Transect_plume, [25, 50, 75])
        count = Transect_plume.count()
        
        results[intervalos[j]][var] = {
            '25th_percentile': percentiles[0],
            '50th_percentile': percentiles[1],
            '75th_percentile': percentiles[2],
            'count': count
        }
        
        # print(f"{var}: 25th percentile = {percentiles[0]}, 50th percentile = {percentiles[1]}, 75th percentile = {percentiles[2]}")
        # print(f"Size of {var} is: {count}")
        
        
        Transect_bkg = intervalos_bkg[j][var]
        Transect_bkg.dropna(inplace=True)
        
        percentiles_bkg = np.percentile(Transect_bkg, [25, 50, 75])
        count_bkg = Transect_bkg.count()
        
        print(percentiles_bkg)
        print(percentiles)
        
        results_bkg[intervalos[j]][var] = {
            '25th_percentile': percentiles_bkg[0],
            '50th_percentile': percentiles_bkg[1],
            '75th_percentile': percentiles_bkg[2],
            'count': count_bkg
        }
        
        
        print(f"{var} has finished... ")
        
        
    
    print('-------------------------------------')


fig, axs = plt.subplots(4, 2, figsize=(4,8))  # 4 filas, 2 columnas
plt.subplots_adjust(left=0.1, bottom=0.1, right=0.95, top=0.95, wspace=0.35, hspace=0.15)

for j in range(len(variables)):
    #print(j)
    
    # Extraer los datos para la gráfica
    intervals = list(results.keys())
    x = np.arange(len(intervals))  # Eje X
    
    y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
    y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
    y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]
    
    # Calcular barras de error (usando distancia intercuartílica como ejemplo)
    error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
    error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]
    
    
    
    
    intervals_bkg = list(results_bkg.keys())
    x_bkg = np.arange(len(intervals_bkg))  # Eje X
    
    y_25th_bkg = [results_bkg[interval_bkg][variables[j]]['25th_percentile'] for interval_bkg in intervals_bkg]
    y_50th_bkg = [results_bkg[interval_bkg][variables[j]]['50th_percentile'] for interval_bkg in intervals_bkg]
    y_75th_bkg = [results_bkg[interval_bkg][variables[j]]['75th_percentile'] for interval_bkg in intervals_bkg]
    
    # Calcular barras de error (usando distancia intercuartílica como ejemplo)
    error_bars_25th_bkg = [y_50_bkg - y_25_bkg for y_50_bkg, y_25_bkg in zip(y_50th_bkg, y_25th_bkg)]
    error_bars_75th_bkg = [y_75_bkg - y_50_bkg for y_75_bkg, y_50_bkg in zip(y_75th_bkg, y_50th_bkg)]
    
    
    
    # Crear figura de error bars
    # fig, ax = plt.subplots(figsize=(8,4))
    # plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)
    
    # # Graficar percentiles con barras de error
    # # ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5)
    
    # ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = 'red', fmt='-o', capsize=5, label='in plume')
    # ax.errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
    
    # # Configurar etiquetas y título
    # ax.set_xlabel('Distance to Paris center (km)')
    # ax.set_ylabel(name_var[j])
    # #ax.set_title('Percentiles con Barras de Error')
    # ax.set_xticks(x)
    # ax.set_xticklabels(intervals)
    # ax.legend()
    
    if j==0:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 1
        axs[0, 0].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[0, 0].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--')
        #axs[0, 0].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linewidth=0.5)
        #axs[0, 0].fill_between(x, y1 = y1, y2 = y2, alpha = 0.25, color = color_var[j])
        #axs[0, 0].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        #axs[0, 0].fill_between(x_bkg, y1 = y_25th_bkg[-1], y2 = y_75th_bkg[-1], alpha = 0.25, color = color_var[j])
        axs[0, 0].set_ylabel(name_var[j])
        axs[0, 0].set_xlabel('')#'Distance to Paris center (km)')
        axs[0, 0].set_xticks(x)
        axs[0, 0].set_xticklabels([])
        #axs[0, 0].set_xlim(1,10)
        
    
    elif j==1:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 2
        axs[0, 1].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[0, 1].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--', label = 'General bakground')
        #axs[0, 1].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j],label = 'Farthest point bakground')
        #axs[0, 1].fill_between(x, y1 = y1, y2 = y2, alpha = 0.25, color = color_var[j])
        #axs[0, 1].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        #axs[0, 1].fill_between(x_bkg, y1 = y_25th_bkg[-1], y2 = y_75th_bkg[-1], alpha = 0.25, color = color_var[j])
        axs[0, 1].set_ylabel(name_var[j])
        axs[0, 1].set_xlabel('')
        axs[0, 1].set_xticks(x)
        axs[0, 1].set_xticklabels([])
        #axs[0, 1].legend()
    
    elif j==2:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 3:
        axs[1, 0].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[1, 0].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--')
        #axs[1, 0].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j])
        #axs[1, 0].fill_between(x, y1 = y1, y2 = y2, alpha = 0.25, color = color_var[j])
        #axs[1, 0].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        #axs[1, 0].fill_between(x_bkg, y1 = y_25th_bkg[-1], y2 = y_75th_bkg[-1], alpha = 0.25, color = color_var[j])
        axs[1, 0].set_ylabel(name_var[j])
        axs[1, 0].set_xlabel('')
        #axs[1, 0].set_xlim(0.2,0.8)
        axs[1, 0].set_xticks(x)
        axs[1, 0].set_xticklabels([])
    
    elif j==3:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 4: 
        axs[1, 1].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[1, 1].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--')
        #axs[1, 1].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j])
        #axs[1, 1].fill_between(x, y1 = y1, y2 = y2, alpha = 0.25, color = color_var[j])
        #axs[1, 1].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        #axs[1, 1].fill_between(x_bkg, y1 = y_25th_bkg[-1], y2 = y_75th_bkg[-1], alpha = 0.25, color = color_var[j])
        axs[1, 1].set_ylabel(name_var[j])
        axs[1, 1].set_xlabel('')
        #axs[1, 1].set_xlim(0,210)
        axs[1, 1].set_xticks(x)
        axs[1, 1].set_xticklabels([])
        
        
    elif j==4:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 5:
        axs[2, 0].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[2, 0].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--')
        #axs[2, 0].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j])
        #axs[2, 0].fill_between(x, y1 = y1, y2 = y2, alpha = 0.25, color = color_var[j])
        #axs[2, 0].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        #axs[2, 0].fill_between(x_bkg, y1 = y_25th_bkg[-1], y2 = y_75th_bkg[-1], alpha = 0.25, color = color_var[j])
        axs[2, 0].set_ylabel(name_var[j])
        axs[2, 0].set_xlabel('')
        axs[2, 0]#.set_xlim(0,210)
        axs[2, 0].set_xticks(x)
        axs[2, 0].set_xticklabels([])
        
    elif j==5:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 6: 
        axs[2, 1].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[2, 1].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--')
        #axs[2, 1].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j])
        #axs[2, 1].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        axs[2, 1].set_ylabel(name_var[j])
        axs[2, 1].set_xlabel('')
        axs[2, 1].set_xticks(x)
        axs[2, 1].set_xticklabels([])
        
    elif j==6:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 7: 
        axs[3, 0].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[3, 0].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--')
        #axs[3, 0].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j])
        #axs[3, 0].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        axs[3, 0].set_ylabel(name_var[j])
        axs[3, 0].set_xlabel('Processing time (Hrs)')
        axs[3, 0].set_xticks(x)
        axs[3, 0].set_xticklabels(intervals)
        
    elif j==7:
        
        Genearl_bkg = bkg[variables[j]]
        Genearl_bkg.dropna(inplace=True)
        
        backgound = np.percentile(Genearl_bkg, [25, 50, 75])
        y1 = backgound[0]
        bkg_50 = backgound[1]
        y2 = backgound[2]
        
        # y1 = bkg_50-bkg_25
        # y2 = bkg_75-bkg_50
        
        # Subplot 8: Another variable 4
        axs[3, 1].errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='in plume')
        axs[3, 1].axhline(y = bkg_50, xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j], linestyle ='--', label = 'General bakground')
        #axs[3, 1].axhline(y = y_50th_bkg[-1], xmin=x_bkg[0], xmax=x_bkg[-1], color = color_var[j],label = 'Farthest point bakground')
        #axs[3, 1].errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = 'blue', fmt='-*', capsize=10, label='background')
        axs[3, 1].set_ylabel(name_var[j])
        axs[3, 1].set_xlabel('Processing time (Hrs)')
        axs[3, 1].set_xticks(x)
        axs[3, 1].set_xticklabels(intervals)
        axs[3, 1].legend()
    # else:
    #     print('not enough subplots')
    
    # Save
    
    # Mostrar la gráfica
    #plt.close()

# j=2

# # Crear figura de error bars
# fig, ax = plt.subplots(figsize=(10, 6))

# # Extraer los datos para la gráfica
# intervals = list(results.keys())
# x = np.arange(len(intervals))  # Eje X
# y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
# y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
# y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]

# # Calcular barras de error (usando distancia intercuartílica como ejemplo)
# error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
# error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]

# # Graficar percentiles con barras de error
# ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='50th Percentile')

# # Configurar etiquetas y título
# ax.set_xlabel('Intervalos')
# ax.set_ylabel('Percentiles')
# ax.set_title('Percentiles con Barras de Error')
# ax.set_xticks(x)
# ax.set_xticklabels(intervals)
# ax.legend()




stop

for j in range(len(intervalos)):
    print('Starting: ', intervalos[j])
    
    results[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    results_bkg[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    
    for var in variables:
        print(var)
        
        Transect_plume = intervalos_plume[j][var]
        Transect_plume.dropna(inplace=True)
        
        percentiles = np.percentile(Transect_plume, [25, 50, 75])
        count = Transect_plume.count()
        
        results[intervalos[j]][var] = {
            '25th_percentile': percentiles[0],
            '50th_percentile': percentiles[1],
            '75th_percentile': percentiles[2],
            'count': count
        }
        
        # print(f"{var}: 25th percentile = {percentiles[0]}, 50th percentile = {percentiles[1]}, 75th percentile = {percentiles[2]}")
        # print(f"Size of {var} is: {count}")
        
        
        Transect_bkg = intervalos_bkg[j][var]
        Transect_bkg.dropna(inplace=True)
        
        percentiles_bkg = np.percentile(Transect_bkg, [25, 50, 75])
        count_bkg = Transect_bkg.count()
        
        print(percentiles_bkg)
        print(percentiles)
        
        results_bkg[intervalos[j]][var] = {
            '25th_percentile': percentiles_bkg[0],
            '50th_percentile': percentiles_bkg[1],
            '75th_percentile': percentiles_bkg[2],
            'count': count_bkg
        }
        
        
        print(f"{var} has finished... ")
        
        
    
    print('-------------------------------------')


# for j in range(len(variables)):
#     #print(j)
    
#     # Extraer los datos para la gráfica
#     intervals = list(results.keys())
#     x = np.arange(len(intervals))  # Eje X
    
#     y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
#     y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
#     y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]
    
#     # Calcular barras de error (usando distancia intercuartílica como ejemplo)
#     error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
#     error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]
    
    
    
    
#     # intervals_bkg = list(results_bkg.keys())
#     # x_bkg = np.arange(len(intervals_bkg))  # Eje X
    
#     # y_25th_bkg = [results_bkg[interval_bkg][variables[j]]['25th_percentile'] for interval_bkg in intervals_bkg]
#     # y_50th_bkg = [results_bkg[interval_bkg][variables[j]]['50th_percentile'] for interval_bkg in intervals_bkg]
#     # y_75th_bkg = [results_bkg[interval_bkg][variables[j]]['75th_percentile'] for interval_bkg in intervals_bkg]
    
#     # # Calcular barras de error (usando distancia intercuartílica como ejemplo)
#     # error_bars_25th_bkg = [y_50_bkg - y_25_bkg for y_50_bkg, y_25_bkg in zip(y_50th_bkg, y_25th_bkg)]
#     # error_bars_75th_bkg = [y_75_bkg - y_50_bkg for y_75_bkg, y_50_bkg in zip(y_75th_bkg, y_50th_bkg)]
    
    
    
#     # Crear figura de error bars
#     fig, ax = plt.subplots(figsize=(8,4))
#     plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)
    
#     # Graficar percentiles con barras de error
#     ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5)#, label='in plume')
#     #ax.errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = color_var[j], fmt='-*', capsize=5, label='background')
    
#     # Configurar etiquetas y título
#     ax.set_xlabel('Processing time (hrs)')
#     ax.set_ylabel(name_var[j])
#     #ax.set_title('Percentiles con Barras de Error')
#     ax.set_xticks(x)
#     ax.set_xticklabels(intervals)
#     ax.legend()
    
#     # Mostrar la gráfica
#     plt.show()
    

j=2

# Crear figura de error bars
fig, ax = plt.subplots(figsize=(10, 6))

# Extraer los datos para la gráfica
intervals = list(results.keys())
x = np.arange(len(intervals))  # Eje X
y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]

# Calcular barras de error (usando distancia intercuartílica como ejemplo)
error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]

# Graficar percentiles con barras de error
ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='50th Percentile')

# Configurar etiquetas y título
ax.set_xlabel('Intervalos')
ax.set_ylabel('Percentiles')
ax.set_title('Percentiles con Barras de Error')
ax.set_xticks(x)
ax.set_xticklabels(intervals)
ax.legend()

stop

###########----------------------------------****** Clasification by PCA **********-------------------------------------------------------------#########################################
plume['intervalo_PCA'] = plume.apply(clasificar_puntos_PCA, axis=1)
bkg['intervalo_PCA'] = bkg.apply(clasificar_puntos_PCA, axis=1)


# Crear un diccionario para almacenar los grupos
grupos_plume = {}
grupos_bkg = {}

# Usar groupby para agrupar los datos según la columna 'intervalo_distancia'
for nombre_grupo, grupo in plume.groupby('intervalo_PCA'):
    grupos_plume[nombre_grupo] = grupo
    

for nombre_grupo, grupo in bkg.groupby('intervalo_PCA'):
    grupos_bkg[nombre_grupo] = grupo
    

plume_int0 = grupos_plume['Intervalo_0']
plume_int1 = grupos_plume['Intervalo_1']
plume_int2 = grupos_plume['Intervalo_2']
plume_int3 = grupos_plume['Intervalo_3']
plume_int4 = grupos_plume['Otro']
# plume_int5 = grupos_plume['Intervalo_5']
# plume_int6 = grupos_plume['Intervalo_6']
# plume_int7 = grupos_plume['Otro'] 

plume_int0.set_index('TIME', inplace=True)
plume_int1.set_index('TIME', inplace=True)
plume_int2.set_index('TIME', inplace=True)
plume_int3.set_index('TIME', inplace=True)
plume_int4.set_index('TIME', inplace=True)
# plume_int5.set_index('TIME', inplace=True)
# plume_int6.set_index('TIME', inplace=True)
# plume_int7.set_index('TIME', inplace=True)

# bkg_int0 = grupos_bkg['Intervalo_0']
# bkg_int1 = grupos_bkg['Intervalo_1']
# bkg_int2 = grupos_bkg['Intervalo_2']
# bkg_int3 = grupos_bkg['Intervalo_3']
# bkg_int4 = grupos_bkg['Otro']
# bkg_int5 = grupos_bkg['Intervalo_5']
# bkg_int6 = grupos_bkg['Intervalo_6']
# bkg_int7 = grupos_bkg['Otro'] 

# bkg_int0.set_index('TIME', inplace=True)
# bkg_int1.set_index('TIME', inplace=True)
# bkg_int2.set_index('TIME', inplace=True)
# bkg_int3.set_index('TIME', inplace=True)
# bkg_int4.set_index('TIME', inplace=True)
# bkg_int5.set_index('TIME', inplace=True)
# bkg_int6.set_index('TIME', inplace=True)
# bkg_int7.set_index('TIME', inplace=True)


intervalos_plume = [plume_int0, plume_int1, plume_int2, plume_int3, plume_int4]
#intervalos_bkg = [bkg_int0, bkg_int1, bkg_int2, bkg_int3, bkg_int4]

x = [1, 2, 3, 4, 5]

colors = ['forestgreen','magenta','red','blue','slategray','saddlebrown','darkorange','dodgerblue']
intervalos = ['0-0.95','0.95-1.12','1.12-1.30','nd']

# Variables = [BC_stats,ABSR_stats,MAC_stats, PCA_stats, SSA_R_stats, SSA_B_stats, AAE_stats,Isoprene_stats,Toluene_stats,ON_stats,CO_stats,
#              PM1_stats, BC_fraction_stats, OA_fraction_stats, SIA_stats]
# number_points_variables = [count_BC,count_ABSR,count_MAC, count_PCA, count_SSA_R, count_SSA_B, count_AAE, count_Isoprene, count_Toluene, count_ON,count_CO,
#                            count_PM1, count_BC_fraction, count_OA_fraction, count_SIA]
color_var = ['black','red','black','orange','purple','blue','navy','lime']#,'grey','green','pink','darkcyan','black','lawngreen','navy']
name_var = ['BC','ABS$_{630 nm}$','MAC$_{630 nm}$','PCA','SSA$_{630 nm}$','SSA$_{450 nm}$','AAE$_{450-630 nm}$','[NRPM$_1$]/BC']#,'Isoprene','Toluene','Organo nitrates','CO','PM1(AMS+sp2)','BC_PM1','OA_PM1', 'SIA_PM1']

variables = ['BC_STP','ABS_R','MAC','PCA','SSA_R','SSA_B','AAE','NRPM_BC']

counter_plume = []
Parameters_plume = []
Transect_plume = []

counter_bkg = []
Parameters_bkg = []
Transect_bkg = []


print('------------------------------------------------------')
# Diccionario para almacenar los resultados
results = {}

results_bkg = {}

for j in range(len(intervalos)):
    print('Starting: ', intervalos[j])
    
    results[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    results_bkg[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    
    for var in variables:
        print(var)
        
        Transect_plume = intervalos_plume[j][var]
        Transect_plume.dropna(inplace=True)
        
        percentiles = np.percentile(Transect_plume, [25, 50, 75])
        count = Transect_plume.count()
        
        results[intervalos[j]][var] = {
            '25th_percentile': percentiles[0],
            '50th_percentile': percentiles[1],
            '75th_percentile': percentiles[2],
            'count': count
        }
        
        # print(f"{var}: 25th percentile = {percentiles[0]}, 50th percentile = {percentiles[1]}, 75th percentile = {percentiles[2]}")
        # print(f"Size of {var} is: {count}")
        
        
        # Transect_bkg = intervalos_bkg[j][var]
        # Transect_bkg.dropna(inplace=True)
        
        # percentiles_bkg = np.percentile(Transect_bkg, [25, 50, 75])
        # count_bkg = Transect_bkg.count()
        
        # print(percentiles_bkg)
        # print(percentiles)
        
        # results_bkg[intervalos[j]][var] = {
        #     '25th_percentile': percentiles_bkg[0],
        #     '50th_percentile': percentiles_bkg[1],
        #     '75th_percentile': percentiles_bkg[2],
        #     'count': count_bkg
        # }
        
        
        print(f"{var} has finished... ")
        
        
    
    print('-------------------------------------')


for j in range(len(variables)):
    #print(j)
    
    # Extraer los datos para la gráfica
    intervals = list(results.keys())
    x = np.arange(len(intervals))  # Eje X
    
    y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
    y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
    y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]
    
    # Calcular barras de error (usando distancia intercuartílica como ejemplo)
    error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
    error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]
    
    
    
    
#     # intervals_bkg = list(results_bkg.keys())
#     # x_bkg = np.arange(len(intervals_bkg))  # Eje X
    
#     # y_25th_bkg = [results_bkg[interval_bkg][variables[j]]['25th_percentile'] for interval_bkg in intervals_bkg]
#     # y_50th_bkg = [results_bkg[interval_bkg][variables[j]]['50th_percentile'] for interval_bkg in intervals_bkg]
#     # y_75th_bkg = [results_bkg[interval_bkg][variables[j]]['75th_percentile'] for interval_bkg in intervals_bkg]
    
#     # # Calcular barras de error (usando distancia intercuartílica como ejemplo)
#     # error_bars_25th_bkg = [y_50_bkg - y_25_bkg for y_50_bkg, y_25_bkg in zip(y_50th_bkg, y_25th_bkg)]
#     # error_bars_75th_bkg = [y_75_bkg - y_50_bkg for y_75_bkg, y_50_bkg in zip(y_75th_bkg, y_50th_bkg)]
    
    
    
    # Crear figura de error bars
    fig, ax = plt.subplots(figsize=(8,4))
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)
    
    # Graficar percentiles con barras de error
    ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5)#, label='in plume')
    #ax.errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = color_var[j], fmt='-*', capsize=5, label='background')
    
    # Configurar etiquetas y título
    ax.set_xlabel('Photochemical age proxy [Log$_{10}$($O_{3}$/$NO_{x}$)]')
    ax.set_ylabel(name_var[j])
    #ax.set_title('Percentiles con Barras de Error')
    ax.set_xticks(x)
    ax.set_xticklabels(intervals)
    ax.legend()
    
    # Mostrar la gráfica
    plt.show()
    

# j=2

# # Crear figura de error bars
# fig, ax = plt.subplots(figsize=(10, 6))

# # Extraer los datos para la gráfica
# intervals = list(results.keys())
# x = np.arange(len(intervals))  # Eje X
# y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
# y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
# y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]

# # Calcular barras de error (usando distancia intercuartílica como ejemplo)
# error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
# error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]

# # Graficar percentiles con barras de error
# ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='50th Percentile')

# # Configurar etiquetas y título
# ax.set_xlabel('Intervalos')
# ax.set_ylabel('Percentiles')
# ax.set_title('Percentiles con Barras de Error')
# ax.set_xticks(x)
# ax.set_xticklabels(intervals)
# ax.legend()

###########----------------------------------****** Clasification by NR-PM1/BC **********-------------------------------------------------------------#########################################
plume['intervalo_NRPM'] = plume.apply(clasificar_puntos_NR_PM1, axis=1)
bkg['intervalo_NRPM'] = bkg.apply(clasificar_puntos_NR_PM1, axis=1)


# Crear un diccionario para almacenar los grupos
grupos_plume = {}
grupos_bkg = {}

# Usar groupby para agrupar los datos según la columna 'intervalo_distancia'
for nombre_grupo, grupo in plume.groupby('intervalo_NRPM'):
    grupos_plume[nombre_grupo] = grupo
    

for nombre_grupo, grupo in bkg.groupby('intervalo_NRPM'):
    grupos_bkg[nombre_grupo] = grupo
    

plume_int0 = grupos_plume['Intervalo_0']
plume_int1 = grupos_plume['Intervalo_1']
plume_int2 = grupos_plume['Intervalo_2']
plume_int3 = grupos_plume['Intervalo_3']
plume_int4 = grupos_plume['Otro']
# plume_int5 = grupos_plume['Intervalo_5']
# plume_int6 = grupos_plume['Intervalo_6']
# plume_int7 = grupos_plume['Otro'] 

plume_int0.set_index('TIME', inplace=True)
plume_int1.set_index('TIME', inplace=True)
plume_int2.set_index('TIME', inplace=True)
plume_int3.set_index('TIME', inplace=True)
plume_int4.set_index('TIME', inplace=True)
# plume_int5.set_index('TIME', inplace=True)
# plume_int6.set_index('TIME', inplace=True)
# plume_int7.set_index('TIME', inplace=True)

# bkg_int0 = grupos_bkg['Intervalo_0']
# bkg_int1 = grupos_bkg['Intervalo_1']
# bkg_int2 = grupos_bkg['Intervalo_2']
# bkg_int3 = grupos_bkg['Intervalo_3']
# bkg_int4 = grupos_bkg['Otro']
# bkg_int5 = grupos_bkg['Intervalo_5']
# bkg_int6 = grupos_bkg['Intervalo_6']
# bkg_int7 = grupos_bkg['Otro'] 

# bkg_int0.set_index('TIME', inplace=True)
# bkg_int1.set_index('TIME', inplace=True)
# bkg_int2.set_index('TIME', inplace=True)
# bkg_int3.set_index('TIME', inplace=True)
# bkg_int4.set_index('TIME', inplace=True)
# bkg_int5.set_index('TIME', inplace=True)
# bkg_int6.set_index('TIME', inplace=True)
# bkg_int7.set_index('TIME', inplace=True)


intervalos_plume = [plume_int0, plume_int1, plume_int2, plume_int3, plume_int4]
#intervalos_bkg = [bkg_int0, bkg_int1, bkg_int2, bkg_int3, bkg_int4]

x = [1, 2, 3, 4, 5]

colors = ['forestgreen','magenta','red','blue','slategray','saddlebrown','darkorange','dodgerblue']
intervalos = ['0-15','15-25','25-35','nd']

# Variables = [BC_stats,ABSR_stats,MAC_stats, PCA_stats, SSA_R_stats, SSA_B_stats, AAE_stats,Isoprene_stats,Toluene_stats,ON_stats,CO_stats,
#              PM1_stats, BC_fraction_stats, OA_fraction_stats, SIA_stats]
# number_points_variables = [count_BC,count_ABSR,count_MAC, count_PCA, count_SSA_R, count_SSA_B, count_AAE, count_Isoprene, count_Toluene, count_ON,count_CO,
#                            count_PM1, count_BC_fraction, count_OA_fraction, count_SIA]
color_var = ['black','red','black','orange','purple','blue','navy','lime']#,'grey','green','pink','darkcyan','black','lawngreen','navy']
name_var = ['BC','ABS$_{630 nm}$','MAC$_{630 nm}$','PCA','SSA$_{630 nm}$','SSA$_{450 nm}$','AAE$_{450-630 nm}$','[NRPM$_1$]/BC']#,'Isoprene','Toluene','Organo nitrates','CO','PM1(AMS+sp2)','BC_PM1','OA_PM1', 'SIA_PM1']

variables = ['BC_STP','ABS_R','MAC','PCA','SSA_R','SSA_B','AAE','NRPM_BC']

counter_plume = []
Parameters_plume = []
Transect_plume = []

counter_bkg = []
Parameters_bkg = []
Transect_bkg = []

print('------------------------------------------------------')
# Diccionario para almacenar los resultados
results = {}

results_bkg = {}

for j in range(len(intervalos)):
    print('Starting: ', intervalos[j])
    
    results[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    results_bkg[intervalos[j]] = {}  # Diccionario para almacenar resultados de cada intervalo
    
    for var in variables:
        print(var)
        
        Transect_plume = intervalos_plume[j][var]
        Transect_plume.dropna(inplace=True)
        
        percentiles = np.percentile(Transect_plume, [25, 50, 75])
        count = Transect_plume.count()
        
        results[intervalos[j]][var] = {
            '25th_percentile': percentiles[0],
            '50th_percentile': percentiles[1],
            '75th_percentile': percentiles[2],
            'count': count
        }
        
        # print(f"{var}: 25th percentile = {percentiles[0]}, 50th percentile = {percentiles[1]}, 75th percentile = {percentiles[2]}")
        # print(f"Size of {var} is: {count}")
        
        
        # Transect_bkg = intervalos_bkg[j][var]
        # Transect_bkg.dropna(inplace=True)
        
        # percentiles_bkg = np.percentile(Transect_bkg, [25, 50, 75])
        # count_bkg = Transect_bkg.count()
        
        # print(percentiles_bkg)
        # print(percentiles)
        
        # results_bkg[intervalos[j]][var] = {
        #     '25th_percentile': percentiles_bkg[0],
        #     '50th_percentile': percentiles_bkg[1],
        #     '75th_percentile': percentiles_bkg[2],
        #     'count': count_bkg
        # }
        
        
        print(f"{var} has finished... ")
        
        
    
    print('-------------------------------------')


for j in range(len(variables)):
    #print(j)
    
    # Extraer los datos para la gráfica
    intervals = list(results.keys())
    x = np.arange(len(intervals))  # Eje X
    
    y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
    y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
    y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]
    
    # Calcular barras de error (usando distancia intercuartílica como ejemplo)
    error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
    error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]
    
    
    
    
#     # intervals_bkg = list(results_bkg.keys())
#     # x_bkg = np.arange(len(intervals_bkg))  # Eje X
    
#     # y_25th_bkg = [results_bkg[interval_bkg][variables[j]]['25th_percentile'] for interval_bkg in intervals_bkg]
#     # y_50th_bkg = [results_bkg[interval_bkg][variables[j]]['50th_percentile'] for interval_bkg in intervals_bkg]
#     # y_75th_bkg = [results_bkg[interval_bkg][variables[j]]['75th_percentile'] for interval_bkg in intervals_bkg]
    
#     # # Calcular barras de error (usando distancia intercuartílica como ejemplo)
#     # error_bars_25th_bkg = [y_50_bkg - y_25_bkg for y_50_bkg, y_25_bkg in zip(y_50th_bkg, y_25th_bkg)]
#     # error_bars_75th_bkg = [y_75_bkg - y_50_bkg for y_75_bkg, y_50_bkg in zip(y_75th_bkg, y_50th_bkg)]
    
    
    
    # Crear figura de error bars
    fig, ax = plt.subplots(figsize=(8,4))
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95, wspace=0.35, hspace=0.45)
    
    # Graficar percentiles con barras de error
    ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5)#, label='in plume')
    #ax.errorbar(x_bkg+0.2, y_50th_bkg, yerr=[error_bars_25th_bkg, error_bars_75th_bkg], color = color_var[j], fmt='-*', capsize=5, label='background')
    
    # Configurar etiquetas y título
    ax.set_xlabel('[NR-PM$_1$]/[BC]')
    ax.set_ylabel(name_var[j])
    #ax.set_title('Percentiles con Barras de Error')
    ax.set_xticks(x)
    ax.set_xticklabels(intervals)
    ax.legend()
    
    # Mostrar la gráfica
    plt.show()
    

# j=2

# # Crear figura de error bars
# fig, ax = plt.subplots(figsize=(10, 6))

# # Extraer los datos para la gráfica
# intervals = list(results.keys())
# x = np.arange(len(intervals))  # Eje X
# y_25th = [results[interval][variables[j]]['25th_percentile'] for interval in intervals]
# y_50th = [results[interval][variables[j]]['50th_percentile'] for interval in intervals]
# y_75th = [results[interval][variables[j]]['75th_percentile'] for interval in intervals]

# # Calcular barras de error (usando distancia intercuartílica como ejemplo)
# error_bars_25th = [y_50 - y_25 for y_50, y_25 in zip(y_50th, y_25th)]
# error_bars_75th = [y_75 - y_50 for y_75, y_50 in zip(y_75th, y_50th)]

# # Graficar percentiles con barras de error
# ax.errorbar(x, y_50th, yerr=[error_bars_25th, error_bars_75th], color = color_var[j], fmt='-o', capsize=5, label='50th Percentile')

# # Configurar etiquetas y título
# ax.set_xlabel('Intervalos')
# ax.set_ylabel('Percentiles')
# ax.set_title('Percentiles con Barras de Error')
# ax.set_xticks(x)
# ax.set_xticklabels(intervals)
# ax.legend()













#######################################################################################################################
############-----------------------------------------------The end--------------------------------------######################


# fig1, ax1 = plt.subplots(figsize=(6,4))
# #ax2 = ax1.twinx()
# #fig2, ax2 = plt.subplots(figsize=(6,4))

# PM1_stats =[]
# BC_stats = []
# BC_fraction_stats = []
# OA_fraction_stats = []
# SIA_stats = []
# MAC_stats = []
# ABSR_stats = []
# PCA_stats = []
# BrC_stats = []
# SSA_R_stats = []
# SSA_B_stats = []
# AAE_stats = []
# ON_stats = []
# Isoprene_stats = []
# Toluene_stats = []
# CO_stats = []
# #VOCs = []

# count_PM1 = []
# count_BC = []
# count_BC_fraction =[]
# count_OA_fraction = []
# count_SIA = []
# count_MAC = []
# count_ABSR = []
# count_PCA = []
# count_BrC = []
# count_SSA_R = []
# count_SSA_B = []
# count_AAE = []
# count_ON = []
# count_Isoprene = []
# count_Toluene = []
# count_CO = []
# #count_VOCs = []


# for j in range(len(intervalos)):
#    ##------------ CO excess -------------###
    
#     # x=intervalos[j]['CO']
#     # y=intervalos[j]['BC_STP']* 1000
    
#     # mask = ~np.isnan(x) & ~np.isnan(y)
#     # x_clean = x[mask]
#     # y_clean = y[mask]
    
#     # popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
#     # print(*popt_a)
#     # exc_co=-popt_a[1]/popt_a[0]#a et b (first order coefficients) 
#     # list_exc_co.append(exc_co)
#     # rsquared.append(round(np.corrcoef(x, y)[0,1],3))
    
#     # BC_COexc_co = (intervalos[j]['BC_STP']* 1000)/(intervalos[j]['CO']-exc_co)
#     # Ratio_BC_CO_exc.append(BC_COexc_co.mean())
    
    
#     # x=intervalos[j]['CO']-exc_co
#     # #y=intervalos[j]['BC_STP']* 1000
    
#     # mask = ~np.isnan(x) & ~np.isnan(y)
#     # x_clean = x[mask]
#     # y_clean = y[mask]
    
#     # popt_a, pcov_a = curve_fit(affine, x_clean, y_clean)
#     # ax1.plot(x_clean, y_clean, '.', color= colors[j],label=labels[j])
#     # ax1.plot(xx, popt_a*xx, '-', color= colors[j], label='y=' + str(round(popt_a[0],2)))
    
#     ###------------- Error bars stats ------------------------#####
    
#     ###**** ---- BC ---- ****###
#     Var = intervalos[j]['BC_STP']
#     Var.dropna(inplace=True)
    
#     BC_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_BC.append(Var.count())
    
#     ###**** ---- ABSR ---- ****###
#     Var = intervalos[j]['ABS_R']
#     Var.dropna(inplace=True)
    
#     ABSR_stats.append(np.percentile(Var, [25, 50, 75]))#
#     count_ABSR.append(Var.count())
    
#     ###**** ---- MAC ---- ****###
#     Var = intervalos[j]['MAC']
#     Var.dropna(inplace=True)
    
#     MAC_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_MAC.append(Var.count())
    
#     ###**** ---- Log10(O3/NOx) = PCA (proxy prhochemical age) ---- ****###
    
#     #intervalos[j].loc[intervalos[j]['ABS_R'] >2.9, 'PCA'] = np.nan
#     Var = intervalos[j]['PCA']
    
#     Var.dropna(inplace=True)
    
#     PCA_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_PCA.append(Var.count())
    
#     ###**** ---- SSA ---- ****###
#     Var = intervalos[j]['SSA_R']
#     Var.dropna(inplace=True)
    
#     SSA_R_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_SSA_R.append(Var.count())
    
#     Var = intervalos[j]['SSA_B']
#     Var.dropna(inplace=True)
    
#     SSA_B_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_SSA_B.append(Var.count())
    
#     ###**** ---- AAE ---- ****###
#     Var = intervalos[j]['AAE']
#     Var.dropna(inplace=True)
    
#     AAE_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_AAE.append(Var.count())
    
#     ###**** ---- Isoprene ---- ****###
#     Var = intervalos[j]['Isoprene']
#     Var.dropna(inplace=True)
    
#     Isoprene_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_Isoprene.append(Var.count())
    
#     ###**** ---- Toluene ---- ****###
#     Var = intervalos[j]['Toluene']
#     Var.dropna(inplace=True)
    
#     Toluene_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_Toluene.append(Var.count())
    
#     ###**** ---- ONs ---- ****###
#     Var = intervalos[j]['ONs']
#     Var.dropna(inplace=True)
    
#     ON_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_ON.append(Var.count())
    
#     ###**** ---- CO ---- ****###
#     Var = intervalos[j]['CO']
#     Var.dropna(inplace=True)
    
#     CO_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_CO.append(Var.count())
    
    
#     ###**** ---- PM1 ---- ****###
#     Var = intervalos[j]['PM1']
#     Var.dropna(inplace=True)
    
#     PM1_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_PM1.append(Var.count())
    
#     ###**** ---- BC_fraction ---- ****###
#     Var = intervalos[j]['BC_fraction']
#     Var.dropna(inplace=True)
    
#     BC_fraction_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_BC_fraction.append(Var.count())
    
#     ###**** ---- OA_fraction ---- ****###
#     Var = intervalos[j]['OA_fraction']
#     Var.dropna(inplace=True)
    
#     OA_fraction_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_OA_fraction.append(Var.count())
    
#     ###**** ---- SIA_fraction ---- ****###
#     Var = intervalos[j]['SIA']
#     Var.dropna(inplace=True)
    
#     SIA_stats.append(np.percentile(Var, [25, 50, 75]))
#     count_SIA.append(Var.count())


# for i in range(len(Variables)):
#     Stats = Variables[i]
#     count_var = number_points_variables[i]
    
#     y1 = [Stats[0][1],Stats[1][1],Stats[2][1],Stats[3][1],Stats[4][1],Stats[5][1],Stats[6][1],Stats[7][1]]
#     errors = [(Stats[0][1] - Stats[0][0], Stats[0][2] - Stats[0][1]),  # Error para A
#       (Stats[1][1] - Stats[1][0], Stats[1][2] - Stats[1][1]),  # Error para B
#       (Stats[2][1] - Stats[2][0], Stats[2][2] - Stats[2][1]),  # Error para C
#       (Stats[3][1] - Stats[3][0], Stats[3][2] - Stats[3][1]),  # Error para A
#       (Stats[4][1] - Stats[4][0], Stats[4][2] - Stats[4][1]),  # Error para A
#       (Stats[5][1] - Stats[5][0], Stats[5][2] - Stats[5][1]),  # Error para A
#       (Stats[6][1] - Stats[6][0], Stats[6][2] - Stats[6][1]),
#       (Stats[7][1] - Stats[7][0], Stats[7][2] - Stats[7][1])]
    
#     fig, ax1 = plt.subplots(figsize=(6,4))
#     # Configurar primer eje y (izquierda)
#     color = color_var[i]
#     ax1.set_ylabel(name_var[i], color=color)
#     ax1.errorbar(x, y1, yerr=np.transpose(errors), color=color, fmt='-o', label=name_var[i],capsize=5)
#     #ax1.errorbar(x, y1, yerr=y_errors, xerr=x_errors, color=color, fmt='-o', label=name_var[i])#, elinewidth=2, capsize=5,)
#     ax1.tick_params(axis='y', labelcolor=color)
#     ax1.set_xticks(x)  # Definir las ubicaciones de los ticks
#     # ax1.set_xticklabels(['<=1.0', '1.2', '1.3', '1.4', '1.5', '>1.5'])
#     # ax1.set_xlabel('Proxy Photochemical age')
#     ax1.set_xticklabels(['<=3', '4', '5', '6', '7', '8','9','>=10'])
#     ax1.set_xlabel('Processing time (hours)')
#     # ax1.set_xticklabels(['<=60', '60-80', '80-100', '100-120', '120-140', '140-160','>=160'])
#     # ax1.set_xlabel('Distance (km)')
#     #ax1.set_ylim(0,max(errors[2])+0.02)
    
#     # Añadir anotaciones con el número de puntos en cada bin
#     for k, count in enumerate(count_var):
#         ax1.text(x[k]+0.2, y1[k] + max(errors[1]) + 0.02 , str(count), ha='center', va='bottom', color=color)
#         #ax1.set_ylim(0,y1[i] + max(errors[2]) + 0.02)
    
#     nom_trace= save_path+name_var[i]+'_by_time'
#     #plt.savefig(nom_trace,transparent=True)
    
