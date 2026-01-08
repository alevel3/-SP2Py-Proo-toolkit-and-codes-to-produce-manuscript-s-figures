#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 14:45:33 2024

@author: velazqueza
"""
### -### -------------- This code belongs to the most recient versions of the codes for ACROSS----------- ##
### Date of modification: 12/08/2024

### *-*- Objective: Calculate the size distribution by processing time (7 intervals) -*-*###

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

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline

import SP2_functions_traitement_rawdata_AVG_v3
from pathlib import Path
import matplotlib.dates as mdates
from scipy.optimize import curve_fit
import datetime as dt
from matplotlib.pyplot import cm
import struct
import math as m
from statistics import median

### -------------- Funciones utiles ----------------------- ###
def clasificar_puntos_dist(row):
    intervalos = [(0, 60), (60, 80), (80,100), (100,120), (120,140), (140,160), (160,250)]#intervalos = [(0, 0.6), (0.6, 0.8), (0.8, 1.0)]
    for i, (min_intervalo, max_intervalo) in enumerate(intervalos):
        # print(i)
        # print(min_intervalo,max_intervalo)
        # print(intervalos[i])
        if min_intervalo <= row['dist'] < max_intervalo:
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

# def line(x, a, b,c,a2,b2,c2,a3,b3,c3):
#     return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))+a3/(((2*3.14)**0.5)*np.log(c3))*np.exp(-(((np.log(x)-np.log(b3))**2)/(2*(np.log(c3)**2))))
# def line1(x, a, b,c,a2,b2,c2):
#     return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))

def line(x, a, b,c,a2,b2,c2):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))
def line1(x, a, b,c,a2,b2,c2):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))


## a. df_total = Mass and number concentration non resample (df_total) #

def lit_fichier_conc_total(chemin1):
    
    usecols0=[0,1,2,3,4,5,6,7,8,9]
    labels=['Height','ind','mass','flow','TIME','D','a_ini','delta_t','sample_V','N']##AVG treat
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

### -------------- Importation of SP2 files treated with PYSP2 (Tinorua et al. 2023) -------------------------------------###

dir_path = '/home/velazqueza/ACROSS_spyder/SP2/Outputs/Update_dataframes_ini_file_22Jan2024/'#'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/Update_dataframes_ini_file_22Jan2024/'##'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
list_flights = ['F25','F26','F28','F29','F30','F31','F32','F33','F34','F35','F36']#'20220616',
dir_files_df_resem = []
dir_files_df_total = []
df_conc_resem_name = 'result_conc.csv'
df_total_name = 'df_total.csv' 


for i in list_dates :
    ## Type of syntasis# -> dir_path+list_dates[0]+'/'+list_dates[0]+file_name#
    
    ## df_resample ##
    dir_files_df_resem.append(glob.glob(dir_path+i+'/'+i+df_conc_resem_name))
    
    ## df_total ##
    dir_files_df_total.append(glob.glob(dir_path+i+'/'+i+df_total_name))
    
    
# dir_files_df_resem = sorted(dir_files_df_resem)
# all_chemin_files_df_resem = np.concatenate(dir_files_df_resem)


# # dfR_SP2_vol25 = lit_fichier_conc_resem(all_chemin_files_df_resem[0])
# dfR_SP2_vol26 = lit_fichier_conc_resem(all_chemin_files_df_resem[1])
# dfR_SP2_vol28 = lit_fichier_conc_resem(all_chemin_files_df_resem[2])
# dfR_SP2_vol29 = lit_fichier_conc_resem(all_chemin_files_df_resem[3])
# dfR_SP2_vol30 = lit_fichier_conc_resem(all_chemin_files_df_resem[4])
# # dfR_SP2_vol31 = lit_fichier_conc_resem(all_chemin_files_df_resem[5])
# dfR_SP2_vol32 = lit_fichier_conc_resem(all_chemin_files_df_resem[6])
# dfR_SP2_vol33 = lit_fichier_conc_resem(all_chemin_files_df_resem[7])
# dfR_SP2_vol34 = lit_fichier_conc_resem(all_chemin_files_df_resem[8])
# dfR_SP2_vol35 = lit_fichier_conc_resem(all_chemin_files_df_resem[9])
# dfR_SP2_vol36 = lit_fichier_conc_resem(all_chemin_files_df_resem[10])

dir_files_df_total = sorted(dir_files_df_total)
all_chemin_files_df_total = np.concatenate(dir_files_df_total)


# dfT_SP2_vol25 = lit_fichier_conc_total(all_chemin_files_df_total[0])
dfT_SP2_vol26 = lit_fichier_conc_total(all_chemin_files_df_total[1])
dfT_SP2_vol28 = lit_fichier_conc_total(all_chemin_files_df_total[2])
dfT_SP2_vol29 = lit_fichier_conc_total(all_chemin_files_df_total[3])
dfT_SP2_vol30 = lit_fichier_conc_total(all_chemin_files_df_total[4])
# dfT_SP2_vol31 = lit_fichier_conc_total(all_chemin_files_df_total[5])
dfT_SP2_vol32 = lit_fichier_conc_total(all_chemin_files_df_total[6])
dfT_SP2_vol33 = lit_fichier_conc_total(all_chemin_files_df_total[7])
dfT_SP2_vol34 = lit_fichier_conc_total(all_chemin_files_df_total[8])
dfT_SP2_vol35 = lit_fichier_conc_total(all_chemin_files_df_total[9])
dfT_SP2_vol36 = lit_fichier_conc_total(all_chemin_files_df_total[10])


# %% ## -------------- Importation of combined_df: dataframe used as index to search for times and group in intervals ----------------------- ###

##----- previous versions ----###

# #combined_df=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Dataframes/Distance_calculation_from_Paris_1min/combined_df_dist_tmp_calc.csv',sep='\t')
# #combined_df['TIME']=pd.to_datetime(combined_df['TIME'], format='%Y-%m-%d %H:%M:%S')
# #combined_df['intervalo_distancia'] = combined_df.apply(clasificar_puntos_dist, axis=1)

# plume=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/plume_F28_F30_F32_F36.csv')##9flights
# plume['TIME']=pd.to_datetime(plume['TIME'], format='%Y-%m-%d %H:%M:%S')

# bkg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/bkg_9flights.csv')
# bkg['TIME']=pd.to_datetime(bkg['TIME'], format='%Y-%m-%d %H:%M:%S')

# plume.reset_index(inplace=True)
# bkg.reset_index(inplace=True)
# #df_mixing_plume['intervalo_tiempo'] = df_mixing_plume.apply(clasificar_puntos_tmp, axis=1)

# df_below_10 = []
# df_between_10_25 = []
# df_between_25_50 = []
# df_between_50_75 = []
# df_above_75 = []

# # # Iterar sobre las filas del DataFrame
# # for i in range(len(plume)): #--->plume
# #     tmp_value = plume['tmp_hrs'][i]
    
# #     if tmp_value <= plume['tmp_hrs'].quantile(0.25):
# #         # Añadir la fila al DataFrame de valores menores o iguales al percentil 25
# #         df_below_10.append(plume.iloc[i])
# #         #print(tmp_value, 'is <= 25 percentile')
        
# #     # elif tmp_value >  plume2['tmp_hrs'].quantile(0.10) and tmp_value <= plume2['tmp_hrs'].quantile(0.25):
# #     #     # Añadir la fila al DataFrame de valores mayores o iguales al percentil 75
# #     #     df_between_10_25.append(plume2.iloc[i])
# #     #     #print(tmp_value, 'is >= 75 percentile')
        
# #     elif tmp_value >  plume['tmp_hrs'].quantile(0.25) and tmp_value <= plume['tmp_hrs'].quantile(0.50):
# #         df_between_25_50.append(plume.iloc[i])
        
        
# #     elif tmp_value >  plume['tmp_hrs'].quantile(0.50) and tmp_value <= plume['tmp_hrs'].quantile(0.75):
# #         df_between_50_75.append(plume.iloc[i])
        
        
# #     elif tmp_value >  plume['tmp_hrs'].quantile(0.75):# and tmp_value > plume['tmp_hrs'].quantile(0.90):
# #         df_above_75.append(plume.iloc[i])
        
# #     else:
# #         # Añadir la fila al DataFrame de valores entre el percentil 25 y 75
# #         print('I am missing:', plume['tmp_hrs'] .iloc[i] )

# # Iterar sobre las filas del DataFrame
# for i in range(len(bkg)): #--->plume
#     tmp_value = bkg['tmp_hrs'][i]
    
#     if tmp_value <= bkg['tmp_hrs'].quantile(0.25):
#         # Añadir la fila al DataFrame de valores menores o iguales al percentil 25
#         df_below_10.append(bkg.iloc[i])
#         #print(tmp_value, 'is <= 25 percentile')
        
#     # elif tmp_value >  plume2['tmp_hrs'].quantile(0.10) and tmp_value <= plume2['tmp_hrs'].quantile(0.25):
#     #     # Añadir la fila al DataFrame de valores mayores o iguales al percentil 75
#     #     df_between_10_25.append(plume2.iloc[i])
#     #     #print(tmp_value, 'is >= 75 percentile')
        
#     elif tmp_value >  bkg['tmp_hrs'].quantile(0.25) and tmp_value <= bkg['tmp_hrs'].quantile(0.50):
#         df_between_25_50.append(bkg.iloc[i])
        
        
#     elif tmp_value > bkg['tmp_hrs'].quantile(0.50) and tmp_value <= bkg['tmp_hrs'].quantile(0.75):
#         df_between_50_75.append(bkg.iloc[i])
        
        
#     elif tmp_value >  bkg['tmp_hrs'].quantile(0.75):# and tmp_value > plume['tmp_hrs'].quantile(0.90):
#         df_above_75.append(bkg.iloc[i])
        
#     else:
#         # Añadir la fila al DataFrame de valores entre el percentil 25 y 75
#         print('I am missing:', bkg['tmp_hrs'] .iloc[i] )

# df_below_10 = pd.DataFrame(df_below_10)
# #df_between_10_25 = pd.DataFrame(df_between_10_25)
# df_between_25_50 = pd.DataFrame(df_between_25_50)
# df_between_50_75 = pd.DataFrame(df_between_50_75)
# df_above_75 = pd.DataFrame(df_above_75)

# print(len(bkg))

# print(len(df_below_10)+len(df_between_25_50)+len(df_between_50_75)+len(df_above_75))

# intervalos_plume = [df_below_10, df_between_25_50, df_between_50_75, df_above_75]
# #intervalos_bkg = [bkg_int0, bkg_int1, bkg_int2, bkg_int3, bkg_int4, bkg_int5, bkg_int6, bkg_int7 ]

# # x = [1, 2, 3, 4, 5, 6, 7, 8]
# # intervalos = ['<=3','4','5','6','7','8','9','>=10']

# #intervalos = [intervalo_0, intervalo_1, intervalo_2, intervalo_3, intervalo_4, intervalo_5, intervalo_6, intervalo_7]

##----- most recient version coming from "Figures paper1_Nature_v3" ----###

df_below_10_plume = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_df_below_10.csv')
df_between_25_50_plume = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_df_between_25_50.csv')
df_between_50_75_plume = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_df_between_50_75.csv')
df_above_75_plume = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_df_above_75.csv')

df_below_10_plume['TIME']=pd.to_datetime(df_below_10_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
df_between_25_50_plume['TIME']=pd.to_datetime(df_between_25_50_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
df_between_50_75_plume['TIME']=pd.to_datetime(df_between_50_75_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
df_above_75_plume['TIME']=pd.to_datetime(df_above_75_plume['TIME'], format='%Y-%m-%d %H:%M:%S')


df_below_10_bkg = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_df_below_10.csv')
df_between_25_50_bkg = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_df_between_25_50.csv')
df_between_50_75_bkg = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_df_between_50_75.csv')
df_above_75_bkg = pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_df_above_75.csv')

df_below_10_bkg['TIME']=pd.to_datetime(df_below_10_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
df_between_25_50_bkg['TIME']=pd.to_datetime(df_between_25_50_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
df_between_50_75_bkg['TIME']=pd.to_datetime(df_between_50_75_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
df_above_75_bkg['TIME']=pd.to_datetime(df_above_75_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')

intervalos_plume = [df_below_10_plume, df_between_25_50_plume, df_between_50_75_plume, df_above_75_plume]
intervalos_bkg = [df_below_10_bkg, df_between_25_50_bkg, df_between_50_75_bkg, df_above_75_bkg]

# %% ####--------------- Creating the df total based on the time from the different intervals to obtain the observation point from df -------------------##
dfsT = [dfT_SP2_vol26, dfT_SP2_vol28, dfT_SP2_vol29, dfT_SP2_vol30, dfT_SP2_vol32, dfT_SP2_vol33, dfT_SP2_vol34, dfT_SP2_vol35, dfT_SP2_vol36]
list_dates = ['20220621','20220623','20220625','20220627','20220629','20220701','20220702','20220704','20220705']

# Definir la tolerancia en microsegundos
#tolerancia = pd.Timedelta(microseconds=1000)
#tolerancia = pd.Timedelta(minutes=0.5) # 30 segundos de tolerancia
tolerancia = pd.Timedelta(seconds=1)

# Lista para almacenar los nuevos dataframes
resultados = []

#save_path_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/4tresholds_quantiles_analysis_updated_12022025/4Flights/'#'NOT_normilized_fitting/'
#save_path_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/4tresholds_quantiles_analysis_updated_12022025/9Flights/'

save_path_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/4tresholds_quantiles_analysis_updated_12022025/Hysplit_13062025/4Flights/'

# Iterar sobre cada intervalo
for intervalo in intervalos_plume:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfsT:
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados.append(df_resultado)


## *-*-* ------------Here we create a loop to process all df_total_range files L1 to find the perfect fit -----------*-*-* ##

#dfR = [dfR_SP2_vol25, dfR_SP2_vol26, dfR_SP2_vol28, dfR_SP2_vol29, dfR_SP2_vol30, dfR_SP2_vol31, dfR_SP2_vol32, dfR_SP2_vol33, dfR_SP2_vol34, dfR_SP2_vol35, dfR_SP2_vol36]
dfT = [resultados[0], resultados[1], resultados[2], resultados[3]]#, resultados[4], resultados[5], resultados[6], resultados[7]]

#a=1
Bornes =[]
#D0=58.286
D0=90.3769#79.8249
for i in range (0,200):
    Bornes.append(D0)
    D0=D0*10**0.00684#0.004044250.0044045 #Bornes=fonctions_trt_data_brutes.creation_Bornes()

rho=1.800*10**(-6) ## in fg/nm3 #=1800 en kg/m3#microg/nm31.8*10**(-15)
sig=1.6


#axTot = plt.subplot()
fig, axTot = plt.subplots(figsize=(10, 10))
# fig2, axTot2 = plt.subplots(figsize=(10, 10))

colors = ['black','pink','cyan','forestgreen']#,'slategray','saddlebrown','darkorange','dodgerblue']
labels = ['4hrs','5hrs','7hrs','9hrs']

for j in range(len(dfT)):
    
    print(j)
    #print(list_dates[j])
    
    df_total = dfT[j]
    #df_resampled = dfR[j]
    
    
    ##--------------------------------------------------------------------------------##   
    
    ########## Here you recaltculate the mass as a function of the size distribution (on recalcule la masse pour tracer la distribution en masse)#####
    
    df_total_range=SP2_functions_traitement_rawdata_AVG_v3.data_frame_final_AVG_v1(df_total, Bornes)#data_frame_final(df_total,Bornes,a)#a=10 si une particule /10 enregistrée
   
    
    V_tot=df_total['sample_V'].sum()#in cm3 en m3*10**-6#*10 
    df_total_range['mass']=(rho*m.pi*((df_total_range['D'])**3)*df_total_range['N'])/6 #in fg
    df_total_range['conc_mass']=(df_total_range['mass']/V_tot)/1000# in microg/m3
    df_total_range['conc_nbre']=df_total_range['N']/V_tot#*1000000 #en part/cm3
    
    df_total_range['dM']=df_total_range['conc_mass']/(np.log10(df_total_range['D']*10**0.00684/df_total_range['D']))#0.0044045
    df_total_range['dN']=df_total_range['conc_nbre']/(np.log10(df_total_range['D']*10**0.00684/df_total_range['D']))
    
    ## => * Save the file * <= ###
    
    
    
    ###---------------- Remove D >= 300nm -----------------------####
    
    #df_total_range = df_total_range.loc[df_total_range['D'] >= 300] = np.nan
    df_total_range.loc[df_total_range['D']>=300, 'dM'] = 0#np.nan
    
    df_total_range.to_csv(save_path_dfs+'result_granulos_cible'+'_'+str(j)+'.csv', sep = '\t',index=False)#'Raw size distribution'
    
    ##--------------------------------------------------------------------------------##
    ########-**Here you create the fit of size to obtain the modes**- ##############
              ######## fit granulos / fit en log ##############   
    
    yM=df_total_range['dM']/df_total_range['dM'].sum()
    yN=df_total_range['dN']/df_total_range['dN'].sum()
    
    ##--------------------------------------------------------------------------------##
    
    ## *-Fitting: function of size distribution a,b,c,a2,b2,c2,a3,b3,c3 => the letters are the boundaries of the fitting (lower and upper bounds) to find the modes *-##
    
    #    Mode 1 : 30 nm < d p,VED < 70 nm and 1.2 < σ g < 1.9; 
    #    Mode 2, 90 < d p,VED < 140 nm and 1.2 < σ g < 1.9; 
    #    Mode 3, 150 < d p,VED < 250 nm and 1.3 < σ g < 1.9; 
    #    Mode 4, 350 < d p,VED < 500 nm and 1.6 < σ g < 3.
    
    ##--------------------------------------------------------------------------------##
    ## -*-*-* Pic du midi fitting -*-*-*#
    ##--------------------------------------------------------------------------------##
    # poptM, pcovM = curve_fit(line, df_total_range['D'], yM,bounds=([0,110,1.2,0,150,1.3], [0.05,140,1.9,0.07,250,1.9]),maxfev=100000)#, p0=[N2,N3,Dpg2],maxfev=10000
    # poptN, pcovN = curve_fit(line1, df_total_range['D'], yN,bounds=([0,70,0.2,0,100,0.5], [0.03,120,1.9,0.03,200,3]),maxfev=100000)#
    
    ## *3 modes fitting* ##
    # poptM, pcovM = curve_fit(line, df_total_range['D'], yM,bounds=([0,110,1.2,0,160,1.3,0,400,1.6], [0.05,140,1.9,0.07,200,1.9,0.05,600,3]),maxfev=100000)#, p0=[N2,N3,Dpg2],maxfev=10000   
    # poptN, pcovN = curve_fit(line1, df_total_range['D'], yN,bounds=([0,70,0.2,0,100,0.5], [0.03,120,1.9,0.03,200,3]),maxfev=100000)#
    
    ## Saving ## pd.DataFrame({'D':x,'dN/ntot':fN,'dM/Mtot':fM}).to_csv(newpath+'/'+date+'result_fit_granulos_cible.csv', sep = '\t',index=False)
    
    ##--------------------------------------------------------------------------------##    
    ## -*-*-* ACROSS fitting -*-*-*#
    ##--------------------------------------------------------------------------------##
    ## *** 2 modes fitting*** ##
    #poptM, pcovM = curve_fit(line, df_total_range['D'], yM,bounds=([0,90,1.2,0.007,147,0.1], [0.02,140,1.4,0.015,250,1.3]),maxfev=100000)#, p0=[N2,N3,Dpg2],maxfev=10000
    poptM, pcovM = curve_fit(line, df_total_range['D'], yM,bounds=([0,70,1.2,0.007,147,1.2], [0.02,140,1.4,0.015,250,1.4]),maxfev=100000)
    poptN, pcovN = curve_fit(line1, df_total_range['D'], yN,bounds=([0,70,0.2,0,100,0.5], [0.03,120,1.9,0.03,200,3]),maxfev=100000)#
    
    ## ***3 modes fitting*** ##    
    ## -*- Total fit -*- ##
    # poptM, pcovM = curve_fit(line, df_total_range['D'], yM,bounds=([0,110,1.2,0,160,1.1,0,400,1.6], [0.05,140,1.9,0.07,200,1.5,0.05,600,3]),maxfev=100000)#, p0=[N2,N3,Dpg2],maxfev=10000   
    # poptN, pcovN = curve_fit(line1, df_total_range['D'], yN,bounds=([0,70,0.2,0,100,0.5], [0.03,120,1.9,0.03,200,3]),maxfev=100000)#
    
    x=np.arange(0,1001,1)
    fN=line1(x, *poptN) 
    fM=line(x, *poptM) ##fmodel=line1(x, *poptm)
        
    
    
    ## -*- Fits of all the modes (3) that integrate the total fit -*- ##
    f1M=poptM[0]/(((2*3.14)**0.5)*np.log(poptM[2]))*np.exp(-(((np.log(x)-np.log(poptM[1]))**2)/(2*(np.log(poptM[2])**2))))
    f2M=poptM[3]/(((2*3.14)**0.5)*np.log(poptM[5]))*np.exp(-(((np.log(x)-np.log(poptM[4]))**2)/(2*(np.log(poptM[5])**2))))
    #f3M=poptM[6]/(((2*3.14)**0.5)*np.log(poptM[8]))*np.exp(-(((np.log(x)-np.log(poptM[7]))**2)/(2*(np.log(poptM[8])**2))))
    
    f1N=poptN[0]/(((2*3.14)**0.5)*np.log(poptN[2]))*np.exp(-(((np.log(x)-np.log(poptN[1]))**2)/(2*(np.log(poptN[2])**2))))
    f2N=poptN[3]/(((2*3.14)**0.5)*np.log(poptN[5]))*np.exp(-(((np.log(x)-np.log(poptN[4]))**2)/(2*(np.log(poptN[5])**2))))
    
    
    ### -----**----- Convert fN to mass to fit dM ------------------###
    
    #fM = (rho*m.pi*((x)**3)*fN)/6  ## Sarah eq
    
    #fM = ((fN*sig*3.1416*((x)**3))/6)/1000000*3 # excel_test2
    
    
    ##--------------------------------------------------------------------------------##
    ### *-*-* Here: it checks for every mode the representative mass & we retrive the correction faction (R_mass/nb) => the % of mass that it needs to be corrected to get the mass from 0-1000nm *-*-* ##
    
    R_mass=(np.nansum(fM[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])-np.nansum(yM.iloc[:-1]*[np.log10(df_total_range['D'][i+1])-np.log10(df_total_range['D'][i]) for i in range(len(df_total_range['D'])-1)]))/np.nansum(fM[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])
    
    R_nb=(np.nansum(fN[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])-np.nansum(yN.iloc[:-1]*[np.log10(df_total_range['D'][i+1])-np.log10(df_total_range['D'][i]) for i in range(len(df_total_range['D'])-1)]))/np.nansum(fN[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])  
         
    
    ## ** if 'fM' => fit & x => diameters of the fit, we have the total mass of the fit M: ** ##
    
    #M=np.nansum(fM[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])
    
    M1=np.nansum(f1M[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])
    M2=np.nansum(f2M[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])
    #M3=np.nansum(f3M[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])
    

    #### Checking the % of mass important for every moode: ####
    # labels = ['M1:110-140nm','M2:160-200nm']
    # values = [M1, M2]
    # fig, ax = plt.subplots()
    # ax.pie(values, autopct='%1.1f%%')#labels=labels,
    # plt.suptitle(list_flights[j])
    # plt.legend(labels,loc='upper left',fontsize=10)
    
    # nom_trace= dir_path+list_dates[j]+'/'+list_dates[j]+'RepMass_3modes.png'        
    # plt.savefig(nom_trace)#Exporte. 
    
    #--------------------------------------------------------------------------------##
    ### *-* Save the parameters of the fit *-*-* ####
    
    ## 3. enregistrement parametres fit ##
    
    # df=pd.DataFrame({'poptM':poptM,'poptN':np.concatenate([poptN,[np.nan,np.nan,np.nan]])},index=['a', 'b','c','a2','b2','c2','a3','b3','c3'])
    # f = open(dir_path+list_dates[j]+'/'+list_dates[j]+'params_fit_granulo_L1.csv', 'a')
    
    # f.write('# function mass : a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))+a3/(((2*3.14)**0.5)*np.log(c3))*np.exp(-(((np.log(x)-np.log(b3))**2)/(2*(np.log(c3)**2))))')
    # f.write('\n'+'# function nb : a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))')
    # f.write('\n'+'# fit from 0 to 1000nm ')
    # f.write('\n'+'# (C_m,reel=C_m,mes/(1-R_mass)) avec R_mass ='+str(round(R_mass,3)) )#retrieve the mass from the diameters (factor)
    # f.write('\n'+'# (C_n,reel=C_n,mes/(1-R_nb)) avec R_nb ='+str(round(R_nb,3)) )
    # f.write('\n'+'# avec M ='+str(round(M,5)) ) #average mass representative for the whole fit
    # f.write('\n'+'# avec M1 ='+str(round(M1,5)) ) #average mass representative for the first mode
    # f.write('\n'+'# avec M2 ='+str(round(M2,5)) ) #average mass representative for the second mode
    # f.write('\n'+'# avec M3 ='+str(round(M3,5)) ) #average mass representative for the third mode
    # f.write('\n')
    # f.close()
    
    # df.to_csv(save_path_dfs+'params_fit_granulo.csv',sep='\t',mode='a')
    
    ## 4. Enregistrement concentrations massiques et en nb fittées normalisées ##
    
    #d = {'D': x, 'dM/Mtot': fM, 'f1M': f1M,'f2M': f2M,'f3M': f3M, 'dN/Ntot': fN, 'f1N': f1N, 'f2N': f2N}
    d = {'D': x, 'dM/Mtot': fM, 'f1M': f1M,'f2M': f2M, 'dN/Ntot': fN, 'f1N': f1N, 'f2N': f2N}
    
    df_fitting = pd.DataFrame(data=d)
    df_fitting.to_csv(save_path_dfs+'result_fitting'+'_'+str(j)+'.csv', sep = '\t',index=False)
      
    
    #--------------------------------------------------------------------------------##
    
    #-*** Here you plot the figure of mass concentration and size distribution ***-##
    
    fig = plt.figure(figsize=(10,10))
    date_form = mdates.DateFormatter("%H:%M")  
    # ax=plt.subplot(211)
    # plt.suptitle('ACROSS '+df_resampled.TIME[0].strftime("%d/%m/%y"))# sans fonction de correctionPSL 150 nmSA à 90% avec correction
    # ax.plot(df_resampled['TIME'],df_resampled['C_mass'],label='C_mass (moyenne/min)',color='blue')
    # ax.xaxis.set_major_formatter(date_form)#dateformat
    # ax1=plt.gca().twinx()
    # ax1.plot(df_resampled['TIME'],df_resampled['C_nb'],label='C_nb /10s',color='red')
    # ax1.xaxis.set_major_formatter(date_form)#dateformat
    
    # ax.scatter(df_resampled.set_index('time').resample('10T').mean().index,df_resampled.set_index('time').resample('10T').mean()['C_mass'],label='C_mass (moyenne/min)',color='blue')
    # ax.xaxis.set_major_formatter(date_form)
    # ax1=plt.gca().twinx()
    # ax1.scatter(df_resampled.set_index('time').resample('10T').mean().index,df_resampled.set_index('time').resample('10T').mean()['C_nb'],label='C_nb /10s',color='red')
    # ax1.xaxis.set_major_formatter(date_form)
    # plt.xlabel('time')
    # ax.set_ylabel(' Mass Concentration (µg/m3)',color='blue',size=14)
    # ax1.set_ylabel(' Number Concentration (part/cm3)',color='red',size=14)
    # plt.legend()
    # plt.grid(True)  
    
    ax4=plt.subplot(211)
    #
    ax4.plot(df_total_range['D'],df_total_range['dM']/df_total_range['dM'].sum(), marker='o', linestyle='solid', linewidth=0.5, markersize=1 ,color='blue',label='dM averaged' )#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
    
    ax4.plot(x,fM,'r-',label='fit log test1')
    ax4.plot(x,f1M,'r--',label='mode 1')
    ax4.plot(x,f2M,'r--',label='mode 2')
    #ax4.plot(x,f3M,'r--',label='mode 3')
    
    
    #ax4.set_ylabel("dM/dlog(Dp)/Mtot (µg/$m^3$)",size=14)#,color='blue'
    ax4.set_ylabel("dM/dlog(Dp) (µg/$m^3$)",size=14)
    #ax4.set_xlim(xmin=30,xmax=1000)
    ax4.set_ylim(ymin=0,ymax=0.03)
    #ax4.set_ylim(ymax=np.max(df_total_range['dM']/df_total_range['dM'].sum()))
    plt.xlabel("D (nm)",size=14)
    plt.legend()
    plt.xscale('log')
    #plt.yscale('log')
    plt.grid(True)
    
    
    ax3=plt.subplot(212)
    #
    ax3.plot(df_total_range['D'],df_total_range['dN']/df_total_range['dN'].sum() , marker='o', linestyle='solid', linewidth=0.5, markersize=1 ,color='red',label='dN averaged' )#: '+'\n'+str([x for x in C_nb if str(x) != 'nan'])
    
    ax3.plot(x,fN,'b-',label='fit log')
    ax3.plot(x,f1N,'b--',label='mode 1')
    ax3.plot(x,f2N,'b--',label='mode 2')
    #
    plt.legend()#,color='green'
    plt.xscale('log')
    #plt.yscale('log')
    #ax3.set_xlim(xmin=20,xmax=700)
    #ax3.set_ylim(ymin=np.min(df_total_range['dN']/df_total_range['dN'].sum()))
    plt.xlabel("D (nm)",size=14)
    #ax3.set_ylabel("dN/dlog(Dp)/Ntot (part/$cm^3$)",size=14)#,color='red'
    ax3.set_ylabel("dN/dlog(Dp) (part/$cm^3$)",size=14)
    plt.grid(True) 
    plt.show() 
    
    ###     *- sauvegarde de la figure dans la bonne arborescence   ##
    nom_trace= save_path_dfs+'Size_distribution_2modes6'+'_'+str(j)+'.png'        
    plt.savefig(nom_trace)#Exporte. 
    
    #--------------------------------------------------------------------------------##
    
    ## *-*- Plot of all flights in one figure -*-* ###
    
    # ### -------- For mass concentration -----###
    # #axTot.plot(df_total_range['D'],df_total_range['dM']/df_total_range['dM'].sum(), marker='o', linestyle='solid', linewidth=0.5, markersize=1, color = colors[j])#, labels=labels[j])#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
    
    axTot.plot(x,fM,'-',label='fit log', color = colors[j])
    # # # axTot.plot(x,f1M,'--',label='mode 1')
    # # # axTot.plot(x,f2M,'--',label='mode 2')
    # # # ax4.plot(x,f3M,'--',label='mode 3')
    
    
    axTot.set_ylabel("dM/dlog(Dp)/Mtot (µg/$m^3$)",size=14)#,color='blue'
    #axTot.set_xlim(xmin=00,xmax=1000)
    axTot.set_ylim(ymin=0,ymax=0.03)
    # # #axTot.set_ylim(ymax=np.max(df_total_range['dM']/df_total_range['dM'].sum()))
    # # plt.xlabel("D (nm)",size=14)
    # # plt.legend()
    # # #plt.xscale('log')
    # # plt.grid(True)
    
    # ### ### -------- For number concentration -----###
    # #axTot.plot(df_total_range['D'],df_total_range['dM']/df_total_range['dM'].sum(), marker='o', linestyle='solid', linewidth=0.5, markersize=1, color = colors[j])#, labels=labels[j])#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
    
    # axTot2.plot(x,fN,'-',label='fit log', color = colors[j])
    # axTot2.set_ylabel("dN/dlog(Dp)/Ntot (µg/$m^3$)",size=14)