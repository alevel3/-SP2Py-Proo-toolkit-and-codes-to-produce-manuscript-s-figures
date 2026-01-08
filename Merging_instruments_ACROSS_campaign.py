#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 17 11:58:38 2024

@author: velazqueza
"""

### ### -------------- This code belongs to the most recient versions of the codes for ACROSS----------- ##
### Date of modification: 17/07/2024


### *-*- Objective: Merge the data to the SP2 datapoints in 1min (CO) and 10sec (Extinction, Scattering) -*-*###

###---------------------------------------* Importation of modules *--------------------------------------------------------###

import os
import glob
import pandas as pd
import netCDF4
import numpy as np
from datetime import date, datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import math as m

### -------------- Funciones utiles ----------------------- ###
###*-*- a. Modelo de regresion lineal simple -*-* ###
def affine_free(x,a,b):
    return a*x+b

def affine(x,a):
    return a*x


def avg_tmp_two_group_of_dfs(dfs_SMPS, dfs_AMS, tolerancia):
    resultados_AMS = []

    for df in dfs_SMPS:
        df_resultado = pd.DataFrame(columns=['TIME'] + list(dfs_AMS[0].columns.drop('TIME')))

        for i, row in df.iterrows():
            tmp_time = row['TIME']
            
            # DataFrame temporal para almacenar las coincidencias de todos los dfs_AMS
            coincidencias_totales = pd.DataFrame()

            for df1 in dfs_AMS:
                coincidencias = df1[(df1['TIME'] >= tmp_time - tolerancia) & (df1['TIME'] <= tmp_time + tolerancia)]
                
                if not coincidencias.empty:
                    coincidencias_totales = pd.concat([coincidencias_totales, coincidencias], ignore_index=True)
            
            if not coincidencias_totales.empty:
                # Promediar las columnas de coincidencias
                promedios = coincidencias_totales.mean()#.median()#
                # Añadir la columna 'TIME'
                promedios['TIME'] = tmp_time
            else:
                # Crear una serie de NaN con el tiempo correspondiente si no hay coincidencias
                promedios = pd.Series([np.nan] * len(df_resultado.columns), index=df_resultado.columns)
                
                promedios['TIME'] = tmp_time
            
            # Añadir el resultado al DataFrame de resultados
            df_resultado = df_resultado.append(promedios, ignore_index=True)
            
            for col in df_resultado.columns.drop('TIME'):
                df_resultado[col] = df_resultado[col].apply(lambda x: np.nan if pd.isna(x) else x)
            
            
        
        resultados_AMS.append(df_resultado)
    # # Convertir los resultados a DataFrame final si es necesario
    df_resultado_final = pd.concat(resultados_AMS, ignore_index=True)

    return resultados_AMS#df_resultado_final
###---------------------------------------* Importation of files with 1min avg (CO) *--------------------------------------------------------###

### ---- 1. Import SAFIR-TERMODYNAMICS for STP correction ---- ###
dir_path = '/home/velazqueza/ACROSS_spyder/SAFIR/TERMODYNAMICS/L2/'#before /home/velazqueza/ACROSS_spyder/SAFIR/TERMODYNAMICS/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
file_type='*.nc'
dir_files = sorted(glob.glob(dir_path+file_type))# dir_files.append(glob.glob(dir_path+file_type))

def lit_fichier_SAFIR_CORE_1mn(chemin_Safire_vol25,mois,jour):
    nc = netCDF4.Dataset(chemin_Safire_vol25)
    print(nc)
    df = pd.DataFrame()
    df['SECONDS'] = nc.variables['time'][:]
    df['LAT'] = nc.variables['LATITUDE'][:]
    df['LON'] = nc.variables['LONGITUDE'][:]
    df['ALT'] = nc.variables['ALTITUDE'][:]
    df['TIME'] = pd.to_datetime(df['SECONDS'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')# redondear los segundos
    
    df['T_CABIN'] = nc.variables['T_CABIN'][:]##celcius
    df['P_CABIN'] = nc.variables['P_CABIN'][:]##hPa
    
    df['T_amb'] = nc.variables['TEMP1'][:]##celcius
    df['P_amb'] = nc.variables['PRES'][:]##hPa / ej. 15 hPa = 15 × 100 Pa = 1500 Pa
    df['RH'] = nc.variables['RH1'][:]
    df['WS'] = nc.variables['WS'][:]
    df['WD'] = nc.variables['WD'][:]
    
    df.drop(columns=['SECONDS'],inplace=True)    
    #df.dropna(inplace=True)
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    
    # df.reset_index('TIME',inplace=True)
    return df

### F23-0, F24-1, F25-2, F26-3, F27-4 ###
f25_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[2],6,18)
f26_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[3],6,21)
f28_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[5],6,23)
f29_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[6],6,25)
f30_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[7],6,27)
f31_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[8],6,28)
f32_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[9],6,29)
f33_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[10],7,1)
f34_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[11],7,2)
f35_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[12],7,4)
f36_SAFIR = lit_fichier_SAFIR_CORE_1mn(dir_files[13],7,5)

#dfs_SAFIRE = [f25_SAFIR, f26_SAFIR, f28_SAFIR, f29_SAFIR, f30_SAFIR, f31_SAFIR, f32_SAFIR, f33_SAFIR, f34_SAFIR, f35_SAFIR, f36_SAFIR]

### ---- 2. Import PICARRO for CO ---- ###
dir_path = '/home/velazqueza/ACROSS_spyder/SAFIR/PICARRO/L2/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
file_type='*.nc'
dir_files = sorted(glob.glob(dir_path+file_type))# dir_files.append(glob.glob(dir_path+file_type))


def lit_fichier(chemin_CO_vol28,mois,jour):
    nc = netCDF4.Dataset(chemin_CO_vol28)
    print(nc)
    df = pd.DataFrame()
    df['SECONDS'] = nc.variables['time'][:]
    
    # df['LAT'] = nc.variables['LATITUDE'][:]
    # df['LON'] = nc.variables['LONGITUDE'][:]
    # df['ALT'] = nc.variables['ALTITUDE'][:]
    df['CO'] = nc.variables['CO'][:]
    df['CO2'] = nc.variables['CO2'][:]
    df['CH4'] = nc.variables['CH4'][:]
    
    df['TIME'] = pd.to_datetime(df['SECONDS'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s') 
    #df['TIME'] = df['TIME']+pd.Timedelta("2H") #mover la escala de tiempo +2hrs
    df.drop(columns=['SECONDS'],inplace=True)
    
    # df.set_index('TIME',inplace=True)
    
    # df.reset_index('TIME',inplace=True)
    return df
## dir_files[0]-F23, dir_files[1]-F24, dir_files[4]-F27 ##
f25_PICARRO = lit_fichier(dir_files[2],6,18)
f26_PICARRO = lit_fichier(dir_files[3],6,21)
f28_PICARRO = lit_fichier(dir_files[5],6,23)
f29_PICARRO = lit_fichier(dir_files[6],6,25)
f30_PICARRO = lit_fichier(dir_files[7],6,27)
f31_PICARRO = lit_fichier(dir_files[8],6,28)
f32_PICARRO = lit_fichier(dir_files[9],6,29)
f33_PICARRO = lit_fichier(dir_files[10],7,1)
f34_PICARRO = lit_fichier(dir_files[11],7,2)
f35_PICARRO = lit_fichier(dir_files[12],7,4)

#dfs_PICARRO = [f25_PICARRO, f26_PICARRO, f28_PICARRO , f29_PICARRO, f30_PICARRO, f31_PICARRO, f32_PICARRO, f33_PICARRO, f34_PICARRO, f35_PICARRO]

### ---- 3. Import SP2 for BC ---- ###

dir_path = '/home/velazqueza/ACROSS_spyder/SP2/nc_files_creation/NC_files_AERIS_updated/Updated_21032024/'
#'/home/velazqueza/ACROSS_spyder/SP2/nc_files_creation/NC_files_AERIS_updated/Updated_15092023/'
#dir_path = '/sx/home/velazqueza/ACROSS_AVG/SP2/Output/NC_files_AERIS/Updated_15092023/'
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
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    
    # df.reset_index('TIME',inplace=True)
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


### ---- 4. CAPS absorption at 630nm ---- ###
dir_path = '/home/velazqueza/ACROSS_spyder/CAPS/AOPs_630/'
file_type='*.nc'
dir_files = glob.glob(dir_path+file_type)# dir_files.append(glob.glob(dir_path+file_type))
dir_files = sorted(dir_files)

def lit_fichier_CAPS_630(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    
    df['Tmp'] = nc.variables['CAPS_630_time_(midpoint)'][:]
    df['TIME'] = pd.to_datetime(df['Tmp'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')# redondear los segundos
    
    df['EXT_R'] = nc.variables['CAPS_630_EXT'][:]
    df['SCAT_R'] = nc.variables['CAPS_630_SCA'][:]
    
    df.drop(columns=['Tmp'],inplace=True)
    
    df.loc[df['EXT_R'] <= 0, 'EXT_R'] = np.nan
    df.loc[df['SCAT_R'] <= 0, 'SCAT_R'] = np.nan
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    # df.reset_index('TIME',inplace=True)
    
    df['ABS_R'] =df['EXT_R']-df['SCAT_R']
    
    # df.loc[df['ABS_R'] <= 0, 'EXT_R'] = np.nan
    # df.loc[df['ABS_R'] <= 0, 'SCAT_R'] = np.nan
    df.loc[df['ABS_R'] <= 0, 'ABS_R'] = np.nan
    
    df['SSA_R'] = df['SCAT_R']/df['EXT_R']
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    # df.reset_index('TIME',inplace=True)
    
    return df
f25_CAPS_630 = lit_fichier_CAPS_630(dir_files[0],6,18)
f26_CAPS_630 = lit_fichier_CAPS_630(dir_files[1],6,21)
f28_CAPS_630 = lit_fichier_CAPS_630(dir_files[3],6,23)
f29_CAPS_630 = lit_fichier_CAPS_630(dir_files[4],6,25)
f30_CAPS_630 = lit_fichier_CAPS_630(dir_files[5],6,27)
f31_CAPS_630 = lit_fichier_CAPS_630(dir_files[6],6,28)
f32_CAPS_630 = lit_fichier_CAPS_630(dir_files[7],6,29)
f33_CAPS_630 = lit_fichier_CAPS_630(dir_files[8],7,1)
f34_CAPS_630 = lit_fichier_CAPS_630(dir_files[9],7,2)
f35_CAPS_630 = lit_fichier_CAPS_630(dir_files[10],7,4)
f36_CAPS_630 = lit_fichier_CAPS_630(dir_files[11],7,5)

#dfs_CAPS_630 = [f25_CAPS_630, f26_CAPS_630, f28_CAPS_630, f29_CAPS_630, f30_CAPS_630, f31_CAPS_630, f32_CAPS_630, f33_CAPS_630, f34_CAPS_630, f35_CAPS_630, f36_CAPS_630]

# filtered_df = f29_CAPS_630[f29_CAPS_630['ABS_R'] <= 0]
# scat1_values = filtered_df['EXT_R']
# scat2_values = filtered_df['SCAT_R']
# abs_values = filtered_df['ABS_R']

# plt.figure(figsize=(10, 6))

# # Graficar los valores
# # plt.plot(f29_CAPS_630['TIME'],f29_CAPS_630['ABS_R'],'*r')
# # plt.plot(filtered_df['TIME'],filtered_df['ABS_R'],'or')
# plt.plot(scat1_values, label='EXT_R', marker='o')
# plt.plot(scat2_values, label='SCAT_R', marker='s')
# plt.plot(abs_values, label='ABS_R', marker='d')

# # Añadir títulos y etiquetas
# plt.title('Valores de EXT, SCAT y ABS donde ABS = 0')
# plt.xlabel('Índice')
# plt.ylabel('Valor')

# # Añadir leyenda
# plt.legend()
# f35_CAPS_630.count()
# stop
### ---- 5. CAPS absorption at 450nm ---- ###
dir_path = '/home/velazqueza/ACROSS_spyder/CAPS/AOPs_450/'
file_type='*.nc'
dir_files = glob.glob(dir_path+file_type)# dir_files.append(glob.glob(dir_path+file_type))
dir_files = sorted(dir_files)

def lit_fichier_CAPS_450(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    
    df['Tmp'] = nc.variables['CAPS_450_time_(midpoint)'][:]
    df['TIME'] = pd.to_datetime(df['Tmp'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')# redondear los segundos
    
    df['EXT_B'] = nc.variables['CAPS_450_EXT'][:]
    df['SCAT_B'] = nc.variables['CAPS_450_SCA'][:]
    
    df.drop(columns=['Tmp'],inplace=True)
    
    df.loc[df['EXT_B'] <= 0, 'EXT_B'] = np.nan
    df.loc[df['SCAT_B'] <= 0, 'SCAT_B'] = np.nan
    
    df['ABS_B'] =df['EXT_B']-df['SCAT_B']
    
    # df.loc[df['ABS_B'] <= 0, 'EXT_B'] = np.nan # No abs
    # df.loc[df['ABS_B'] <= 0, 'SCAT_B'] = np.nan
    df.loc[df['ABS_B'] <= 0, 'ABS_B'] = np.nan
    
    df['SSA_B'] = df['SCAT_B']/df['EXT_B']
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    # df.reset_index('TIME',inplace=True)
    return df
f25_CAPS_450 = lit_fichier_CAPS_450(dir_files[0],6,18)
f26_CAPS_450 = lit_fichier_CAPS_450(dir_files[1],6,21)
f28_CAPS_450 = lit_fichier_CAPS_450(dir_files[3],6,23)
f29_CAPS_450 = lit_fichier_CAPS_450(dir_files[4],6,25)
f30_CAPS_450 = lit_fichier_CAPS_450(dir_files[5],6,27)
f31_CAPS_450 = lit_fichier_CAPS_450(dir_files[6],6,28)
f32_CAPS_450 = lit_fichier_CAPS_450(dir_files[7],6,29)
f33_CAPS_450 = lit_fichier_CAPS_450(dir_files[8],7,1)
f34_CAPS_450 = lit_fichier_CAPS_450(dir_files[9],7,2)
f35_CAPS_450 = lit_fichier_CAPS_450(dir_files[10],7,4)
f36_CAPS_450 = lit_fichier_CAPS_450(dir_files[11],7,5)

# dfs_CAPS_450 = [f25_CAPS_450, f26_CAPS_450, f28_CAPS_450, f29_CAPS_450, f30_CAPS_450, f31_CAPS_450, f32_CAPS_450, f33_CAPS_450, f34_CAPS_450, f35_CAPS_450, f36_CAPS_450]

##----------------- 6. SAFIR O3 & NOX ------------------ ####

dir_path = '/home/velazqueza/ACROSS_spyder/SAFIR/NOx_O3/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
list_flights = ['as220025','as220026','as220028','as220029','as220030','as220031','as220032','as220033','as220034','as220035','as220036']
dir_files_O3 = []
dir_files_NOx = []

for i in [0,1,2,3,4,5,6,7,8,9,10]:
    #print(list_flights[i],list_dates[i])
    file = glob.glob(dir_path+list_flights[i]+'/'+'ACROSS_ATR42_SAFIRE_CHEMISTRY_NOX_1HZ_'+list_dates[i]+'_'+list_flights[i]+'_'+'L1_V1.nc')
    file2 = glob.glob(dir_path+list_flights[i]+'/'+'ACROSS_ATR42_SAFIRE_CHEMISTRY_O3TEI49I_5SEC_'+list_dates[i]+'_'+list_flights[i]+'_'+'L1_V1.nc')
    if len(file) ==0:
        print('There is not data')
    if len(file2) ==0:
        print('There is not data')
    else:
        dir_files_NOx.append(glob.glob(dir_path+list_flights[i]+'/'+'ACROSS_ATR42_SAFIRE_CHEMISTRY_NOX_1HZ_'+list_dates[i]+'_'+list_flights[i]+'_'+'L1_V1.nc'))
        dir_files_O3.append(glob.glob(dir_path+list_flights[i]+'/'+'ACROSS_ATR42_SAFIRE_CHEMISTRY_O3TEI49I_5SEC_'+list_dates[i]+'_'+list_flights[i]+'_'+'L1_V1.nc'))
    
all_dfs_O3 = np.concatenate(dir_files_O3)
all_dfs_NOx = np.concatenate(dir_files_NOx)


def lit_fichier_NOx(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    df['SECONDS'] = nc.variables['time'][:]
    df['NO'] = nc.variables['NO_TEI42'][:]
    df['NO2'] = nc.variables['NO2_TELEDYNE'][:]
    df['TIME'] = pd.to_datetime(df['SECONDS'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s') 
    #df['TIME'] = df['TIME']+pd.Timedelta("2H") #mover la escala de tiempo +2hrs
    
    df.drop(columns=['SECONDS'],inplace=True)    
    
    df.loc[df['NO'] < 0, 'NO'] = np.nan
    df.loc[df['NO2'] < 0, 'NO2'] = np.nan
    
    df['NOx'] = df['NO']+df['NO2']
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    
    # df.reset_index('TIME',inplace=True)
    return df

def lit_fichier_O3(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    df['SECONDS'] = nc.variables['time'][:]
    df['O3'] = nc.variables['O3_TEI49i'][:]
    df['TIME'] = pd.to_datetime(df['SECONDS'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s') 
    #df['TIME'] = df['TIME']+pd.Timedelta("2H") #mover la escala de tiempo +2hrs
   
    df.drop(columns=['SECONDS'],inplace=True)
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    
    # df.reset_index('TIME',inplace=True)
    return df

f25_O3 = lit_fichier_O3(all_dfs_O3[0],6,18)
f26_O3 = lit_fichier_O3(all_dfs_O3[1],6,21)
f28_O3 = lit_fichier_O3(all_dfs_O3[2],6,23)
f29_O3 = lit_fichier_O3(all_dfs_O3[3],6,25)
f30_O3 = lit_fichier_O3(all_dfs_O3[4],6,27)
f31_O3 = lit_fichier_O3(all_dfs_O3[5],6,28)
f32_O3 = lit_fichier_O3(all_dfs_O3[6],6,29)
f33_O3 = lit_fichier_O3(all_dfs_O3[7],7,1)
f34_O3 = lit_fichier_O3(all_dfs_O3[8],7,2)
f35_O3 = lit_fichier_O3(all_dfs_O3[9],7,4)
f36_O3 = lit_fichier_O3(all_dfs_O3[10],7,5)

f26_NOx = lit_fichier_NOx(all_dfs_NOx[0],6,21)
f28_NOx = lit_fichier_NOx(all_dfs_NOx[1],6,23)
f29_NOx = lit_fichier_NOx(all_dfs_NOx[2],6,25)
f30_NOx = lit_fichier_NOx(all_dfs_NOx[3],6,27)
f31_NOx = lit_fichier_NOx(all_dfs_NOx[4],6,28)
f32_NOx = lit_fichier_NOx(all_dfs_NOx[5],6,29)
f33_NOx = lit_fichier_NOx(all_dfs_NOx[6],7,1)
f34_NOx = lit_fichier_NOx(all_dfs_NOx[7],7,2)
f35_NOx = lit_fichier_NOx(all_dfs_NOx[8],7,4)
f36_NOx = lit_fichier_NOx(all_dfs_NOx[9],7,5)

# dfs_O3 = [f25_O3, f26_O3, f28_O3, f29_O3, f30_O3, f31_O3, f32_O3, f33_O3, f34_O3, f35_O3, f36_O3]
# dfs_NOx = [f26_NOx, f28_NOx, f29_NOx, f30_NOx, f31_NOx, f32_NOx, f33_NOx, f34_NOx, f35_NOx, f36_NOx]

##----------------- 7. Organo-nitratres ------------------ ####

dir_path = '/home/velazqueza/ACROSS_spyder/Organo_nitrates/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704']#'20220616',
file_type='*.nc'
dir_files = sorted(glob.glob(dir_path+file_type))

def lit_fichier_ONs(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    df['TIME'] = nc.variables['Time'][:]
    df['TIME'] = pd.to_datetime(df['TIME'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')
    
    df['NO2'] = nc.variables['NO2'][:]
    df['ONs'] = nc.variables['ONs'][:]
    #df['TIME'] = df['TIME']+pd.Timedelta("2H") #mover la escala de tiempo +2hrs
    
    ## -9999999 convert to NaN
    df.loc[df['ONs'] <= 0, 'ONs'] = np.nan
    df.loc[df['NO2'] <= 0, 'NO2'] = np.nan
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('1T').mean() 
    
    # df.reset_index('TIME',inplace=True)
    return df

#f24_ONs = lit_fichier_ONs(dir_files[0],6,17)
f25_ONs = lit_fichier_ONs(dir_files[1],6,18)
f26_ONs = lit_fichier_ONs(dir_files[2],6,21)
#f27_ONs = lit_fichier_ONs(dir_files[3],6,22)
f28_ONs = lit_fichier_ONs(dir_files[4],6,23)
f29_ONs = lit_fichier_ONs(dir_files[5],6,25)
f30_ONs = lit_fichier_ONs(dir_files[6],6,27)
f31_ONs = lit_fichier_ONs(dir_files[7],6,28)
f32_ONs = lit_fichier_ONs(dir_files[8],6,29)
f33_ONs = lit_fichier_ONs(dir_files[9],7,1)
f34_ONs = lit_fichier_ONs(dir_files[10],7,2)
f35_ONs = lit_fichier_ONs(dir_files[11],7,4)

# dfs_ONs = [f25_ONs, f26_ONs, f28_ONs, f29_ONs, f30_ONs, f31_ONs, f32_ONs, f33_ONs, f34_ONs, f35_ONs]

# fig, ax1 = plt.subplots(figsize=(8, 8))
# ax1.plot(f34_ONs['TIME'], f34_ONs['ONs'],'.k')
# plt.ylim(0,3)

#stop
##----------------- 8. VOCs ------------------ ####

dir_path = '/home/velazqueza/ACROSS_spyder/PTRMS/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704']#'20220616',
file_type='*.nc'
dir_files = sorted(glob.glob(dir_path+file_type))


def lit_fichier_PTRMS(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    df['TIME'] = nc.variables['Time'][:]
    
    time_str=nc.variables['Time'].units.split("since")[1].strip()
    print(time_str)
    df['TIME'] = pd.to_datetime(df['TIME'],unit='s',origin=pd.Timestamp(time_str))#df['TIME'] = pd.to_datetime(df['TIME'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    
    df['TIME'] = df['TIME'].dt.floor('s')
    
    df['C8-aromatics'] = nc.variables['m107'][:]
    df['U_C8-aromatics'] = nc.variables['U (m107)'][:]
    
    df['C9-aromatics'] = nc.variables['m121'][:]
    df['U_C9-aromatics'] = nc.variables['U (m121)'][:]
    
    df['Sum_monoterpenes'] = nc.variables['m137'][:]
    df['U_Sum_monoterpenes'] = nc.variables['U (m137)'][:]
    
    df['Acetaldehyde'] = nc.variables['m45'][:]
    df['U_SAcetaldehyde'] = nc.variables['U (m45)'][:]
    
    df['Acetone'] = nc.variables['m59'][:]
    df['U_Acetone'] = nc.variables['U (m59)'][:]
    
    df['Isoprene'] = nc.variables['m69'][:]
    df['U_Isoprene'] = nc.variables['U (m69)'][:]
    
    df['Methyl_vinyl'] = nc.variables['m71'][:]
    df['U_Methyl_vinyl'] = nc.variables['U (m71)'][:]
    
    df['Methyl_Elthyl'] = nc.variables['m73'][:]
    df['U_Methyl_Elthyl'] = nc.variables['U (m73)'][:]
    
    df['Benzene'] = nc.variables['m79'][:]
    df['U_Benzene'] = nc.variables['U (m79)'][:]
    
    df['Toluene'] = nc.variables['m93'][:]
    df['U_Toluene'] = nc.variables['U (m93)'][:]
    
    
    #df['TIME'] = df['TIME']+pd.Timedelta("2H") #mover la escala de tiempo +2hrs
    
    df.set_index('TIME',inplace=True)
    #df=df.resample('1T').mean() 
    df.reset_index('TIME',inplace=True)
    
    df['VOCs'] = df[['Toluene','Benzene','Methyl_Elthyl','Methyl_vinyl','Isoprene','Acetone','Acetaldehyde','Sum_monoterpenes','C9-aromatics','C8-aromatics']].sum(axis=1)#df['Toluene']+df['Benzene']+df['Methyl_Elthyl']+df['Methyl_vinyl']+df['Isoprene']+df['Acetone']+df['Acetaldehyde']+df['Sum_monoterpenes']+df['C9-aromatics']+df['C8-aromatics']
    df['Biogenic_VOCs'] = df[['Isoprene','Methyl_Elthyl','Acetone','Sum_monoterpenes']].sum(axis=1) #df['Isoprene'] +df['Methyl_Elthyl'] +df['Acetone']+ df['Sum_monoterpenes']
    df['Antropogenic_VOCs'] = df[['Toluene','Benzene','Methyl_vinyl','Acetaldehyde','C9-aromatics','C8-aromatics']].sum(axis=1) #df['Toluene'] + df['Benzene'] +df['Methyl_vinyl']+ df['Acetaldehyde'] +df['C9-aromatics']+df['C8-aromatics']
    
    df.loc[df['VOCs'] <= 0, 'VOCs'] = np.nan
    df.loc[df['Biogenic_VOCs'] <= 0, 'Biogenic_VOCs'] = np.nan
    df.loc[df['Antropogenic_VOCs'] <= 0, 'Antropogenic_VOCs'] = np.nan
    
    return df

# f24_VOCs = lit_fichier_PTRMS(dir_files[0],6,17) ##->3min
f25_VOCs = lit_fichier_PTRMS(dir_files[1],6,18)##-->3min
f26_VOCs = lit_fichier_PTRMS(dir_files[2],6,21)##-->90s or 1.5min
#f27_VOCs = lit_fichier_PTRMS(dir_files[3],6,22)
f28_VOCs = lit_fichier_PTRMS(dir_files[4],6,23)
f29_VOCs = lit_fichier_PTRMS(dir_files[5],6,25)
f30_VOCs = lit_fichier_PTRMS(dir_files[6],6,27)
f31_VOCs = lit_fichier_PTRMS(dir_files[7],6,28)
f32_VOCs = lit_fichier_PTRMS(dir_files[8],6,29)
f33_VOCs = lit_fichier_PTRMS(dir_files[9],7,1)
f34_VOCs = lit_fichier_PTRMS(dir_files[10],7,2)
f35_VOCs = lit_fichier_PTRMS(dir_files[11],7,4)
f36_VOCs = lit_fichier_PTRMS(dir_files[12],7,5)



# dfs_VOCs = [f25_VOCs, f26_VOCs, f28_VOCs, f29_VOCs, f30_VOCs, f31_VOCs, f32_VOCs, f33_VOCs, f34_VOCs, f35_VOCs, f36_VOCs]

# VOCs_test = f25_VOCs[['Toluene','Benzene','Methyl_Elthyl','Methyl_vinyl','Isoprene','Acetone','Acetaldehyde','Sum_monoterpenes','C9-aromatics','C8-aromatics']]
# test2=VOCs_test.sum(axis=1)## skipna=False ->False to don't skip

# test3 = pd.DataFrame()
# test3['25'] = VOCs_test.quantile(0.25,axis=1)#axis=0-> means columns
# test3['75'] = VOCs_test.quantile(0.75,axis=1)

##----------------- 9. AMS ------------------ ####
# df_AMS=pd.read_csv('/home/velazqueza/ACROSS_spyder/AMS/F28_AMS_L0.csv', sep=',')
# df_AMS['TIME'] = pd.to_datetime(df_AMS['AMS_time'], unit='D', origin=pd.Timestamp('1899-12-30'))#pd.to_datetime(df_AMS['AMS_time'],unit='s',origin=pd.Timestamp(2022,int(6),int(23)))
list_dates = ['20220618','20220621','20220622','20220623','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
dir_path = '/home/velazqueza/ACROSS_spyder/AMS/'
file_type='*.nc'
dir_files = sorted(glob.glob(dir_path+file_type))

def lit_fichier_AMS(chemin):#,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    
    df['TIME'] = nc.variables['Time_AMS'][:]
    
    time_str=nc.variables['Time_AMS'].units.split("since")[1].strip()
    print(time_str)
    df['TIME'] = pd.to_datetime(df['TIME'],unit='s',origin=pd.Timestamp(time_str))  #df['TIME'] = pd.to_datetime(df['TIME'], unit='D', origin=pd.Timestamp('1899-12-30'))
    
    
    df['Org'] = nc.variables['Org_Con'][:]
    df['NO3'] = nc.variables['NO3_Con'][:]
    df['NH4'] = nc.variables['NH4_Con'][:]
    df['SO4'] = nc.variables['SO4_Con'][:]
    df['Chl'] = nc.variables['Chl_Con'][:]
    
    # df.set_index('TIME',inplace=True)
    # df=df.resample('20S').mean()
    # df.reset_index('TIME',inplace=True)
    
    return df

f25_AMS = lit_fichier_AMS(dir_files[0])#18/06
f26_AMS = lit_fichier_AMS(dir_files[1])#21/06
#f27_AMS = lit_fichier_AMS(dir_files[2])#22/06
f28_AMS = lit_fichier_AMS(dir_files[3])#23/06
f31_AMS = lit_fichier_AMS(dir_files[4])#28/07
f32_AMS = lit_fichier_AMS(dir_files[5])#29/07
f33_AMS = lit_fichier_AMS(dir_files[6])#01/07
f34_AMS = lit_fichier_AMS(dir_files[7])#02/07
f35_AMS = lit_fichier_AMS(dir_files[8])#04/07
f36_AMS = lit_fichier_AMS(dir_files[9])#05/07

# dfs_AMS = [f25_AMS, f26_AMS, f28_AMS, f31_AMS, f32_AMS, f33_AMS, f34_AMS, f35_AMS, f36_AMS]

##----------------- 10. SMPS ------------------ ####

dir_path = '/home/velazqueza/ACROSS_spyder/SMPS/data_smps/'
file_type='*.nc'
dir_files = sorted(glob.glob(dir_path+file_type))

def lit_fichier_SMPS(chemin_smps,mois,jour):#chemin_smps=nc_files
    nc = netCDF4.Dataset(chemin_smps)
    print(nc)
    df = pd.DataFrame()
    df['TIME'] = nc.variables['time'][:]
    df['TIME'] = pd.to_datetime(df['TIME'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))
    df['TIME'] = df['TIME'].dt.floor('s')
    # df['LON'] = nc.variables['longitude'][:]
    # df['LAT'] = nc.variables['latitude'][:]
    # df['ALT'] = nc.variables['altitude'][:]
    df['TOT_Num_conc'] = nc.variables['total_number_concentration'][:]
    
    df1 = pd.DataFrame(nc.variables['number_concentration'][:,:]).astype(float)
    Dp = ["10.9","11.3","11.8","12.2","12.6","13.1","13.6","14.1","14.6","15.1","15.7","16.3","16.8","17.5","18.1","18.8","19.5","20.2","20.9","21.7","22.5","23.3","24.1","25","25.9","26.9","27.9","28.9","30","31.1","32.2","33.4","34.6","35.9","37.2","38.5","40","41.4","42.9","44.5","46.1","47.8","49.6","51.4","53.3","55.2","57.3","59.4","61.5","63.8","66.1","68.5","71","73.7","76.4","79.1","82","85.1","88.2","91.4","94.7","98.2","101.8","105.5","109.4","113.4","117.6","121.9","126.3","131","135.8","140.7","145.9","151.2","156.8","162.5","168.5","174.7","181.1","187.7","194.6","201.7","209.1","216.7","224.7","232.9","241.4","250.3","259.5","269","278.8","289","299.6","310.6","322","333.8","346","358.7","371.8","385.4","399.5","414.2","429.4","445.1","461.4"]
    df1.columns = Dp
    df = pd.concat((df, df1), axis=1)
    
    ###**-*-*-*-*-*- Convert size distribution to mass concentration *-*-*-*-*-*-**##
    ####-------------- Alejandra -----------------###
    vol_part= []
    corr_bin = []
    
    for col in df.columns[2:107]:
        #print(col)
        
        diam = float(col)/1E7 # from nm to cm
        
        vol = df[col]*diam**3*m.pi/6
        vol_part.append(vol)## -> dV in cm3/cm3
        
        # Obtén el índice de la columna actual
        current_index = df.columns.get_loc(col)
        
        # Verifica si hay una siguiente columna
        if current_index + 1 < len(df.columns):
            next_col = df.columns[current_index + 1]
            #print(next_col)
            
            diam2=float(next_col)
            bins = np.log10((diam+diam2)/diam)
            
        else:
            print("No hay columna siguiente")
            
        #bins = np.log10(diam/diam)
        corr_bin.append(bins)
    
    vol_part = pd.DataFrame(vol_part).transpose()
    
    df['vol'] = np.nan
    df['PM'] = np.nan
    # Dp = [10.9,11.3,11.8,12.2,12.6,13.1,13.6,14.1,14.6,15.1,15.7,16.3,16.8,17.5,18.1,18.8,19.5,20.2,20.9,21.7,22.5,23.3,24.1,25,25.9,26.9,27.9,28.9,30,31.1,32.2,33.4,34.6,35.9,37.2,38.5,40,41.4,42.9,44.5,46.1,47.8,49.6,51.4,53.3,55.2,57.3,59.4,61.5,63.8,66.1,68.5,71,73.7,76.4,79.1,82,85.1,88.2,91.4,94.7,98.2,101.8,105.5,109.4,113.4,117.6,121.9,126.3,131,135.8,140.7,145.9,151.2,156.8,162.5,168.5,174.7,181.1,187.7,194.6,201.7,209.1,216.7,224.7,232.9,241.4,250.3,259.5,269,278.8,289,299.6,310.6,322,333.8,346,358.7,371.8,385.4,399.5,414.2,429.4,445.1,461.4]
    # Dp_cm = [x / 1E7 for x in Dp] ## nm to cm
    
    for i, row in df.iterrows():
        #print(i)
        vol_corr = corr_bin*vol_part.iloc[i]
        #vol_corr = vol_part.iloc[i]*Dp_cm ##-->> missing the dlogDp
        
        df['vol'][i] = vol_corr.sum()
        df['PM'][i] = df['vol'][i]*1.7*1E6 ## micrograms / cm3
        df['PM'][i] = df['PM'][i]*1E6 ## micrograms / m3
        
    #df['PM'] = df['PM']/10 ##-->missing somwhere
    return df

f25_SMPS = lit_fichier_SMPS(dir_files[0],6,18)
f26_SMPS = lit_fichier_SMPS(dir_files[1],6,21)
f28_SMPS = lit_fichier_SMPS(dir_files[2],6,23)
f29_SMPS = lit_fichier_SMPS(dir_files[3],6,25)
f30_SMPS = lit_fichier_SMPS(dir_files[4],6,27)
f31_SMPS = lit_fichier_SMPS(dir_files[5],6,28)
f32_SMPS = lit_fichier_SMPS(dir_files[6],6,29)
f33_SMPS = lit_fichier_SMPS(dir_files[7],7,1)
f34_SMPS = lit_fichier_SMPS(dir_files[8],7,2)
f35_SMPS = lit_fichier_SMPS(dir_files[9],7,4)
f36_SMPS = lit_fichier_SMPS(dir_files[10],7,5)

# dfs_SMPS = [f25_SMPS, f26_SMPS, f28_SMPS, f29_SMPS, f30_SMPS, f31_SMPS, f32_SMPS, f33_SMPS, f34_SMPS, f35_SMPS, f36_SMPS]

stop
###---------------------------------------* Merging *--------------------------------------------------------###

##-- Note: Depending on which analysis we are doing we use the df group of instrument ---##
##  Since we focus on the BC we resample SP2 in 1min to then avg the points whithin the times of SP2 ###
##    then we can use merge_asof to resample dfs with time stamps bigger such as PICARRO or PTRMS   ###

## Timestamp: 1sec ##
dfs_SAFIRE = [f25_SAFIR, f26_SAFIR, f28_SAFIR, f29_SAFIR, f30_SAFIR, f31_SAFIR, f32_SAFIR, f33_SAFIR, f34_SAFIR, f35_SAFIR, f36_SAFIR]
dfs_SP2 = [f25_SP2, f26_SP2, f28_SP2, f29_SP2, f30_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2, f36_SP2]
dfs_NOx = [f26_NOx, f28_NOx, f29_NOx, f30_NOx, f31_NOx, f32_NOx, f33_NOx, f34_NOx, f35_NOx, f36_NOx]
dfs_ONs = [f25_ONs, f26_ONs, f28_ONs, f29_ONs, f30_ONs, f31_ONs, f32_ONs, f33_ONs, f34_ONs, f35_ONs]

## Timestamp: 5sec ##
dfs_O3 = [f25_O3, f26_O3, f28_O3, f29_O3, f30_O3, f31_O3, f32_O3, f33_O3, f34_O3, f35_O3, f36_O3]

## Timestamp: 10sec ##
dfs_CAPS_630 = [f25_CAPS_630, f26_CAPS_630, f28_CAPS_630, f29_CAPS_630, f30_CAPS_630, f31_CAPS_630, f32_CAPS_630, f33_CAPS_630, f34_CAPS_630, f35_CAPS_630, f36_CAPS_630]
dfs_CAPS_450 = [f25_CAPS_450, f26_CAPS_450, f28_CAPS_450, f29_CAPS_450, f30_CAPS_450, f31_CAPS_450, f32_CAPS_450, f33_CAPS_450, f34_CAPS_450, f35_CAPS_450, f36_CAPS_450]

## Timestamp: 15 or 20 (F25, F26)sec ##
dfs_AMS = [f25_AMS, f26_AMS, f28_AMS, f31_AMS, f32_AMS, f33_AMS, f34_AMS, f35_AMS, f36_AMS]

## Timestamp: 1min ##
dfs_PICARRO = [f25_PICARRO, f26_PICARRO, f28_PICARRO , f29_PICARRO, f30_PICARRO, f31_PICARRO, f32_PICARRO, f33_PICARRO, f34_PICARRO, f35_PICARRO]

## Timestamp: 1.30 or 3 min (F24, F25) ##
dfs_VOCs = [f25_VOCs, f26_VOCs, f28_VOCs, f29_VOCs, f30_VOCs, f31_VOCs, f32_VOCs, f33_VOCs, f34_VOCs, f35_VOCs, f36_VOCs]

## Timestamp: 2min ##
dfs_SMPS = [f25_SMPS, f26_SMPS, f28_SMPS, f29_SMPS, f30_SMPS, f31_SMPS, f32_SMPS, f33_SMPS, f34_SMPS, f35_SMPS, f36_SMPS]


###----------------------------------- Applying my funciton ----------------------------------#####

tolerancia = pd.Timedelta(minutes=1)#--> SP2 avg in 1min

##  Optical properties ##
df_CAPS630_avg_SP2 = avg_tmp_two_group_of_dfs(dfs_SP2,dfs_CAPS_630, tolerancia)
df_CAPS450_avg_SP2 = avg_tmp_two_group_of_dfs(dfs_SP2,dfs_CAPS_450, tolerancia)

## Meteo ##
df_SAFIRE_avg_SP2 = avg_tmp_two_group_of_dfs(dfs_SP2,dfs_SAFIRE, tolerancia)

## PM speciation ##
df_AMS_avg_SP2 = avg_tmp_two_group_of_dfs([f25_SP2, f26_SP2, f28_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2, f36_SP2],dfs_AMS,tolerancia)

## Gas speciation ##
df_NOx_avg_SP2 = avg_tmp_two_group_of_dfs([f26_SP2, f28_SP2, f29_SP2, f30_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2, f36_SP2],dfs_NOx, tolerancia)
df_ONs_avg_SP2 = avg_tmp_two_group_of_dfs([f25_SP2, f26_SP2, f28_SP2, f29_SP2, f30_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2],dfs_ONs, tolerancia)
df_O3_avg_SP2 = avg_tmp_two_group_of_dfs(dfs_SP2, dfs_O3, tolerancia)

###----------------------------------- Applying merge_asof PICARRO ----------------------------------#####
dummy_25 = pd.merge_asof(f25_SP2,f25_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_26 = pd.merge_asof(f26_SP2,f26_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_28 = pd.merge_asof(f28_SP2,f28_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_29 = pd.merge_asof(f29_SP2,f29_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_30 = pd.merge_asof(f30_SP2,f30_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_31 = pd.merge_asof(f31_SP2,f31_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_32 = pd.merge_asof(f32_SP2,f32_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_33 = pd.merge_asof(f33_SP2,f33_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_34 = pd.merge_asof(f34_SP2,f34_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))
dummy_35 = pd.merge_asof(f35_SP2,f35_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))


###------------------------------Saving in one df per flight -----------------------------###
d25 = {'TIME': f25_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[0]['LAT'],'LON':df_SAFIRE_avg_SP2[0]['LON'], 'BC': f25_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[0]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[0]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[0]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[0]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[0]['WD'],'WS':df_SAFIRE_avg_SP2[0]['WS'],'Temp':df_SAFIRE_avg_SP2[0]['T_amb'], 'Press':df_SAFIRE_avg_SP2[0]['P_amb'], 'RH':df_SAFIRE_avg_SP2[0]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[0]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[0]['P_CABIN'],
     'Org': df_AMS_avg_SP2[0]['Org'], 'NO3': df_AMS_avg_SP2[0]['NO3'], 'NH4': df_AMS_avg_SP2[0]['NH4'], 'SO4': df_AMS_avg_SP2[0]['SO4'], 'Chl': df_AMS_avg_SP2[0]['Chl'],
     'ONs': df_ONs_avg_SP2[0]['ONs'],'NO2': df_ONs_avg_SP2[0]['NO2'],
     'O3': df_O3_avg_SP2[0]['O3'],
     'CO':dummy_25['CO'],'CO2':dummy_25['CO2'],'CH4':dummy_25['CH4']}
F25 = pd.DataFrame(data=d25)


d26 = {'TIME': f26_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[1]['LAT'],'LON':df_SAFIRE_avg_SP2[1]['LON'], 'BC': f26_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[1]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[1]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[1]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[1]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[1]['WD'],'WS':df_SAFIRE_avg_SP2[1]['WS'],'Temp':df_SAFIRE_avg_SP2[1]['T_amb'], 'Press':df_SAFIRE_avg_SP2[1]['P_amb'], 'RH':df_SAFIRE_avg_SP2[1]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[1]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[1]['P_CABIN'],
     'Org': df_AMS_avg_SP2[1]['Org'], 'NO3': df_AMS_avg_SP2[1]['NO3'], 'NH4': df_AMS_avg_SP2[1]['NH4'], 'SO4': df_AMS_avg_SP2[1]['SO4'], 'Chl': df_AMS_avg_SP2[1]['Chl'],
     'NO':df_NOx_avg_SP2[0]['NO'],'NO2_y':df_NOx_avg_SP2[0]['NO2'],
     'ONs': df_ONs_avg_SP2[1]['ONs'],'NO2': df_ONs_avg_SP2[1]['NO2'],
     'O3': df_O3_avg_SP2[1]['O3'],
     'CO':dummy_26['CO'],'CO2':dummy_26['CO2'],'CH4':dummy_26['CH4']}
F26 = pd.DataFrame(data=d26)


d28 = {'TIME': f28_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[2]['LAT'],'LON':df_SAFIRE_avg_SP2[2]['LON'], 'BC': f28_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[2]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[2]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[2]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[2]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[2]['WD'],'WS':df_SAFIRE_avg_SP2[2]['WS'],'Temp':df_SAFIRE_avg_SP2[2]['T_amb'], 'Press':df_SAFIRE_avg_SP2[2]['P_amb'], 'RH':df_SAFIRE_avg_SP2[2]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[2]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[2]['P_CABIN'],
     'Org': df_AMS_avg_SP2[2]['Org'], 'NO3': df_AMS_avg_SP2[2]['NO3'], 'NH4': df_AMS_avg_SP2[2]['NH4'], 'SO4': df_AMS_avg_SP2[2]['SO4'], 'Chl': df_AMS_avg_SP2[2]['Chl'],
     'NO':df_NOx_avg_SP2[1]['NO'],'NO2_y':df_NOx_avg_SP2[1]['NO2'],
     'ONs': df_ONs_avg_SP2[2]['ONs'],'NO2': df_ONs_avg_SP2[2]['NO2'],
     'O3': df_O3_avg_SP2[2]['O3'],
     'CO':dummy_28['CO'],'CO2':dummy_28['CO2'],'CH4':dummy_28['CH4']}
F28 = pd.DataFrame(data=d28)


d29 = {'TIME': f29_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[3]['LAT'],'LON':df_SAFIRE_avg_SP2[3]['LON'], 'BC': f29_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[3]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[3]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[3]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[3]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[3]['WD'],'WS':df_SAFIRE_avg_SP2[3]['WS'],'Temp':df_SAFIRE_avg_SP2[3]['T_amb'], 'Press':df_SAFIRE_avg_SP2[3]['P_amb'], 'RH':df_SAFIRE_avg_SP2[3]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[3]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[3]['P_CABIN'],
     'NO':df_NOx_avg_SP2[2]['NO'],'NO2_y':df_NOx_avg_SP2[2]['NO2'],
     'ONs': df_ONs_avg_SP2[3]['ONs'],'NO2': df_ONs_avg_SP2[3]['NO2'],
     'O3': df_O3_avg_SP2[3]['O3'],
     'CO':dummy_29['CO'],'CO2':dummy_29['CO2'],'CH4':dummy_29['CH4']}
F29 = pd.DataFrame(data=d29)


d30 = {'TIME': f30_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[4]['LAT'],'LON':df_SAFIRE_avg_SP2[4]['LON'], 'BC': f30_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[4]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[4]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[4]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[4]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[4]['WD'],'WS':df_SAFIRE_avg_SP2[4]['WS'],'Temp':df_SAFIRE_avg_SP2[4]['T_amb'], 'Press':df_SAFIRE_avg_SP2[4]['P_amb'], 'RH':df_SAFIRE_avg_SP2[4]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[4]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[4]['P_CABIN'],
     'NO':df_NOx_avg_SP2[3]['NO'],'NO2_y':df_NOx_avg_SP2[3]['NO2'],
     'ONs': df_ONs_avg_SP2[4]['ONs'],'NO2': df_ONs_avg_SP2[4]['NO2'],
     'O3': df_O3_avg_SP2[4]['O3'],
     'CO':dummy_30['CO'],'CO2':dummy_30['CO2'],'CH4':dummy_30['CH4']}
F30 = pd.DataFrame(data=d30)


d31 = {'TIME': f31_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[5]['LAT'],'LON':df_SAFIRE_avg_SP2[5]['LON'], 'BC': f31_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[5]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[5]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[5]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[5]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[5]['WD'],'WS':df_SAFIRE_avg_SP2[5]['WS'],'Temp':df_SAFIRE_avg_SP2[5]['T_amb'], 'Press':df_SAFIRE_avg_SP2[5]['P_amb'], 'RH':df_SAFIRE_avg_SP2[5]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[5]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[5]['P_CABIN'],
     'Org': df_AMS_avg_SP2[3]['Org'], 'NO3': df_AMS_avg_SP2[3]['NO3'], 'NH4': df_AMS_avg_SP2[3]['NH4'], 'SO4': df_AMS_avg_SP2[3]['SO4'], 'Chl': df_AMS_avg_SP2[3]['Chl'],
     'NO':df_NOx_avg_SP2[4]['NO'],'NO2_y':df_NOx_avg_SP2[4]['NO2'],
     'ONs': df_ONs_avg_SP2[5]['ONs'],'NO2': df_ONs_avg_SP2[5]['NO2'],
     'O3': df_O3_avg_SP2[5]['O3'],
     'CO':dummy_31['CO'],'CO2':dummy_31['CO2'],'CH4':dummy_31['CH4']}
F31 = pd.DataFrame(data=d31)


d32 = {'TIME': f32_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[6]['LAT'],'LON':df_SAFIRE_avg_SP2[6]['LON'], 'BC': f32_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[6]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[6]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[6]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[6]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[6]['WD'],'WS':df_SAFIRE_avg_SP2[6]['WS'],'Temp':df_SAFIRE_avg_SP2[6]['T_amb'], 'Press':df_SAFIRE_avg_SP2[6]['P_amb'], 'RH':df_SAFIRE_avg_SP2[6]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[6]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[6]['P_CABIN'],
     'Org': df_AMS_avg_SP2[4]['Org'], 'NO3': df_AMS_avg_SP2[4]['NO3'], 'NH4': df_AMS_avg_SP2[4]['NH4'], 'SO4': df_AMS_avg_SP2[4]['SO4'], 'Chl': df_AMS_avg_SP2[4]['Chl'],
     'NO':df_NOx_avg_SP2[5]['NO'],'NO2_y':df_NOx_avg_SP2[5]['NO2'],
     'ONs': df_ONs_avg_SP2[6]['ONs'],'NO2': df_ONs_avg_SP2[6]['NO2'],
     'O3': df_O3_avg_SP2[6]['O3'],
     'CO':dummy_32['CO'],'CO2':dummy_32['CO2'],'CH4':dummy_32['CH4']}
F32 = pd.DataFrame(data=d32)


d33 = {'TIME': f33_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[7]['LAT'],'LON':df_SAFIRE_avg_SP2[7]['LON'], 'BC': f33_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[7]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[7]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[7]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[7]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[7]['WD'],'WS':df_SAFIRE_avg_SP2[7]['WS'],'Temp':df_SAFIRE_avg_SP2[7]['T_amb'], 'Press':df_SAFIRE_avg_SP2[7]['P_amb'], 'RH':df_SAFIRE_avg_SP2[7]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[7]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[7]['P_CABIN'],
     'Org': df_AMS_avg_SP2[5]['Org'], 'NO3': df_AMS_avg_SP2[5]['NO3'], 'NH4': df_AMS_avg_SP2[5]['NH4'], 'SO4': df_AMS_avg_SP2[5]['SO4'], 'Chl': df_AMS_avg_SP2[5]['Chl'],
     'NO':df_NOx_avg_SP2[6]['NO'],'NO2_y':df_NOx_avg_SP2[6]['NO2'],
     'ONs': df_ONs_avg_SP2[7]['ONs'],'NO2': df_ONs_avg_SP2[7]['NO2'],
     'O3': df_O3_avg_SP2[7]['O3'],
     'CO':dummy_33['CO'],'CO2':dummy_33['CO2'],'CH4':dummy_33['CH4']}
F33 = pd.DataFrame(data=d33)


d34 = {'TIME': f34_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[8]['LAT'],'LON':df_SAFIRE_avg_SP2[8]['LON'], 'BC': f34_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[8]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[8]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[8]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[8]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[8]['WD'],'WS':df_SAFIRE_avg_SP2[8]['WS'],'Temp':df_SAFIRE_avg_SP2[8]['T_amb'], 'Press':df_SAFIRE_avg_SP2[8]['P_amb'], 'RH':df_SAFIRE_avg_SP2[8]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[8]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[8]['P_CABIN'],
     'Org': df_AMS_avg_SP2[6]['Org'], 'NO3': df_AMS_avg_SP2[6]['NO3'], 'NH4': df_AMS_avg_SP2[6]['NH4'], 'SO4': df_AMS_avg_SP2[6]['SO4'], 'Chl': df_AMS_avg_SP2[6]['Chl'],
     'NO':df_NOx_avg_SP2[7]['NO'],'NO2_y':df_NOx_avg_SP2[7]['NO2'],
     'ONs': df_ONs_avg_SP2[8]['ONs'],'NO2': df_ONs_avg_SP2[8]['NO2'],
     'O3': df_O3_avg_SP2[8]['O3'],
     'CO':dummy_34['CO'],'CO2':dummy_34['CO2'],'CH4':dummy_34['CH4']}
F34 = pd.DataFrame(data=d34)


d35 = {'TIME': f35_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[9]['LAT'],'LON':df_SAFIRE_avg_SP2[9]['LON'], 'BC': f35_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[9]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[9]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[9]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[9]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[9]['WD'],'WS':df_SAFIRE_avg_SP2[9]['WS'],'Temp':df_SAFIRE_avg_SP2[9]['T_amb'], 'Press':df_SAFIRE_avg_SP2[9]['P_amb'], 'RH':df_SAFIRE_avg_SP2[9]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[9]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[9]['P_CABIN'],
     'Org': df_AMS_avg_SP2[7]['Org'], 'NO3': df_AMS_avg_SP2[7]['NO3'], 'NH4': df_AMS_avg_SP2[7]['NH4'], 'SO4': df_AMS_avg_SP2[7]['SO4'], 'Chl': df_AMS_avg_SP2[7]['Chl'],
     'NO':df_NOx_avg_SP2[8]['NO'],'NO2_y':df_NOx_avg_SP2[8]['NO2'],
     'ONs': df_ONs_avg_SP2[9]['ONs'],'NO2': df_ONs_avg_SP2[9]['NO2'],
     'O3': df_O3_avg_SP2[9]['O3'],
     'CO':dummy_35['CO'],'CO2':dummy_35['CO2'],'CH4':dummy_35['CH4']}
F35 = pd.DataFrame(data=d35)


d36 = {'TIME': f36_SP2['TIME'],'LAT':df_SAFIRE_avg_SP2[10]['LAT'],'LON':df_SAFIRE_avg_SP2[10]['LON'], 'BC': f36_SP2['BC'], 'SCAT_R': df_CAPS630_avg_SP2[10]['SCAT_R'], 'EXT_R': df_CAPS630_avg_SP2[10]['EXT_R'],
     'SCAT_B': df_CAPS450_avg_SP2[10]['SCAT_B'], 'EXT_B': df_CAPS450_avg_SP2[10]['EXT_B'],
     'WD':df_SAFIRE_avg_SP2[10]['WD'],'WS':df_SAFIRE_avg_SP2[10]['WS'],'Temp':df_SAFIRE_avg_SP2[10]['T_amb'], 'Press':df_SAFIRE_avg_SP2[10]['P_amb'], 'RH':df_SAFIRE_avg_SP2[10]['RH'], 'T_CABIN':df_SAFIRE_avg_SP2[10]['T_CABIN'], 'P_CABIN':df_SAFIRE_avg_SP2[10]['P_CABIN'],
     'Org': df_AMS_avg_SP2[8]['Org'], 'NO3': df_AMS_avg_SP2[8]['NO3'], 'NH4': df_AMS_avg_SP2[8]['NH4'], 'SO4': df_AMS_avg_SP2[8]['SO4'], 'Chl': df_AMS_avg_SP2[8]['Chl'],
     'NO':df_NOx_avg_SP2[9]['NO'],'NO2_y':df_NOx_avg_SP2[9]['NO2'],
     'O3': df_O3_avg_SP2[10]['O3']}
F36 = pd.DataFrame(data=d36)

###---------------------------------------* STP correction for BC *--------------------------------------------------------###

###*-*- b. Conversion a condiciones estandar de T and P -*-* ###
def convert_concentration_to_ref_temp_pres(concentration_ambient, ambient_temp_K, ambient_pressure_Pa, ref_temp_K, ref_pressure_Pa):
    concentration_ref = (concentration_ambient * ref_pressure_Pa / ambient_pressure_Pa) * (ambient_temp_K / ref_temp_K)
    return concentration_ref

# def celsius_to_kelvin(celsius):
#     kelvin = celsius + 273.15
#     return kelvin

ref_temp_K = 273.15#°C 293.15 is Temperatura de referecia for 20°C #273.15 is Temperatura de referencia en Kelvin for 0°C
ref_pressure_Pa = 1013.25#hPa #100000  # Presión de referencia en Pascales (100 kPa)

F25['BC_STP'] = convert_concentration_to_ref_temp_pres(F25['BC'],F25['T_CABIN']+ 273.15, F25['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F26['BC_STP'] = convert_concentration_to_ref_temp_pres(F26['BC'],F26['T_CABIN']+ 273.15, F26['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F28['BC_STP'] = convert_concentration_to_ref_temp_pres(F28['BC'],F28['T_CABIN']+ 273.15, F28['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F29['BC_STP'] = convert_concentration_to_ref_temp_pres(F29['BC'],F29['T_CABIN']+ 273.15, F29['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F30['BC_STP'] = convert_concentration_to_ref_temp_pres(F30['BC'],F30['T_CABIN']+ 273.15, F30['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F31['BC_STP'] = convert_concentration_to_ref_temp_pres(F31['BC'],F31['T_CABIN']+ 273.15, F31['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F32['BC_STP'] = convert_concentration_to_ref_temp_pres(F32['BC'],F32['T_CABIN']+ 273.15, F32['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F33['BC_STP'] = convert_concentration_to_ref_temp_pres(F33['BC'],F33['T_CABIN']+ 273.15, F33['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F34['BC_STP'] = convert_concentration_to_ref_temp_pres(F34['BC'],F34['T_CABIN']+ 273.15, F34['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F35['BC_STP'] = convert_concentration_to_ref_temp_pres(F35['BC'],F35['T_CABIN']+ 273.15, F35['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F36['BC_STP'] = convert_concentration_to_ref_temp_pres(F36['BC'],F36['T_CABIN']+ 273.15, F36['P_CABIN'], ref_temp_K, ref_pressure_Pa)

F25['CO'] = convert_concentration_to_ref_temp_pres(F25['CO'],F25['T_CABIN']+ 273.15, F25['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F26['CO'] = convert_concentration_to_ref_temp_pres(F26['CO'],F26['T_CABIN']+ 273.15, F26['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F28['CO'] = convert_concentration_to_ref_temp_pres(F28['CO'],F28['T_CABIN']+ 273.15, F28['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F29['CO'] = convert_concentration_to_ref_temp_pres(F29['CO'],F29['T_CABIN']+ 273.15, F29['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F30['CO'] = convert_concentration_to_ref_temp_pres(F30['CO'],F30['T_CABIN']+ 273.15, F30['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F31['CO'] = convert_concentration_to_ref_temp_pres(F31['CO'],F31['T_CABIN']+ 273.15, F31['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F32['CO'] = convert_concentration_to_ref_temp_pres(F32['CO'],F32['T_CABIN']+ 273.15, F32['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F33['CO'] = convert_concentration_to_ref_temp_pres(F33['CO'],F33['T_CABIN']+ 273.15, F33['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F34['CO'] = convert_concentration_to_ref_temp_pres(F34['CO'],F34['T_CABIN']+ 273.15, F34['P_CABIN'], ref_temp_K, ref_pressure_Pa)
F35['CO'] = convert_concentration_to_ref_temp_pres(F35['CO'],F35['T_CABIN']+ 273.15, F35['P_CABIN'], ref_temp_K, ref_pressure_Pa)



###---- Saving-----###
F25.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F25_merged_1min.csv', index=False)
F26.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F26_merged_1min.csv', index=False)
F28.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F28_merged_1min.csv', index=False)
F29.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F29_merged_1min.csv', index=False)
F30.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F30_merged_1min.csv', index=False)
F31.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F31_merged_1min.csv', index=False)
F32.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F32_merged_1min.csv', index=False)
F33.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F33_merged_1min.csv', index=False)
F34.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F34_merged_1min.csv', index=False)
F35.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F35_merged_1min.csv', index=False)
F36.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Merged_dfs_1min_new_function_31072024/F36_merged_1min.csv', index=False)


stop
###--------------------------------------------------------------------------------------------------#####

###------ Example with AMS(seconds) and SMPS(minutes)------###

# tolerancia = pd.Timedelta(seconds=10) #--> too noisy
# df_SP2_avg_CAPS = avg_tmp_two_group_of_dfs(dfs_CAPS_630,dfs_SP2,tolerancia)

# tolerancia = pd.Timedelta(minutes=2.5)
# df_AMS_avg_SMPS =  avg_tmp_two_group_of_dfs([f25_SMPS, f26_SMPS, f28_SMPS, f31_SMPS, f32_SMPS, f33_SMPS, f34_SMPS, f35_SMPS, f36_SMPS], dfs_AMS, tolerancia)

# tolerancia = pd.Timedelta(minutes=1)#--> not bad but weird jumps
# df_SP2_avg_PICARRO = avg_tmp_two_group_of_dfs(dfs_PICARRO,[f25_SP2, f26_SP2, f28_SP2, f29_SP2, f30_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2], tolerancia)

# tolerancia = pd.Timedelta(minutes=1)
# df_CAPS_avg_PICARRO = avg_tmp_two_group_of_dfs(dfs_PICARRO,[f25_CAPS_630, f26_CAPS_630, f28_CAPS_630, f29_CAPS_630, f30_CAPS_630, f31_CAPS_630, f32_CAPS_630, f33_CAPS_630, f34_CAPS_630, f35_CAPS_630], tolerancia)

# tolerancia = pd.Timedelta(minutes=1)
# df_AMS_avg_PICARRO = avg_tmp_two_group_of_dfs([f25_PICARRO, f26_PICARRO, f28_PICARRO , f31_PICARRO, f32_PICARRO, f33_PICARRO, f34_PICARRO, f35_PICARRO],[f25_AMS, f26_AMS, f28_AMS, f31_AMS, f32_AMS, f33_AMS, f34_AMS, f35_AMS], tolerancia)

#PM1_f28 = df_AMS_avg_PICARRO['Org'][401:599]+df_SP2_avg_PICARRO['BC'][401:599]+df_AMS_avg_PICARRO['NH4'][401:599]+df_AMS_avg_PICARRO['NO3'][401:599]+df_AMS_avg_PICARRO['SO4'][401:599]+df_AMS_avg_PICARRO['Chl'][401:599]

# fig, ax1 = plt.subplots(figsize=(6,4))
# ax1.plot(df_CAPS_avg_PICARRO['TIME'][401:599],df_CAPS_avg_PICARRO['ABS_R'][401:599],'.-r')
# ax2 = ax1.twinx()
# ax2.plot(df_SP2_avg_PICARRO['TIME'][401:599],df_SP2_avg_PICARRO['BC'][401:599],'.-k')
# ax3 = ax1.twinx()
# ax3.plot(f28_PICARRO['TIME'],f28_PICARRO['CO'],'.-m')
# ax4 = ax1.twinx()
#ax4.plot(df_AMS_avg_PICARRO['TIME'][401:599],df_AMS_avg_PICARRO['Org'][401:599],'.-g')
#ax4.plot(df_AMS_avg_PICARRO['TIME'][401:599],PM1_f28,'.-g')


tolerancia = pd.Timedelta(minutes=1)#
df_CAPS_avg_SP2 = avg_tmp_two_group_of_dfs(dfs_SP2,dfs_CAPS_630, tolerancia)
df_AMS_avg_SP2 = avg_tmp_two_group_of_dfs([f25_SP2, f26_SP2, f28_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2],[f25_AMS, f26_AMS, f28_AMS, f31_AMS, f32_AMS, f33_AMS, f34_AMS, f35_AMS],tolerancia)

# tolerancia = pd.Timedelta(minutes=1)#
# df_PICARRO_avg_SP2 = avg_tmp_two_group_of_dfs([f25_SP2, f26_SP2, f28_SP2, f29_SP2, f30_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2],dfs_PICARRO, tolerancia)
F28 = pd.merge_asof(f28_SP2,f28_PICARRO, on = 'TIME',tolerance=pd.Timedelta("1T"))

test = pd.merge_asof(f28_SP2,f28_AMS, on = 'TIME',tolerance=pd.Timedelta("1T"))

fig, ax1 = plt.subplots(figsize=(6,4))
ax1.plot(df_CAPS_avg_SP2['TIME'][253:388],df_CAPS_avg_SP2['ABS_R'][253:388],'.-r')
ax2 = ax1.twinx()
ax2.plot(f28_SP2['TIME'],f28_SP2['BC'],'.-k')
ax3 = ax1.twinx()
#ax3.plot(df_PICARRO_avg_SP2['TIME'][253:388],df_PICARRO_avg_SP2['CO'][253:388],'.-m')
ax3.plot(F28['TIME'],F28['CO'],'.-m')
ax4 = ax1.twinx()
ax4.plot(df_AMS_avg_SP2['TIME'][253:388],df_AMS_avg_SP2['Org'][253:388],'.-g')

#tolerancia = pd.Timedelta(minutes=2.5)
# tolerancia = pd.Timedelta(seconds=1)

# dfs_SMPS = [f25_SMPS, f26_SMPS, f28_SMPS, f31_SMPS, f32_SMPS, f33_SMPS, f34_SMPS, f35_SMPS, f36_SMPS] #f29_SMPS, f30_SMPS, f31_SMPS
# dfs_AMS = [f25_AMS, f26_AMS, f28_AMS, f31_AMS, f32_AMS, f33_AMS, f34_AMS, f35_AMS, f36_AMS]
# dfs_SP2 = [f25_SP2, f26_SP2, f28_SP2, f31_SP2, f32_SP2, f33_SP2, f34_SP2, f35_SP2, f36_SP2]
