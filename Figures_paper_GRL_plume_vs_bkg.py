# %% ##-------------------------- Import modules, dfs,and calcule of dist  --------------------------####
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 12 12:59:23 2025

@author: velazqueza
"""

## *-*-* Importation of modules *-*-* ##
import math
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
import datetime as dt
from matplotlib.pyplot import cm
from matplotlib.lines import Line2D
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline
from matplotlib.ticker import FormatStrFormatter
from datetime import timedelta

from scipy.stats import linregress
from scipy.stats import gaussian_kde
from scipy import stats
from scipy.optimize import curve_fit
from scipy.stats import ttest_ind, f_oneway
from sklearn.linear_model import LinearRegression
from scipy.stats import t

from sklearn.cluster import KMeans##-->scikit-learn
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances_argmin

from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn import datasets, linear_model, metrics

import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor


# def line(x, a, b,c,a2,b2,c2):
#     return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))
# def line1(x, a, b,c,a2,b2,c2):
#     return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))
###*-*- a. Modelo de regresion lineal simple -*-* ###
def affine_free(x,a,b):
    return a*x+b

def affine(x,a):
    return a*x

def func_expo(x, a, b, c):
    return a * np.exp(-b * x) + c

###*-*- b. Conversion a condiciones estandar de T and P -*-* ###
def convert_concentration_to_ref_temp_pres(concentration_ambient, ambient_temp_K, ambient_pressure_Pa, ref_temp_K, ref_pressure_Pa):
    concentration_ref = (concentration_ambient * ref_pressure_Pa / ambient_pressure_Pa) * (ambient_temp_K / ref_temp_K)
    return concentration_ref

# def celsius_to_kelvin(celsius):
#     kelvin = celsius + 273.15
#     return kelvin

ref_temp_K = 273.15#°C 293.15 is Temperatura de referecia for 20°C #273.15 is Temperatura de referencia en Kelvin for 0°C
ref_pressure_Pa = 1013.25#hPa #100000  # Presión de referencia en Pascales (100 kPa)

def line(x, a, b,c,a2,b2,c2,a3,b3,c3):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))+a3/(((2*3.14)**0.5)*np.log(c3))*np.exp(-(((np.log(x)-np.log(b3))**2)/(2*(np.log(c3)**2))))
def line1(x, a, b,c,a2,b2,c2):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))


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

def combine_dfs_with_tolerance(dfs_SMPS, dfs_AMS, tolerancia):
    resultados_combinados = []

    for df_SMPS in dfs_SMPS:
        # Crear DataFrame para almacenar resultados combinados
        df_resultado = pd.DataFrame(columns=['TIME'] + 
                                    list(dfs_SMPS[0].columns.drop('TIME')) + 
                                    list(dfs_AMS[0].columns.drop('TIME')))

        for i, row_SMPS in df_SMPS.iterrows():
            tmp_time = row_SMPS['TIME']

            # DataFrame temporal para almacenar las coincidencias en AMS
            coincidencias_totales_AMS = pd.DataFrame()

            for df_AMS in dfs_AMS:
                coincidencias_AMS = df_AMS[(df_AMS['TIME'] >= tmp_time - tolerancia) & 
                                           (df_AMS['TIME'] <= tmp_time + tolerancia)]
                if not coincidencias_AMS.empty:
                    coincidencias_totales_AMS = pd.concat([coincidencias_totales_AMS, coincidencias_AMS], 
                                                          ignore_index=True)

            if not coincidencias_totales_AMS.empty:
                # Promediar las columnas de AMS coincidentes
                promedios_AMS = coincidencias_totales_AMS.mean()
                # Añadir la columna 'TIME' desde SMPS
                promedios_AMS['TIME'] = tmp_time
            else:
                # Crear una serie de NaN para AMS si no hay coincidencias
                promedios_AMS = pd.Series([np.nan] * len(dfs_AMS[0].columns), 
                                          index=dfs_AMS[0].columns)
                promedios_AMS['TIME'] = tmp_time

            # Combinar la fila de SMPS y las columnas promediadas de AMS
            fila_combinada = {**row_SMPS.to_dict(), 
                              **promedios_AMS.drop('TIME').to_dict()}
            df_resultado = df_resultado.append(fila_combinada, ignore_index=True)

        resultados_combinados.append(df_resultado)

    return resultados_combinados

####-------*****------------- Split time of transport by tresholds following the quantiles---------------*****######

def Split_time_of_transport_by_tresholds(df,name_var):
    
    df.reset_index(inplace=True)
    #df_mixing_plume['intervalo_tiempo'] = df_mixing_plume.apply(clasificar_puntos_tmp, axis=1)
    
    df_below_10 = []
    #df_between_10_25 = []
    df_between_25_50 = []
    df_between_50_75 = []
    df_above_75 = []
    
    # Iterar sobre las filas del DataFrame
    for i in range(len(df)):
        tmp_value = df[name_var][i]
        
        if tmp_value <= df[name_var].quantile(0.25):
            # Añadir la fila al DataFrame de valores menores o iguales al percentil 25
            df_below_10.append(df.iloc[i])
            #print(tmp_value, 'is <= 25 percentile')
            
        # elif tmp_value >  df['tmp_hrs'].quantile(0.10) and tmp_value <= df['tmp_hrs'].quantile(0.25):
        #     # Añadir la fila al DataFrame de valores mayores o iguales al percentil 75
        #     df_between_10_25.append(df.iloc[i])
        #     #print(tmp_value, 'is >= 75 percentile')
            
        elif tmp_value >  df[name_var].quantile(0.25) and tmp_value <= df[name_var].quantile(0.50):
            df_between_25_50.append(df.iloc[i])
            
            
        elif tmp_value >  df[name_var].quantile(0.50) and tmp_value <= df[name_var].quantile(0.75):
            df_between_50_75.append(df.iloc[i])
            
            
        elif tmp_value >  df[name_var].quantile(0.75):# and tmp_value > df['tmp_hrs'].quantile(0.90):
            df_above_75.append(df.iloc[i])
            
        else:
            # Añadir la fila al DataFrame de valores entre el percentil 25 y 75
            print('I am missing:', df[name_var] .iloc[i] )
    
    
    df_below_10 = pd.DataFrame(df_below_10)
    #df_between_10_25 = pd.DataFrame(df_between_10_25)
    df_between_25_50 = pd.DataFrame(df_between_25_50)
    df_between_50_75 = pd.DataFrame(df_between_50_75)
    df_above_75 = pd.DataFrame(df_above_75)
    
    print(len(df))
    
    print(len(df_below_10)+len(df_between_25_50)+len(df_between_50_75)+len(df_above_75))#+len(df_between_10_25)
    
    
    # df_between_25_50.loc[df_between_25_50['MAC'] > 25, 'MAC'] = np.nan
    # df_below_10.loc[df_below_10['MAC'] > 25, 'MAC'] = np.nan
    # df.loc[df['MAC'] > 25, 'MAC'] = np.nan
    
    
    dfs_tresholds = [df_below_10, df_between_25_50, df_between_50_75, df_above_75]#df_between_10_25, 
    
    
    return dfs_tresholds


###------------------------------------------------------------------------------------------------------------#####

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

def clasificar_puntos_tmp(row):
    intervalos = [(0, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]
    for i, (min_intervalo, max_intervalo) in enumerate(intervalos):
        # print(i)
        # print(min_intervalo,max_intervalo)
        # print(intervalos[i])
        if min_intervalo <= row['tmp_hrs'] < max_intervalo:
            return f'Intervalo_{i}'
    return 'Otro'


# # Función para calcular valores y errores
def get_median_and_error(df, col):
    values = df[col].dropna()
    if values.empty:
        return np.nan, np.nan, np.nan
    q25 = values.quantile(0.25)
    q50 = values.quantile(0.50)
    q75 = values.quantile(0.75)
    return q50, q25, q75

# def get_median_and_error(df, col):
#     q25 = df[col].quantile(0.25)
#     q50 = df[col].quantile(0.50)
#     q75 = df[col].quantile(0.75)
#     err_low = q50 - q25
#     err_high = q75 - q50
#     return q50, q25, q75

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

def diametre_moyen(df, type_granulo,diam):##type and diam are in 'str'
    df=df.set_index(diam)
    #print(df.index)
    gm=0
    d=df.index.min()
    for d in df.index:
        gm+=df.loc[d, type_granulo]*m.log(d+1)
        d+=1
    return m.exp(gm/df[type_granulo].sum())


def X_BC_mass_ratio(species_X,BC):
    list_exc_co=[]
    Ratio_BC_CO_exc = []
    rsquared=[]
    xx=np.arange(0,100)
    
    x=BC ###plume['BC_STP']
    y=species_X ###plume['Org']
    
    mask_plume = ~np.isnan(x) & ~np.isnan(y)
    x_clean = x[mask_plume]
    y_clean = y[mask_plume]
    
    slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
    #y_pred_plume2 = slope * x_clean + intercept
    
    popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
    print(*popt_a)
    
    ### Excess calculation ##
    exc_co_plume = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
    list_exc_co.append(exc_co_plume)
    rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))
    
    BC_COexc_co_plume = y_clean/(x_clean-exc_co_plume)
    #Ratio_BC_CO_exc.append(BC_COexc_co.mean())
    
    x_plume = x_clean-exc_co_plume
    y_plume = y_clean
    
    popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
    print(*popt_a_plume)
    
    #plume['Ratio_OA_BC']=plume['Org']/(plume['BC_STP']-exc_co_plume)
    
    return exc_co_plume



###----------------------------------------------- Importing plume and background dataframes -----------------------------------------------------#####

##-> in plue hysplit analysis: 1 min time resolution ##
dir_path_save_dfs ='/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/'

# -> In plume vs bkg: 1min time resolution <- #
#dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/'

# -> In plume vs bkg: 15s time resolution <- #
#dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_15s_new_function_18Nov2024/'


#F25_plume = pd.read_csv(dir_path_save_dfs+'F25_inplume.csv',sep='\t')
F26_plume = pd.read_csv(dir_path_save_dfs+'F26_inplume.csv',sep='\t')
F28_plume = pd.read_csv(dir_path_save_dfs+'F28_inplume.csv',sep='\t')
F29_plume = pd.read_csv(dir_path_save_dfs+'F29_inplume.csv',sep='\t')
F30_plume = pd.read_csv(dir_path_save_dfs+'F30_inplume.csv',sep='\t')
#F31_plume = pd.read_csv(dir_path_save_dfs+'F31_inplume.csv',sep='\t')
F32_plume = pd.read_csv(dir_path_save_dfs+'F32_inplume.csv',sep='\t')
F33_plume = pd.read_csv(dir_path_save_dfs+'F33_inplume.csv',sep='\t')
F34_plume = pd.read_csv(dir_path_save_dfs+'F34_inplume.csv',sep='\t')
F35_plume = pd.read_csv(dir_path_save_dfs+'F35_inplume.csv',sep='\t')
F36_plume = pd.read_csv(dir_path_save_dfs+'F36_inplume.csv',sep='\t')

#F25_plume['TIME']=pd.to_datetime(F25_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F26_plume['TIME']=pd.to_datetime(F26_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F28_plume['TIME']=pd.to_datetime(F28_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F29_plume['TIME']=pd.to_datetime(F29_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F30_plume['TIME']=pd.to_datetime(F30_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
#F31_plume['TIME']=pd.to_datetime(F31_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F32_plume['TIME']=pd.to_datetime(F32_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F33_plume['TIME']=pd.to_datetime(F33_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F34_plume['TIME']=pd.to_datetime(F34_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F35_plume['TIME']=pd.to_datetime(F35_plume['TIME'], format='%Y-%m-%d %H:%M:%S')
F36_plume['TIME']=pd.to_datetime(F36_plume['TIME'], format='%Y-%m-%d %H:%M:%S')

#F25_plume['Flight']='F25'
F26_plume['Flight']='F26'
F28_plume['Flight']='F28'
F29_plume['Flight']='F29'
F30_plume['Flight']='F30'
#F31_plume['Flight']='F31'
F32_plume['Flight']='F32'
F33_plume['Flight']='F33'
F34_plume['Flight']='F34'
F35_plume['Flight']='F35'
F36_plume['Flight']='F36'


# print('F29: ',round(F29_plume['ABS_R'].corr(F29_plume['BC_STP']),2))
# print('F30: ',round(F30_plume['ABS_R'].corr(F30_plume['BC_STP']),2))
# print('F31: ',round(F31_plume['ABS_R'].corr(F31_plume['BC_STP']),2))
# print('F32: ',round(F32_plume['ABS_R'].corr(F32_plume['BC_STP']),2))
# print('F33: ',round(F33_plume['ABS_R'].corr(F33_plume['BC_STP']),2))
# print('F35: ',round(F35_plume['ABS_R'].corr(F35_plume['BC_STP']),2))

#F25_bkg = pd.read_csv(dir_path_save_dfs+'F25_background.csv',sep='\t')
F26_bkg = pd.read_csv(dir_path_save_dfs+'F26_background.csv',sep='\t')
F28_bkg = pd.read_csv(dir_path_save_dfs+'F28_background.csv',sep='\t')
F29_bkg = pd.read_csv(dir_path_save_dfs+'F29_background.csv',sep='\t')
F30_bkg = pd.read_csv(dir_path_save_dfs+'F30_background.csv',sep='\t')
#F31_bkg = pd.read_csv(dir_path_save_dfs+'F31_background.csv',sep='\t')
F32_bkg = pd.read_csv(dir_path_save_dfs+'F32_background.csv',sep='\t')
F33_bkg = pd.read_csv(dir_path_save_dfs+'F33_background.csv',sep='\t')
F34_bkg = pd.read_csv(dir_path_save_dfs+'F34_background.csv',sep='\t')
F35_bkg = pd.read_csv(dir_path_save_dfs+'F35_background.csv',sep='\t')
F36_bkg = pd.read_csv(dir_path_save_dfs+'F36_background.csv',sep='\t')

#F25_bkg['TIME']=pd.to_datetime(F25_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F26_bkg['TIME']=pd.to_datetime(F26_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F28_bkg['TIME']=pd.to_datetime(F28_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F29_bkg['TIME']=pd.to_datetime(F29_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F30_bkg['TIME']=pd.to_datetime(F30_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
#F31_bkg['TIME']=pd.to_datetime(F31_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F32_bkg['TIME']=pd.to_datetime(F32_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F33_bkg['TIME']=pd.to_datetime(F33_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F34_bkg['TIME']=pd.to_datetime(F34_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F35_bkg['TIME']=pd.to_datetime(F35_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')
F36_bkg['TIME']=pd.to_datetime(F36_bkg['TIME'], format='%Y-%m-%d %H:%M:%S')


###----------------------------------------------- Importing delay time -----------------------------------------------------#####
#####-------------------------------------------------- Mixing state ----------------------------------------###
# df_total_range_name = 'result_granulos_cible.csv'
# df_fitting_name = 'result_fitting.csv

F26=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220621/HG/F26_df_total_good_HG.csv',sep='\t')
F26['TIME']=pd.to_datetime(F26['time'], format='%Y-%m-%d %H:%M:%S.%f')

F28=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220623/HG/F28_df_total_good_HG.csv',sep='\t')
F28['TIME']=pd.to_datetime(F28['time'], format='%Y-%m-%d %H:%M:%S.%f')

F29=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220625/F29_df_total_good_HG_012_090.csv',sep='\t')
F29['TIME']=pd.to_datetime(F29['time'], format='%Y-%m-%d %H:%M:%S.%f')

F30=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220627/F30_df_total_good_HG_018_260.csv',sep='\t')
F30['TIME']=pd.to_datetime(F30['time'], format='%Y-%m-%d %H:%M:%S.%f')

F32_a=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220629/HG/F32_df_total_good_HG_007_079.csv',sep='\t')
F32_a['TIME']=pd.to_datetime(F32_a['time'], format='%Y-%m-%d %H:%M:%S.%f')

F32_b=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220629/HG/F32_df_total_good_HG_081_525.csv',sep='\t')
F32_b['TIME']=pd.to_datetime(F32_b['time'], format='%Y-%m-%d %H:%M:%S.%f')

F32=pd.concat([F32_a,F32_b])

F33=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220701/F33_df_total_good_HG_028_607.csv',sep='\t')
F33['TIME']=pd.to_datetime(F33['time'], format='%Y-%m-%d %H:%M:%S.%f')

F35=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220704/F35_df_total_good_HG_080_645.csv',sep='\t')
F35['TIME']=pd.to_datetime(F35['time'], format='%Y-%m-%d %H:%M:%S.%f')


#F34=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220702/F34_df_total_good_size_all.csv',sep='\t')
#F34=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220702/F34_df_total_good_size_Hpeak_1000.csv',sep='\t')
F34=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220702/LG/F34_df_total_good_LG.csv',sep='\t')
F34['TIME']=pd.to_datetime(F34['time'], format='%Y-%m-%d %H:%M:%S.%f')

F34_hg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220702/HG/F34_df_total_good_HG.csv',sep='\t')
F34_hg['TIME']=pd.to_datetime(F34_hg['time'], format='%Y-%m-%d %H:%M:%S.%f')

#F36=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/LG/F36_df_total_good_size_all.csv',sep='\t')
#F36=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/LG/F36_df_total_good_size_Hpeak_1000.csv',sep='\t')
#F36=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/testing_HG_vs_LG_file_by_file/F36_df_total_good_LG_x052.csv',sep='\t')
F36=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/LG/F36_df_total_good_LG.csv',sep='\t')
#df_fitting_bkg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_fitting_bkg.csv',sep='\t')
F36['TIME']=pd.to_datetime(F36['time'], format='%Y-%m-%d %H:%M:%S.%f')

#F36_hg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/HG/F36_df_total_good_size.csv',sep='\t')
#F36_hg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/testing_HG_vs_LG_file_by_file/F36_df_total_good_HG_x052.csv',sep='\t')
F36_hg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Mixing_state/Dataframes/Delay_method/Outputs/20220705/HG/F36_df_total_good_HG.csv',sep='\t')
F36_hg['TIME']=pd.to_datetime(F36_hg['time'], format='%Y-%m-%d %H:%M:%S.%f')

###--------------* Importing Size distribution files from ACROSS: results evolution time in 4 times no discrimination of tresholds  -------###

df_total_range_bkg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_granulos_cible_bkg.csv',sep='\t')
df_fitting_bkg=pd.read_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/result_fitting_bkg.csv',sep='\t')

#dir_path_plume_unnormilized = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/NOT_normilized_fitting/'#'/home/velazqueza/ACROSS_spyder/SP2/Outputs/Update_dataframes_ini_file_22Jan2024/'#'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'

# dir_path_plume = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/plume/4tresholds_quantiles_analysis_updated_12022025/4Flights/'#/plume/      #'/home/velazqueza/ACROSS_spyder/SP2/Outputs/Update_dataframes_ini_file_22Jan2024/'#'/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'
# dir_path_bkg = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/4tresholds_quantiles_analysis_updated_12022025/4Flights/'           #'/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/Size_distribution_in_plume_bkg/By_processing_time/bkg/'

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


dir_files_df_fitting_plume = sorted(dir_files_df_fitting_plume)
#all_chemin_files_df_fitting = np.concatenate(dir_files_df_fitting)


dfF_int_0_plume = lit_fichier_fitting(dir_files_df_fitting_plume[0])
dfF_int_1_plume = lit_fichier_fitting(dir_files_df_fitting_plume[1])
dfF_int_2_plume = lit_fichier_fitting(dir_files_df_fitting_plume[2])
dfF_int_3_plume = lit_fichier_fitting(dir_files_df_fitting_plume[3])

dir_files_df_total_range_bkg = sorted(dir_files_df_total_range_bkg)
#all_chemin_files_df_total_range = np.concatenate(dir_files_df_total_range)


dfTR_int_0_bkg = lit_fichier_size(dir_files_df_total_range_bkg[0])
dfTR_int_1_bkg = lit_fichier_size(dir_files_df_total_range_bkg[1])
dfTR_int_2_bkg = lit_fichier_size(dir_files_df_total_range_bkg[2])
dfTR_int_3_bkg = lit_fichier_size(dir_files_df_total_range_bkg[3])

dir_files_df_fitting_bkg = sorted(dir_files_df_fitting_bkg)
#all_chemin_files_df_fitting = np.concatenate(dir_files_df_fitting)


dfF_int_0_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[0])
dfF_int_1_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[1])
dfF_int_2_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[2])
dfF_int_3_bkg = lit_fichier_fitting(dir_files_df_fitting_bkg[3])


# %% ##---------------------------------------* Calculation of distance *--------------------------------------------------------###

LAT_Paris = 48.864716
LON_Paris = 2.349014
vols = ['F26','F28','F29','F30','F32','F33','F34','F35','F36']#--Shiping influence -> F25,F31
#colors = ['forestgreen','magenta','slategray','saddlebrown','orange','dodgerblue','darkmagenta','lime','black']

flights_plume = [F26_plume,F28_plume,F29_plume,F30_plume,F32_plume,F33_plume,F34_plume,F35_plume,F36_plume]

for j in range(len(flights_plume)):
    #print('---- Starting: ',vols[j],' ------')
    #F_vols = vols[j]
    #Fx = flights[j]
    
    flights_plume[j]['EXT_R'][flights_plume[j]['EXT_R'] <= 0.32] = np.nan
    flights_plume[j]['SCAT_R'][flights_plume[j]['SCAT_R'] <= 0.32] = np.nan
    
    flights_plume[j]['SSA_R'] = flights_plume[j]['SCAT_R']/flights_plume[j]['EXT_R']
    
    flights_plume[j]['ABS_R'] = flights_plume[j]['EXT_R']-flights_plume[j]['SCAT_R']
    flights_plume[j].loc[flights_plume[j]['ABS_R'] <= 0, 'ABS_R'] = np.nan
    
    flights_plume[j]['MAC'] = flights_plume[j]['ABS_R']/flights_plume[j]['BC_STP']
    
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
    #print('---- Starting: ',vols[j],' ------')
    #F_vols = vols[j]
    #Fx = flights[j]
    
    flights_bkg[j]['dist'] = np.nan
    flights_bkg[j]['tmp_hrs'] = np.nan
    #stop
    
    flights_bkg[j]['EXT_R'][flights_bkg[j]['EXT_R'] <= 0.32] = np.nan
    flights_bkg[j]['SCAT_R'][flights_bkg[j]['SCAT_R'] <= 0.32] = np.nan
    
    flights_bkg[j]['SSA_R'] = flights_bkg[j]['SCAT_R']/flights_bkg[j]['EXT_R']
    
    flights_bkg[j]['ABS_R'] = flights_bkg[j]['EXT_R']-flights_bkg[j]['SCAT_R']
    flights_bkg[j].loc[flights_bkg[j]['ABS_R'] <= 0, 'ABS_R'] = np.nan
    
    flights_bkg[j]['MAC'] = flights_bkg[j]['ABS_R']/flights_bkg[j]['BC_STP']
    
    
    for i in range(len(flights_bkg[j])):
        #print(i)
        #print(flights[j]['LAT'][i])
        
        flights_bkg[j]['dist'][i] = haversine(LAT_Paris, LON_Paris, flights_bkg[j]['LAT'][i], flights_bkg[j]['LON'][i])# in kilómetros
        
        flights_bkg[j]['tmp_hrs'][i] = ((round(flights_bkg[j]['dist'][i],2)*1000)/flights_bkg[j]['WS'][i])/3600
        
        
    

# j=0

# for df in flights_bkg:
#     print('---- Starting: ',vols[j],' ------')
#     df['BC_STP_ng']=df['BC_STP']* 1000
    
    # print('MAC: ',round(df['MAC'].mean(),3))
    # print('MAC: ',round(df['MAC'].std(),3))
    # print('BC: ',round(df['BC_STP_ng'].mean(),3))
    # print('BC: ',round(df['BC_STP_ng'].std(),3))
#     print('ABS: ',round(df['ABS_R'].mean(),3))
#     print('ABS: ',round(df['ABS_R'].std(),3))
#     print('SSA_R: ',round(df['SSA_R'].mean(),3))
#     print('SSA_R: ',round(df['SSA_R'].std(),3))
#     print('WS: ',round(df['WS'].mean(),3))
#     print('WS: ',round(df['WS'].std(),3))
    # print('RH: ',round(df['RH'].mean(),3))#quantile(0.50),3))
    # print('RH: ',round(df['RH'].std(),3))
    
    
#     if 'CO' in df.columns:
#             print('CO: ',round(df['CO'].mean(),3))
#             print('CO: ',round(df['CO'].std(),3))
            
#     if 'Org' in df.columns:
#         df['PM1'] = df['BC_STP']+df['Org']+df['SO4']+df['NO3']+df['NH4']+df['Chl']
#         print('PM1: ',round(df['PM1'].mean(),3))
#         print('PM1: ',round(df['PM1'].std(),3))
    
#     j=j+1



# %% ##---------------------------------------* Calculaitons *--------------------------------------------------------###
bkg = pd.concat(flights_bkg)
plume = pd.concat(flights_plume)

# fig2, ax = plt.subplots(figsize=(4,5))
# plt.subplots_adjust(left=0.20, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
# ax.plot(plume['tmp_hrs'],plume['MAC'],'.k', markersize=1)
# #ax.plot(plume['tmp_hrs'],plume['MAC'],'.r', markersize=1)
# ax.set_ylabel('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =14)
# ax.set_xlabel('Transport time [hours]', size=12)
# ax.set_xlim(2,9.6)

# fig2, ax = plt.subplots(figsize=(4,5))
# plt.subplots_adjust(left=0.20, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
# ax.plot(df_mixing_plume['deltat'],df_mixing_plume['MAC'],'or', markersize=1)
# #ax.plot(plume['tmp_hrs'],plume['MAC'],'.r', markersize=1)
# ax.set_ylabel('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =14)
# ax.set_xlabel('ΔT [µs]', size=12)
# ax.set_xlim(1,3.5)

#plume['MAC'] = plume['MAC']-bkg['MAC'].quantile(0.50)#.mean()

#plume['relative_time'] = plume['tmp_hrs']-plume['tmp_hrs'].min()

plume['BC_ng']=plume['BC_STP']* 1000
bkg['BC_ng']=bkg['BC_STP']* 1000

#bkg.loc[bkg['MAC'] <= 0, 'MAC'] = np.nan
plume.loc[plume['MAC'] <= 0, 'MAC'] = np.nan
#bkg.loc[bkg['MAC'] >= 34, 'MAC'] = np.nan

plume['SSA_R'] = plume['SCAT_R']/plume['EXT_R']
bkg['SSA_R'] = bkg['SCAT_R']/bkg['EXT_R']

plume['SSA_B'] = plume['SCAT_B']/plume['EXT_B']
bkg['SSA_B'] = bkg['SCAT_B']/bkg['EXT_B']

plume['PM1'] = plume['BC_STP']+plume['Org']+plume['SO4']+plume['NO3']+plume['NH4']+plume['Chl']#plume[['BC_STP','Org','NH4','NO3','SO4','Chl',]].sum(axis=1)
bkg['PM1'] = bkg['BC_STP']+bkg['Org']+bkg['SO4']+bkg['NO3']+bkg['NH4']+bkg['Chl']#bkg[['BC_STP','Org','NH4','NO3','SO4','Chl',]].sum(axis=1)

plume['SIAFra'] = (plume['SO4']+plume['NO3']+plume['NH4']+plume['Chl'])/plume['PM1']#plume[['NH4','NO3','SO4','Chl',]].sum(axis=1)
bkg['SIAFra'] = (bkg['SO4']+bkg['NO3']+bkg['NH4']+bkg['Chl'])/bkg['PM1']#bkg[['NH4','NO3','SO4','Chl',]].sum(axis=1)

plume['SIA'] = plume['SO4']+plume['NO3']+plume['NH4']+plume['Chl']#plume[['NH4','NO3','SO4','Chl',]].sum(axis=1)
bkg['SIA'] = bkg['SO4']+bkg['NO3']+bkg['NH4']+bkg['Chl']#bkg[['NH4','NO3','SO4','Chl',]].sum(axis=1)

plume['NRPM1'] = plume['Org']+plume['SO4']+plume['NO3']+plume['NH4']+plume['Chl']#plume[['BC_STP','Org','NH4','NO3','SO4','Chl',]].sum(axis=1)
bkg['NRPM1'] = bkg['Org']+bkg['SO4']+bkg['NO3']+bkg['NH4']+bkg['Chl']#bkg[['BC_STP','Org','NH4','NO3','SO4','Chl',]].sum(axis=1)


plume['LAC'] = plume['BC_STP']+plume['Org']#plume[['BC_STP','Org']].sum(axis=1)
bkg['LAC'] = bkg['BC_STP']+bkg['Org']#bkg[['BC_STP','Org']].sum(axis=1)

plume['OrgFra'] = plume['Org']/plume['PM1']#plume[['BC_STP','Org']].sum(axis=1)
bkg['OrgFra'] = bkg['Org']/bkg['PM1']

plume['BCFra'] = plume['BC_STP']/plume['PM1']
bkg['BCFra'] = bkg['BC_STP']/bkg['PM1']

# plume['OrgSO4'] = plume['SO4']/plume['Org']
# bkg['OrgSO4'] = bkg['SO4']/bkg['Org']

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

plume['ABS_B'] = plume['EXT_B'] - plume['SCAT_B']
bkg['ABS_B'] = bkg['EXT_B'] - bkg['SCAT_B']
bkg.loc[bkg['ABS_B'] <= 0, 'ABS_B'] = np.nan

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

## *-*-*- BrC -*-*-* ##
plume['Abs_BC'] = plume['ABS_R']*((450/630)**(-1))
plume['Abs_BrC'] = plume['ABS_B'] - plume['Abs_BC']
# plume['BrC'] = (AbsBrC_450/(AbsBC_450+AbsBrC_450))*100
# plume['BC_cont_450'] = (AbsBC_450/(AbsBC_450+AbsBrC_450))*100
plume.loc[plume['Abs_BrC'] < 0, 'Abs_BrC'] = np.nan
plume.loc[plume['Abs_BC'] < 0, 'Abs_BC'] = np.nan
plume.replace([np.inf, -np.inf],np.nan, inplace=True)

bkg['Abs_BC'] = bkg['ABS_R']*((450/630)**(-1))
bkg['Abs_BrC'] = bkg['ABS_B'] - bkg['Abs_BC']
# bkg['BrC'] = (AbsBrC_450/(AbsBC_450+AbsBrC_450))*100
# bkg['BC_cont_450'] = (AbsBC_450/(AbsBC_450+AbsBrC_450))*100
bkg.loc[bkg['Abs_BrC'] < 0, 'Abs_BrC'] = np.nan
bkg.loc[bkg['Abs_BC'] < 0, 'Abs_BC'] = np.nan
bkg.replace([np.inf, -np.inf],np.nan, inplace=True)


plume['Eabs']=plume['MAC']/5.30
plume.loc[plume['Eabs'] <1, 'Eabs'] = np.nan

# %% ###################   Calculation of AN and AS    ###############################

# # constantes (g / mol)
# MW_NH4 = 18.04
# MW_NO3 = 62.00
# MW_SO4 = 96.06
# MW_NH4NO3 = 80.04
# MW_NH42SO4 = 132.14

# # copia de seguridad
# df = plume.copy()

# # 1) convertir masas de µg/m³ a g/m³
# df['NH4_g'] = df['NH4'] * 1e-6
# df['NO3_g'] = df['NO3'] * 1e-6
# df['SO4_g'] = df['SO4'] * 1e-6

# # 2) calcular moles (mol / m³)
# df['mol_NH4'] = df['NH4_g'] / MW_NH4
# df['mol_NO3'] = df['NO3_g'] / MW_NO3
# df['mol_SO4'] = df['SO4_g'] / MW_SO4

# # 3) moles máximos de sales que se pueden formar (estequiometría)
# # NH4NO3 <-> 1 NH4+ : 1 NO3-
# df['mol_NH4NO3'] = np.minimum(df['mol_NH4'], df['mol_NO3'])

# # (NH4)2SO4 <-> 2 NH4+ : 1 SO4(2-)
# # para formar 1 mol de (NH4)2SO4 se necesitan 2 mol de NH4
# df['mol_NH42SO4'] = np.minimum(df['mol_SO4'], df['mol_NH4'] / 2.0)

# # 4) masa de sales formadas (g / m³) y volver a µg/m³
# df['NH4NO3_g'] = df['mol_NH4NO3'] * MW_NH4NO3
# df['NH42SO4_g'] = df['mol_NH42SO4'] * MW_NH42SO4
# df['NH4NO3'] = df['NH4NO3_g'] * 1e6   # µg/m³
# df['NH42SO4'] = df['NH42SO4_g'] * 1e6  # µg/m³

# # 5) masa de NH4 consumido por formación de sales (g / m³)
# # en NH4NO3: 1 mol NH4 por mol de sal -> mol_NH4NO3 * MW_NH4
# # en (NH4)2SO4: 2 mol NH4 por mol de sal -> mol_NH42SO4 * 2 * MW_NH4
# df['NH4_consumido_g'] = df['mol_NH4NO3'] * MW_NH4 + df['mol_NH42SO4'] * 2.0 * MW_NH4
# df['NH4_consumido'] = df['NH4_consumido_g'] * 1e6  # µg/m³

# # 6) NH4 restante según balance (medido - consumido)
# df['NH4_restante'] = df['NH4'] - df['NH4_consumido']  # µg/m³

# # 7) método alternativo: calcular NH4 contenido en las sales formadas (debe coincidir con NH4_consumido)
# # fracciones de masa de NH4 en cada sal
# frac_NH4_in_NH4NO3 = MW_NH4 / MW_NH4NO3
# frac_NH4_in_NH42SO4 = 2.0 * MW_NH4 / MW_NH42SO4

# df['NH4_from_salts'] = df['NH4NO3'] * frac_NH4_in_NH4NO3 + df['NH42SO4'] * frac_NH4_in_NH42SO4

# # 8) métricas de comprobación
# df['residuo_NH4'] = df['NH4'] - df['NH4_from_salts']   # positivo => más NH4 medido que predicho
# bias = df['residuo_NH4'].mean()
# rmse = np.sqrt((df['residuo_NH4']**2).mean())
# corr = df[['NH4', 'NH4_from_salts']].corr().iloc[0,1]

# print("fracciones de NH4 en sales:",
#       frac_NH4_in_NH4NO3, frac_NH4_in_NH42SO4)
# print("bias (µg/m³):", bias, "RMSE (µg/m³):", rmse, "corr:", corr)

# # Opcional: resumir casos donde sobraron aniones o cationes
# df['NO3_exceso_mol'] = df['mol_NO3'] - df['mol_NH4NO3']  # >0 => NO3 sobrante
# df['NH4_exceso_mol'] = df['mol_NH4'] - (df['mol_NH4NO3'] + 2.0*df['mol_NH42SO4'])
# # inspección rápida:
# summary = df[['NH4','NH4_from_salts','residuo_NH4','NH4_restante','NO3_exceso_mol','NH4_exceso_mol']].describe()
# print(summary)

# plt.figure(figsize=(6,6))
# plt.scatter(df['NH4'], df['NH4_from_salts'])
# plt.xlabel("NH4 medido (µg/m³)")
# plt.ylabel("NH4 predicho (µg/m³)")
# plt.title("NH4 medido vs NH4 predicho")
# plt.plot([0, df[['NH4','NH4_from_salts']].max().max()],
#          [0, df[['NH4','NH4_from_salts']].max().max()])
# plt.grid(True)
# plt.show()

# # Histograma de residuales
# plt.figure(figsize=(7,4))
# plt.hist(df['NH4'] - df['NH4_from_salts'], bins=30)
# plt.xlabel("Residuo = NH4 medido − NH4 predicho (µg/m³)")
# plt.ylabel("Frecuencia")
# plt.title("Distribución del residuo de NH4")
# plt.grid(True)
# plt.show()

# stop
### Masas molares (g/mol)
MW_NH4 = 18.04
MW_NO3 = 62.00
MW_SO4 = 96.06
MW_NH4NO3 = 80.04
MW_NH42SO4 = 132.14

### in plue ###
NH4_mass = plume['NH4']    # en µg/m³
NO3_mass = plume['NO3']    # en µg/m³
SO4_mass = plume['SO4']    # en µg/m³

ug_to_g = 1e-6

# convertir masas (µg/m3) a moles por m3 (mol/m3)
mol_NH4 = plume['NH4'] * ug_to_g / MW_NH4
mol_NO3 = plume['NO3'] * ug_to_g / MW_NO3
mol_SO4 = plume['SO4'] * ug_to_g / MW_SO4

# Convertir masas a moles
mol_NH4 = NH4_mass / MW_NH4
mol_NO3 = NO3_mass / MW_NO3
mol_SO4 = SO4_mass / MW_SO4
### --- Cantidad máxima de sales que se pueden formar según la disponibilidad estequiométrica
mol_NH4NO3 = np.minimum(mol_NH4, mol_NO3)
#mol_NH42SO4 = np.minimum(mol_SO4, mol_NH4 // 2)
mol_NH42SO4 = np.minimum(mol_SO4, mol_NH4 / 2)
###---- Calcular masa de sales formadas
plume['NH4NO3'] = mol_NH4NO3 * MW_NH4NO3
plume['NH42SO4'] = mol_NH42SO4 * MW_NH42SO4
###----Opcional: calcular NH4 consumido
plume['NH4_consumido'] = mol_NH4NO3 * MW_NH4 + mol_NH42SO4 * 2 * MW_NH4
plume['NH4_restante'] = NH4_mass - plume['NH4_consumido']

# mol_NH42SO4 = np.minimum(mol_SO4, mol_NH4 / 2.0)          # mol de (NH4)2SO4 que se puede formar
# NH4_after_sulfate = mol_NH4 - 2.0 * mol_NH42SO4           # NH4 disponible (mol/m3) tras formar sulfato
# mol_NH4NO3 = np.minimum(mol_NO3, NH4_after_sulfate) 

# salt_mass_NH4NO3_gpm3 = mol_NH4NO3 * MW_NH4NO3
# salt_mass_NH42SO4_gpm3 = mol_NH42SO4 * MW_NH42SO4

# plume['NH4NO3'] = salt_mass_NH4NO3_gpm3 / ug_to_g   # µg/m3
# plume['NH42SO4'] = salt_mass_NH42SO4_gpm3 / ug_to_g # µg/m3

# # NH4 consumido (mol -> g -> µg/m3)
# NH4_consumed_gpm3 = (mol_NH4NO3 * MW_NH4) + (2.0 * mol_NH42SO4 * MW_NH4)   # g/m3
# plume['NH4_consumido'] = NH4_consumed_gpm3 / ug_to_g                       # µg/m3

# # NH4 restante en µg/m3
# plume['NH4_restante'] = plume['NH4'] - plume['NH4_consumido']

### BKG ###

NH4_mass = bkg['NH4']    # en µg/m³
NO3_mass = bkg['NO3']    # en µg/m³
SO4_mass = bkg['SO4']    # en µg/m³

# Convertir masas a moles
mol_NH4 = NH4_mass / MW_NH4
mol_NO3 = NO3_mass / MW_NO3
mol_SO4 = SO4_mass / MW_SO4

# Cantidad máxima de sales que se pueden formar según la disponibilidad estequiométrica
mol_NH4NO3 = np.minimum(mol_NH4, mol_NO3)
#mol_NH42SO4 = np.minimum(mol_SO4, mol_NH4 // 2)
mol_NH42SO4 = np.minimum(mol_SO4, mol_NH4 / 2)

# Calcular masa de sales formadas
bkg['NH4NO3'] = mol_NH4NO3 * MW_NH4NO3
bkg['NH42SO4'] = mol_NH42SO4 * MW_NH42SO4

# Opcional: calcular NH4 consumido
bkg['NH4_consumido'] = mol_NH4NO3 * MW_NH4 + mol_NH42SO4 * 2 * MW_NH4
bkg['NH4_restante'] = NH4_mass - bkg['NH4_consumido']


###------------------- Ratios of X species over X species ------------------###

excess_OA_BC_plume = X_BC_mass_ratio(plume['Org'],plume['BC_STP'])
plume['Ratio_OA_BC']=plume['Org']/(plume['BC_STP']-excess_OA_BC_plume)

excess_SO4_BC_plume = X_BC_mass_ratio(plume['SO4'],plume['BC_STP'])
plume['Ratio_SO4_BC']=plume['SO4']/(plume['BC_STP']-excess_SO4_BC_plume)

excess_NH4_BC_plume = X_BC_mass_ratio(plume['NH4'],plume['BC_STP'])
plume['Ratio_NH4_BC']=plume['NH4']/(plume['BC_STP']-excess_NH4_BC_plume)

excess_NO3_BC_plume = X_BC_mass_ratio(plume['NO3'],plume['BC_STP'])
plume['Ratio_NO3_BC']=plume['NO3']/(plume['BC_STP']-excess_NO3_BC_plume)

excess_SIA_BC_plume = X_BC_mass_ratio(plume['SIA'],plume['BC_STP'])
plume['Ratio_SIA_BC']=plume['SIA']/(plume['BC_STP']-excess_SIA_BC_plume)

excess_Cl_BC_plume = X_BC_mass_ratio(plume['Chl'],plume['BC_STP'])
plume['Ratio_Cl_BC']=plume['Chl']/(plume['BC_STP']-excess_Cl_BC_plume)

excess_AS_BC_plume = X_BC_mass_ratio(plume['NH42SO4'],plume['BC_STP'])
plume['Ratio_AS_BC']=plume['NH42SO4']/(plume['BC_STP']-excess_AS_BC_plume)

excess_AN_BC_plume = X_BC_mass_ratio(plume['NH4NO3'],plume['BC_STP'])
plume['Ratio_AN_BC']=plume['NH4NO3']/(plume['BC_STP']-excess_AN_BC_plume)

excess_NRPM1_BC_plume = X_BC_mass_ratio(plume['NRPM1'],plume['BC_STP'])
plume['Ratio_NRPM1_BC']=plume['NRPM1']/(plume['BC_STP']-excess_NRPM1_BC_plume)



excess_OA_SIA_plume = X_BC_mass_ratio(plume['Org'],plume['SIA'])
plume['Ratio_OA_SIA']=plume['Org']/(plume['SIA']-excess_OA_SIA_plume)#plume['Org']/plume['SIA']

excess_OA_SO4_plume = X_BC_mass_ratio(plume['Org'],plume['SO4'])
plume['Ratio_OA_SO4']=plume['Org']/(plume['SO4']-excess_OA_SIA_plume)


# excess_OA_BC_bkg = X_BC_mass_ratio(bkg['Org'],bkg['BC_STP'])
# bkg['Ratio_OA_BC']=bkg['Org']/(bkg['BC_STP']-excess_OA_BC_bkg)


# %% #### ----------------------**-*-*-*-* Classificacion by time of transport (25, 50 and 75 percentiles) *-*-*-*-*-*-------------------------#####

plume2 = plume#test3

name_var = 'Age'#'tmp_hrs'

plume_tresholds = Split_time_of_transport_by_tresholds(plume,name_var)

bkg_tresholds = Split_time_of_transport_by_tresholds(bkg,name_var)

# mean_SSAR2 = []
# mean_SSAR = []
# mean_SSAB = []
# mean_AAE = []
# mean_PCA = []
# mean_time = []

# for df in dfs_tresholds:
#     mean_SSAB.append(round(df['SSA_B'].quantile(0.50),2))
#     mean_SSAR.append(round(df['SSA_R'].quantile(0.50),2))
#     mean_AAE.append(round(df['AAE'].quantile(0.50),2))
#     mean_PCA.append(round(df['PCA'].quantile(0.50),2))
#     mean_time.append(round(df['tmp_hrs'].quantile(0.50),2))

# dfs_plume_tresholds_updated = pd.concat([df_below_10, df_between_25_50, df_between_50_75, df_above_75])
# plume_tresholds[0].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_df_below_10.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)
# plume_tresholds[1].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_ df_between_25_50.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)
# plume_tresholds[2].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_ df_between_50_75.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)
# plume_tresholds[3].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_plume_ df_above_75.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)

# bkg_tresholds[0].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_df_below_10.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)
# bkg_tresholds[1].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_ df_between_25_50.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)
# bkg_tresholds[2].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_ df_between_50_75.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)
# bkg_tresholds[3].to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/Hysplit_analysis/4flights_bkg_ df_above_75.csv', index=False)#('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/grouping_flights_from_here_into_one/dfs_plume_4tresholds_TransportTime_updated_quantiles_analysis.csv', index=False)


# %% ------------------------ Calculation of AN and AS as well of Bins of SSA with PM species -----------------###

# # Definir bins de SSA (ajústalos según lo que necesites)
# # bins = np.arange(0, 1.05, 0.2)  # de 0 a 1, cada 0.2
# # labels = [round((bins[i] + bins[i+1]) / 2, 2) for i in range(len(bins)-1)]  # punto medio del bin

# # Definir bins entre 0.7 y 1.0 con paso 0.1
# bins = np.arange(0.7, 1.01, 0.1)  # [0.7, 0.8, 0.9, 1.0]
# labels = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins)-1)]  # centros: 0.75, 0.85, 0.95

# # Crear columna de bin
# plume['SSA_bin'] = pd.cut(plume['SSA_R'], bins=bins, labels=labels, include_lowest=True)

# # Agrupar por bin y calcular promedio
# df_grouped = plume.groupby('SSA_bin').agg({
#     'Org': 'mean',
#     'SO4': 'mean',
#     'NO3': 'mean',
#     'NH4': 'mean',
#     'Chl': 'mean',
#     'BC_STP': 'mean',
#     'SSA_R': 'count'   # número de puntos
# }).rename(columns={'SSA_R':'N_points'}).reset_index()

# # bkg['SSA_bin'] = pd.cut(bkg['SSA_R'], bins=bins, labels=labels, include_lowest=True)

# # df_grouped = bkg.groupby('SSA_bin').agg({
# #     'Org': 'mean',
# #     'SO4': 'mean',
# #     'NO3': 'mean',
# #     'NH4': 'mean',
# #     'Chl': 'mean',
# #     'BC_STP': 'mean',
# #     'SSA_R': 'count'   # número de puntos
# # }).rename(columns={'SSA_R':'N_points'}).reset_index()

# # Normalizar las especies para que sumen 100% en cada bin
# species = ['Org','SO4','NO3','NH4','Chl','BC_STP']
# df_grouped[species] = df_grouped[species].div(df_grouped[species].sum(axis=1), axis=0) * 100


# plt.rcParams.update({
#     'font.family': 'Times New Roman',  # Fuente
#     'axes.labelsize': 10.8,                    # Tamaño general de fuente
#     'xtick.labelsize': 10.8,
#     'ytick.labelsize': 10.8,
# })


# # Gráfico
# fig, ax1 = plt.subplots(figsize=(6,4))
# plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.85, top=0.90, wspace=0.95, hspace=0.25)

# # Barras apiladas
# bottom = np.zeros(len(df_grouped))
# colors = {
#     'Org': 'green',
#     'SO4': 'brown',
#     'NO3': 'blue',
#     'NH4': 'gold',
#     'Chl': 'magenta',
#     'BC_STP': 'black'
# }
# for specie in species:
#     ax1.bar(df_grouped['SSA_bin'].astype(float), df_grouped[specie], 
#             bottom=bottom, color=colors[specie], label=specie, width=0.08)
#     bottom += df_grouped[specie]

# ax1.set_xlabel("SSA in PM$_1$")
# ax1.set_ylabel("Contribution (%)")
# ax1.set_ylim(0, 100)

# # Eje secundario con número de puntos
# ax2 = ax1.twinx()
# ax2.scatter(df_grouped['SSA_bin'].astype(float), df_grouped['N_points'], 
#             color="orange", marker="o", label="# of points")
# ax2.set_ylabel("Number of points")

# # Leyenda combinada
# bars_labels = [plt.Rectangle((0,0),1,1, color=colors[s]) for s in species]
# labels = species + ["# of points"]
# ax1.legend(bars_labels + [plt.Line2D([0],[0], marker="o", color="w", markerfacecolor="orange")],
#             labels, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4)

# # plt.tight_layout()
# # plt.show()


# %% ------------------------- Age photochemical -------------------####

# # plume2['Ox'] = plume2['O3'] + plume2['NO2']
# # bkg['Ox'] = bkg['O3'] + bkg['NO2']

# X = plume2['Org']-bkg['Org']#plume2['Ox'] - bkg['Ox']
# Y = plume2['CO'] - bkg['CO']
# tmp = plume2['Age']
# MAC = plume2['MAC']

# mask_plume = ~np.isnan(X) & ~np.isnan(Y) & ~np.isnan(tmp)# & ~np.isnan(MAC)
# X_clean = X[mask_plume]
# Y_clean = Y[mask_plume]
# tmp_clean = tmp[mask_plume]
# #MAC_clean = MAC[mask_plume]

# Ratio = X_clean / Y_clean

# # Filtrar positivos
# mask_positive = Ratio > 0
# tmp_pos = tmp_clean[mask_positive]
# Ratio_pos = Ratio[mask_positive]

# # --- ajuste forzando intercepto=0 ---
# slope, _, _, _ = np.linalg.lstsq(tmp_pos[:, np.newaxis], Ratio_pos, rcond=None)
# slope = slope[0]

# # Calcular R² manualmente
# y_pred = slope * tmp_pos
# ss_res = np.sum((Ratio_pos - y_pred) ** 2)
# ss_tot = np.sum((Ratio_pos - np.mean(Ratio_pos)) ** 2)
# r2 = 1 - ss_res / ss_tot

# # Línea de tendencia desde 0
# x_fit = np.linspace(0, tmp_pos.max(), 100)
# y_fit = slope * x_fit

# # --- plotting ---
# fig = plt.figure(figsize=(5,4))
# plt.subplots_adjust(left=0.20, bottom=0.20, right=0.75, top=0.95, wspace=0, hspace=0)
# ax = plt.subplot(111)

# #ax.plot(tmp_clean, Ratio, '.k', label='Datos (todos)')
# ax.plot(tmp_pos, Ratio_pos, 'ok')#, label='Usados en ajuste')
# ax.plot(x_fit, y_fit, 'r-', label=f'Slope={slope:.3f}\nR²={r2:.2f}')#Tendencia (0 intercepto)\n

# # # ax.set_ylim(-0.015, 1.5)
# # # ax.set_xlim(0, 12)
# # ax.set_xlabel('Plume age (h)')
# # ax.set_ylabel('ΔOx/ΔCO (pptv/ppb)')
# # ax.legend()

stop

# %% ##---------------------------------------* Mixing state times *--------------------------------------------------------###

dfs_mixing = [F26, F28, F29, F30, F32, F33, F34_hg, F35, F36_hg]


# plume = pd.concat([F28_plume, F30_plume, F32_plume, F36_plume])
# bkg = pd.concat([F28_bkg, F30_bkg, F32_bkg, F36_bkg])
# dfs_mixing = [F28, F30, F32, F36_hg]


tolerancia = pd.Timedelta(seconds=1)#--> SP2 avg in 15s
dfs_mixing_bkg = combine_dfs_with_tolerance(flights_bkg,dfs_mixing, tolerancia)
df_mixing_bkg = pd.concat(dfs_mixing_bkg)

#df_mixing_plume = avg_tmp_two_group_of_dfs([F28_plume,F30_plume,F32_plume,F36_plume],dfs_mixing, tolerancia)
#dfs_plumes_mixing = combine_dfs_with_tolerance([F28_plume,F30_plume,F32_plume,F36_plume],dfs_mixing, tolerancia)

#df_mixing_plume = pd.concat(dfs_plumes_mixing)

#print('Size of plume',len(plume))
#print('Size of the merge between plume and mixing df:',len(df_mixing_plume))

# %% Trazar figura 1
##############----------------------------------- Figure 1 ##-----------------------------------------###################
# plt.rcParams.update({
#     'font.family': 'Times New Roman',
#     'font.size': 12,
#     'axes.titlesize': 14,
#     'axes.labelsize': 12,
#     'xtick.labelsize': 10,
#     'ytick.labelsize': 10,
#     'legend.fontsize': 11,
#     'figure.titlesize': 16
# })

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 7.8,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})

colores = ["gray",'indigo',"royalblue","teal",'goldenrod']

fig, ax = plt.subplots(5,3,figsize=(3.8,3.8))#6.8,7.5
plt.subplots_adjust(left=0.12, bottom=0.15, right = 0.87, top=0.80, wspace=0.95, hspace=0.25)

sns.kdeplot(bkg['MAC'], bw = 0.5 , fill = True, color = colores[0], ax=ax[0, 0],alpha=0.65,linewidth=0.95)
# sns.kdeplot(bkg_tresholds[0]["MAC"] , bw = 0.5 , fill = False, color = colores[0], ax=ax[0, 0],linestyle='--',alpha=0.65,linewidth=0.95)
# sns.kdeplot(bkg_tresholds[1]["MAC"] , bw = 0.5 , fill = False, color = colores[1], ax=ax[1, 0],linestyle='--',alpha=0.65,linewidth=0.95)
# sns.kdeplot(bkg_tresholds[2]["MAC"] , bw = 0.5 , fill = False, color = colores[2], ax=ax[2, 0],linestyle='--',alpha=0.65,linewidth=0.95)
# sns.kdeplot(bkg_tresholds[3]["MAC"] , bw = 0.5 , fill = False, color = colores[3], ax=ax[3, 0],linestyle='--',alpha=0.65,linewidth=0.95)

# data = plume_tresholds[3]["MAC"]
# kde = gaussian_kde(data, bw_method=0.3)  # bw_method ajusta el suavizado
# kde.set_bandwidth(bw_method=kde.factor)  # opcional, para controlar suavizado

# # Evaluar solo en valores positivos
# x = np.linspace(0, data.max()*1.1, 1000)  # solo x >= 0
# y = kde(x)

sns.kdeplot(plume_tresholds[0]["MAC"] , bw = 0.5 , fill = True, color = colores[1], ax=ax[1, 0])
sns.kdeplot(plume_tresholds[1]["MAC"] , bw = 0.5 , fill = True, color = colores[2], ax=ax[2, 0])
sns.kdeplot(plume_tresholds[2]["MAC"] , bw = 0.5 , fill = True, color = colores[3], ax=ax[3, 0])
sns.kdeplot(plume_tresholds[3]["MAC"] , bw = 0.5 , fill = True, color = colores[4], ax=ax[4, 0])#, clip=(0, np.inf), bw_adjust=0.5)
# ax[4, 0].plot(x, y, color=colores[4], lw=0.95)
# ax[4, 0].fill_between(x, y, color=colores[4], alpha=0.5)
# ax[4, 0].set_ylim(0.0029,0.04)

# delta_MAC_total = plume_tresholds[3]["MAC"]-plume_tresholds[0]["MAC"]
# delta_time_total = mean_T1[-1]-mean_T1[0]

# if delta_time_total !=0:
#     tasa_cambio_promedio = delta_MAC_total/delta_time_total
#     print(f"Tasa de cambio promedio: {tasa_cambio_promedio: .2f} m2 g-1 h-1")
# else:
#     print("No se puede calcular la tasa")


ax[0, 0].set_xlim(-13,45)
ax[1, 0].set_xlim(-13,45)#-13
ax[2, 0].set_xlim(-13,45)
ax[3, 0].set_xlim(-13,45)
ax[4, 0].set_xlim(-13,45)

ax[0, 0].set_ylim(0,0.1)#0.135
ax[1, 0].set_ylim(0,0.1)
ax[2, 0].set_ylim(0,0.1)
ax[3, 0].set_ylim(0,0.1)
ax[4, 0].set_ylim(0,0.1)

ax[0, 0].set_xticks([]) 
ax[1, 0].set_xticks([]) 
ax[2, 0].set_xticks([]) 
ax[3, 0].set_xticks([]) 

ax[0, 0].set_ylabel('PDF')#('Probability Density Function (PDF)') 
ax[0, 0].set_xlabel('') 
ax[1, 0].set_xlabel('') 
ax[1, 0].set_ylabel('') 
ax[2, 0].set_xlabel('') 
ax[2, 0].set_ylabel('') 
ax[3, 0].set_xlabel('') 
ax[3, 0].set_ylabel('') 

ax[4, 0].set_xlabel('MAC$_{BC,630nm}$ (m$^2$ g$^{-1}$)')#,size=11)
ax[4, 0].set_ylabel('')

# sns.set_style("whitegrid")  # Setting style(Optional)
# plt.figure(figsize = (10,5)) #Specify the size of figure
# sns.distplot(x = dfs_tresholds[0]["MAC"]   ,  bins = 10 , kde = True , color = 'teal'
#             , kde_kws=dict(linewidth = 4 , color = 'black')) #kde for normal distributio

# # Obtener los datos
# data = plume_tresholds[0]["MAC"].dropna()

# # Calcular KDE manualmente
# kde = gaussian_kde(data, bw_method=0.5)
# x_vals = np.linspace(data.min(), data.max(), 1000)
# densities = kde(x_vals)

# # Encontrar el valor donde la densidad es máxima (modo)
# modo = x_vals[np.argmax(densities)]
# print(f"El modo de la distribución es: {modo:.2f}")


# %%  Figure 1b: Size distribution of Bcore normalized ##


dfTR_plume = [dfTR_int_0_plume, dfTR_int_1_plume, dfTR_int_2_plume, dfTR_int_3_plume]#, dfTR_int_4_plume, dfTR_int_5_plume, dfTR_int_6_plume, dfTR_int_7_plume]
dfF_plume = [dfF_int_0_plume, dfF_int_1_plume, dfF_int_2_plume, dfF_int_3_plume]
mean_Da_flights_plume = []

for df in dfTR_plume:
    #mean_Da_vol25 = diametre_moyen(dfTR_SP2_vol25, 'dM','D')
    Da_avg_plume = diametre_moyen(df, 'dN','D')
    #Da_avg_plume = diametre_moyen(df, 'fN','x')
    mean_Da_flights_plume.append(round(Da_avg_plume))
    

Da_avg_bkg =diametre_moyen(df_total_range_bkg,'dN','D' )#'dN/Ntot','D')

colores = ['gray',"indigo","royalblue","teal",'goldenrod']#goldenrod

j=0

ax[0, 1].plot(df_fitting_bkg['D'],df_fitting_bkg['dN/Ntot'],color=colores[j], linestyle='solid',linewidth=0.8, label='Background')
ax[0, 1].plot(df_total_range_bkg['D'],df_total_range_bkg['dN']/df_total_range_bkg['dN'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.08, markersize=0.3)#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
#ax[0, 1].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['fM'],color=colores[j], linestyle='--', linewidth=0.8,label='4h')
# #ax[0, 1].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# #ax[0, 1].plot(dfF_int_0_bkg['x'],dfF_int_0_bkg['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
#ax[0, 1].plot(dfTR_int_0_bkg['D'],dfTR_int_0_bkg['dM']/dfTR_int_0_bkg['dM'].sum(), color=colores[j], marker='.', linestyle='-',linewidth=0.05, markersize=0.25,label='4h')
ax[0, 1].vlines(Da_avg_bkg, 0, 0.055, color=colores[j], ls='--', lw=1, alpha=0.5)

ax[0, 1].set_xlim(xmin=6,xmax=1000)#(xmin=45,xmax=370)
ax[0, 1].set_ylim(ymin=0,ymax=0.055)# before 0.23 #0.20->Mtot 
ax[0, 1].set_xscale('log')
ax[0, 1].set_ylabel('BC mix. st.')#BC mixing state#"dN/dlog($Dp_{BCcore}$)/$N_{tot}$ (cm$^{-3}$)")#µg m$^{-3}$

j=1

ax[1, 1].plot(dfF_int_0_plume['x'],dfF_int_0_plume['fN'],color=colores[j], linestyle='solid', linewidth=0.8,label='4h')
# # ax[0, 1].plot(dfF_int_0_plume['x'],dfF_int_0_plume['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# # ax[0, 1].plot(dfF_int_0_plume['x'],dfF_int_0_plume['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
ax[1, 1].plot(dfTR_int_0_plume['D'],dfTR_int_0_plume['dN']/dfTR_int_0_plume['dN'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.08, markersize=0.3,label='4h')
ax[1, 1].vlines(mean_Da_flights_plume[0], 0, 0.055, color=colores[j], ls='--', lw=1, alpha=0.5)

ax[1, 1].set_xlim(xmin=6,xmax=1000)#(xmin=45,xmax=370)
ax[1, 1].set_ylim(ymin=0,ymax=0.055)# before 0.23 #0.20->Mtot 
ax[1, 1].set_xscale('log')
#ax[1, 1].set_ylabel("dM/dlog($D_{BCcore}$)/$M_{tot}$ (µg m$^{-3}$)")


j=2

# ax[1, 1].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['fM'],color=colores[j], linestyle='--', linewidth=0.8,label='5h')
# # ax[1, 1].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# # ax[1, 1].plot(dfF_int_1_bkg['x'],dfF_int_1_bkg['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# ax[1, 1].plot(dfTR_int_1_bkg['D'],dfTR_int_1_bkg['dM']/dfTR_int_1_bkg['dM'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.05, markersize=0.25,label='5h')

ax[2, 1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['fN'],color=colores[j], linestyle='solid', linewidth=0.8,label='5h')
# ax[1, 1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# ax[1, 1].plot(dfF_int_1_plume['x'],dfF_int_1_plume['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
ax[2, 1].plot(dfTR_int_1_plume['D'],dfTR_int_1_plume['dN']/dfTR_int_1_plume['dN'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.05, markersize=0.3,label='4h')
ax[2, 1].vlines(mean_Da_flights_plume[1], 0, 0.055, color=colores[j], ls='--', lw=1, alpha=0.5)


ax[2, 1].set_xlim(xmin=6,xmax=1000)#(xmin=50,xmax=380)
ax[2, 1].set_ylim(ymin=0,ymax=0.055)# before 0.23 #0.20->Mtot 
ax[2, 1].set_xscale('log')
#ax[1, 1].set_ylabel("dM/dlog($D_{BCcore}$)/$M_{tot}$ (µg m$^{-3}$)",size=12)

j=3

# ax[2, 1].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['fM'],color=colores[j], linestyle='--', linewidth=0.8,label='7h')
# # ax[2, 1].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# # ax[2, 1].plot(dfF_int_2_bkg['x'],dfF_int_2_bkg['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# ax[2, 1].plot(dfTR_int_2_bkg['D'],dfTR_int_2_bkg['dM']/dfTR_int_2_bkg['dM'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.05, markersize=0.25,label='7h')

ax[3, 1].plot(dfF_int_2_plume['x'],dfF_int_2_plume['fN'],color=colores[j], linestyle='solid', linewidth=0.8,label='7h')
# ax[2, 1].plot(dfF_int_2_plume['x'],dfF_int_2_plume['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# ax[2, 1].plot(dfF_int_2_plume['x'],dfF_int_2_plume['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
ax[3, 1].plot(dfTR_int_2_plume['D'],dfTR_int_2_plume['dN']/dfTR_int_2_plume['dN'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.05, markersize=0.3,label='7h')
ax[3, 1].vlines(mean_Da_flights_plume[2], 0, 0.055, color=colores[j], ls='--', lw=1, alpha=0.5)


ax[3, 1].set_xlim(xmin=6,xmax=1000)
ax[3, 1].set_ylim(ymin=0,ymax=0.055)# before 0.23 #0.20->Mtot 
ax[3, 1].set_xscale('log')
#ax[2, 1].set_ylabel("dM/dlog($D_{BCcore}$)/$M_{tot}$ (µg m$^{-3}$)")

j=4

# ax[3, 1].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['fM'],color=colores[j], linestyle='--', linewidth=0.8,label='9h')
# # ax[3, 1].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# # ax[3, 1].plot(dfF_int_3_bkg['x'],dfF_int_3_bkg['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# ax[3, 1].plot(dfTR_int_3_bkg['D'],dfTR_int_3_bkg['dM']/dfTR_int_0_bkg['dM'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.05, markersize=0.25,label='9h')

ax[4, 1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['fN'],color=colores[j], linestyle='solid', linewidth=0.8,label='9h')
# ax[3, 1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['f1M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
# ax[3, 1].plot(dfF_int_3_plume['x'],dfF_int_3_plume['f2M'],color=colores[j], linestyle='--', linewidth=0.8,label='')
ax[4, 1].plot(dfTR_int_3_plume['D'],dfTR_int_3_plume['dN']/dfTR_int_3_plume['dN'].sum(), color=colores[j], marker='.', linestyle='solid',linewidth=0.05, markersize=0.3,label='9h')
ax[4, 1].vlines(mean_Da_flights_plume[3], 0, 0.055, color=colores[j], ls='--', lw=1, alpha=0.5)


ax[4, 1].set_xlim(xmin=6,xmax=1000)
ax[4, 1].set_ylim(ymin=0,ymax=0.055)# before 0.23 #0.20->Mtot 
ax[4, 1].set_xscale('log')
#ax[3, 1].set_ylabel("dM/dlog($D_{BCcore}$)/$M_{tot}$ (µg m$^{-3}$)")


ax[0, 1].set_xticks([]) 
ax[1, 1].set_xticks([]) 
ax[2, 1].set_xticks([]) 
ax[3, 1].set_xticks([]) 
ax[4, 1].set_xlabel("$Dp_{BCcore}$ (nm)")#,size=11)#,fontname='Times New Roman')#/$M_{tot}$
# ax[i, 2].set_xticklabels([])
# ax[i, 2].tick_params(axis='x', which='both', bottom=False)

# dfTR_plume = [dfTR_int_0_plume, dfTR_int_1_plume, dfTR_int_2_plume, dfTR_int_3_plume]#, dfTR_int_4_plume, dfTR_int_5_plume, dfTR_int_6_plume, dfTR_int_7_plume]
# mean_Da_flights_plume = []

# for j in range(len(dfTR_plume)):
#     #mean_Da_vol25 = diametre_moyen(dfTR_SP2_vol25, 'dM','D')
#     Da_avg_plume = diametre_moyen(dfTR_plume[j], 'dM','D')
#     mean_Da_flights_plume.append(round(Da_avg_plume))
    

# ax[0, 1].vlines(mean_Da_flights_plume[0], 0, 0.20, color=colores[0], ls='-', lw=2, alpha=0.5)
# ax[1,1].vlines(mean_Da_flights_plume[1], 0, 0.20, color=colores[1], ls='-', lw=2, alpha=0.5)
# ax[2,1].vlines(mean_Da_flights_plume[2], 0, 0.20, color=colores[2], ls='-', lw=2, alpha=0.5)
# ax[3,1].vlines(mean_Da_flights_plume[3], 0, 0.20, color=colores[3], ls='-', lw=2, alpha=0.5)


# %% ####---------------* Looinkg for points in time from plume and dfs mixing previously trated with delay time * ---------------------------------------------------------------#####

x = [1,2,3,4]
intervalos = ['4h','5h','7h','9h']

tolerancia = pd.Timedelta(seconds=1)#
#tolerancia = pd.Timedelta(minutes=1)#


# Lista para almacenar los nuevos dataframes
intervalos_plume = plume_tresholds
resultados_plume = []

# Iterar sobre cada intervalo
for intervalo in intervalos_plume:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:## ------------------------> Mixing
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume.append(df_resultado)
    

# Lista para almacenar los nuevos dataframes
intervalos_bkg = bkg_tresholds
resultados_bkg = []

# Iterar sobre cada intervalo
for intervalo in intervalos_bkg:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_bkg.append(df_resultado)
    

####----------------------- Histogram delta T ----------------###
# #colores=['black','indigo','firebrick', 'green', 'blue','magenta','indigo','deeppink', 'red']
# colores = ["indigo","royalblue","teal",'goldenrod']#goldenrod
# hours=['3h','5h','7h','9h']

# fig2, ax1 = plt.subplots(figsize=(6.5,5))
# plt.subplots_adjust(left=0.20, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
# #plt.xlim(xmin=-0,xmax=15)
# plt.tick_params(axis = 'both', labelsize = 12)
# plt.ylabel("Density [-]",size=12)
# count = 0

# for j in range(len(intervalos)):
#     print('Starting: ', intervalos[j])
    
#     bins = 100
#     ax1.hist(resultados_plume[j]['deltat'],density=True, bins=bins, histtype='step',lw=2.5, color=colores[count],label=hours[count])
    
#     #ax1.hist(resultados_bkg[j]['deltat'],density=True, bins=bins, histtype='step',lw=1.5, color=colores[count],label=hours[count])
    
#     count = count+1

# #ax1.hist(df_mixing_bkg['deltat'],density=True, bins=bins, histtype='step',lw=1.5, color='gray',label='background')
# ax1.hist(resultados_bkg[0]['deltat'],density=True, bins=bins, histtype='step',lw=2.5, color='gray',label='background',linestyle='dashed')

# ax1.legend()
# ax1.set_xlim(-0.15, 5.83)
# ax1.set_xlabel('ΔT',size=12)
####----------------------- -------------- ----------------###

# fig2, ax = plt.subplots(figsize=(6.5,5))
# plt.subplots_adjust(left=0.20, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
# #plt.xlim(xmin=-0,xmax=15)
# plt.tick_params(axis = 'both', labelsize = 12)
# plt.ylabel("Number of fraction",size=12)
# #plt.title('Delay time per time of transport',fontsize=15)
# bins = 100#np.linspace(-1, 15, 50)
# ax.hist(resultados_plume[0]['deltat'],density=True, bins=bins, histtype='step',lw=1, color=colores[0],label=intervalos[0])
# ax.hist(resultados_plume[1]['deltat'],density=True, bins=bins, histtype='step',lw=1, color=colores[1],label=intervalos[1])#,linestyle='dotted'
# ax.hist(resultados_plume[2]['deltat'],density=True, bins=bins, histtype='step',lw=1, color=colores[2],label=intervalos[2])#,linestyle='dashed'
# ax.hist(resultados_plume[3]['deltat'],density=True, bins=bins, histtype='step',lw=1, color=colores[3],label=intervalos[3])
# ax.hist(resultados_plume[4]['deltat'],density=True, bins=bins, histtype='step',lw=1, color=colores[4],label=intervalos[4])
# ax.legend()
# ax.set_xlim(-0.15,5.75)
# ax.tick_params(axis='y', labelsize=12)
# ax.set_xlabel('ΔT',size=12)#('Transport time [hours]', size=12)


# fig2, ax = plt.subplots(figsize=(6.5,5))
# plt.subplots_adjust(left=0.20, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
# ax.plot(plume['dist'],plume['MAC'],'.k', markersize=1)
# ax.set_ylabel('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =14)
# ax.set_xlabel('Distance [km]', size=12)


treshold = 2.5
intervalos = ['1','2','4','6']

# Listas para almacenar las fracciones
fracciones_HC_plume = []
fracciones_LC_plume = []

# Calcular fracciones en un loop
for df in resultados_plume:
    # Filtrar por el treshold
    df_HC = df[df['deltat'] >= treshold]
    df_LC = df[df['deltat'] < treshold]
    
    # Calcular el total de registros
    total_registros = len(df_HC) + len(df_LC)
    
    # Calcular y almacenar las fracciones
    fracciones_HC_plume.append(len(df_HC) / total_registros)
    fracciones_LC_plume.append(len(df_LC) / total_registros)

# Listas para almacenar las fracciones
fracciones_HC_bkg = []
fracciones_LC_bkg = []

df_HC = df_mixing_bkg[df_mixing_bkg['deltat'] >= treshold]#resultados_bkg[0]['deltat'][resultados_bkg[0]['deltat'] >= treshold]# 
df_LC = df_mixing_bkg[df_mixing_bkg['deltat'] < treshold]#resultados_bkg[0]['deltat'][resultados_bkg[0]['deltat'] < treshold]# df_mixing_bkg[df_mixing_bkg['deltat'] < treshold]
total_registros = len(df_HC) + len(df_LC)

fracciones_HC_bkg = len(df_HC) / total_registros
fracciones_LC_bkg = len(df_LC) / total_registros

# Calcular fracciones en un loop
# for df in resultados_bkg:
#     # Filtrar por el treshold
#     df_HC = df[df['deltat'] >= treshold]
#     df_LC = df[df['deltat'] < treshold]
    
#     # Calcular el total de registros
#     total_registros = len(df_HC) + len(df_LC)
    
#     # Calcular y almacenar las fracciones
#     fracciones_HC_bkg.append(len(df_HC) / total_registros)
#     fracciones_LC_bkg.append(len(df_LC) / total_registros)


####---- ---------figura 1--------------###,labels=labels
labels = ['Thickly ', 'Thinly ']
#colores = ["indigo","royalblue","teal",'goldenrod']

colores_por_plot = [
    ["#808080","#DCDCDC"],    #gray
    ["#4B0082", "#9A4DFF"],   # Indigo fuerte y claro
    ["#4169E1", "#87CEFA"],   # Royalblue fuerte y claro
    ["#008080", "#66CDAA"],   # Teal fuerte y claro
    ["#DAA520", "#FFD700"]    # Goldenrod fuerte y claro
]

sizes=[fracciones_HC_bkg, fracciones_LC_bkg]
ax[0, 2].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#{'size': 'medium'},
              radius=1.5,
              colors=colores_por_plot[0])#,labels=labels)


sizes=[fracciones_HC_plume[0], fracciones_LC_plume[0]]
ax[1, 2].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#{'size': 'medium'},
              radius=1.5,
              colors=colores_por_plot[1])

sizes=[fracciones_HC_plume[1], fracciones_LC_plume[1]]
ax[2, 2].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#textprops={'size': 'medium'},
              radius=1.5,
              colors=colores_por_plot[2])

sizes=[fracciones_HC_plume[2], fracciones_LC_plume[2]]
ax[3, 2].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#textprops={'size': 'medium'},
              radius=1.5,
              colors=colores_por_plot[3])

sizes=[fracciones_HC_plume[3], fracciones_LC_plume[3]]
ax[4, 2].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#textprops={'size': 'medium'},
              radius=1.5,
              colors=colores_por_plot[4])

# labels = ['-']#, 'Thickly coated']
# barWidth = 0.15  # más ancho para mejorar visibilidad

# for i in range(4):
#     ax[i, 2].bar(
#         labels[0], fracciones_LC_plume[i], width=barWidth, color=colores[i],
#         label='Thinly coated', edgecolor='black'
#     )

#     ax[i, 2].bar(
#         labels[0], fracciones_LC_bkg[i], width=barWidth, color=colores[i],alpha=0.5,
#         label='Thinly coated', edgecolor='black'
#     )

#     ax[i, 2].bar(
#         labels[1], fracciones_HC_plume[i], width=barWidth, color=colores[i],
#         label='Thickly coated', edgecolor='black'
#     )

#     ax[i, 2].bar(
#         labels[1], fracciones_HC_bkg[i], width=barWidth, color=colores[i],alpha=0.5,
#         label='Thinly coated', edgecolor='black'
#     )

#     ax[i, 2].set_ylim(0, 1)  # o el valor máximo que necesites
#     ax[i, 2].set_ylabel('Fraction of coated BC' if i == 0 else '')
    
#     if i != 3:
#         ax[i, 2].set_xticklabels([])
#         ax[i, 2].tick_params(axis='x', which='both', bottom=False)
#     else:
#         ax[i, 2].set_xticks(['Thinly coated', 'Thickly coated'])
#         ax[i, 2].tick_params(axis='x', labelrotation=20)  # opcional
        

# x = np.arange(len(labels))  # [0, 1] para dos etiquetas

# for i in range(4):
    
#     ax[i, 2].bar(
#         x[0] - barWidth, fracciones_HC_plume[i], width=barWidth, color=colores[i],
#         label='Thickly coated (plume)', edgecolor='black'
#     )

#     ax[i, 2].bar(
#         x[0] - barWidth, fracciones_LC_plume[i], width=barWidth, color=colores[i], alpha=0.5,
#         label='Thinly coated (plume)', edgecolor='black', bottom=fracciones_HC_plume[i]
#     )

#     # ax[i, 2].bar(
#     #     x[0], fracciones_LC_bkg[i], width=barWidth, color=colores[i],#, alpha=0.75
#     #     label='Thinly coated (bkg)', edgecolor='black',linestyle='--'
#     # )

#     # ax[i, 2].bar(
#     #     x[1], fracciones_HC_bkg[i], width=barWidth, color=colores[i],
#     #     label='Thickly coated (bkg)', edgecolor='black',linestyle='--', bottom=fracciones_LC_bkg[i]
#     # )

#     ax[i, 2].set_xlim(-0.5, 0.15)#(-0.7, 1)#
#     ax[i, 2].set_ylim(0, 1)
#     ax[i, 2].set_ylabel('Fraction of coated BC' if i == 0 else '')

#     if i != 3:
#         ax[i, 2].set_xticklabels([])
#         ax[i, 2].tick_params(axis='x', which='both', bottom=False)
#     else:
#         ax[i, 2].set_xticklabels([])
#         ax[i, 2].tick_params(axis='x', which='both', bottom=False)
#         # ax[i, 2].set_xticks(x - barWidth / 2)  # Centrar etiquetas entre grupos
#         # ax[i, 2].set_xticklabels(labels)
#         # ax[i, 2].tick_params(axis='x',size=12)#, labelrotation=20


###-----------------------------####

# fig, (ax1) = plt.subplots(figsize=(4, 4))
# plt.subplots_adjust(left=0.18, bottom=0.25, right=0.80, top=0.95, wspace=0.35, hspace=0.45)
# # ax1.bar(intervalos, fracciones_HC, color='r')
# # ax1.bar(intervalos, fracciones_LC, bottom=fracciones_HC, color='b')
# ax1.bar(x, fracciones_HC, color='black')
# ax1.bar(x, fracciones_LC, bottom=fracciones_HC, color='silver')
# ax1.set_ylabel('Number of fraction of coated BC',size=12)
# ax1.set_ylim(0, 1)  # Asegurar el mismo límite para comparar
# #ax1.legend(["Thickly coated","Thinly coated"])
# ax1.set_xticks(x)
# ax1.set_xticklabels(intervalos,size=12)
# ax1.set_xlabel('Relative plume age Δt (hours)', size =12)
# ax1.tick_params(axis='y', labelsize=12)

# color_ratio = 'green'
# mean_T1,mean_OA_BC = [], []
# count = 0
# twin1 = ax1.twinx()

# for df in dfs_tresholds:
#     # Obtener medianas y errores
#     t, t_err = get_median_and_error(df, 'relative_time')
#     ratio, ratio_err = get_median_and_error(df, 'Ratio_OA_BC')
    
#     mean_T1.append(t)
#     mean_OA_BC.append(ratio)
    
#     twin1.errorbar(x[count], ratio, xerr=t_err, yerr=ratio_err, color=color_ratio, fmt='s', capsize=4)
#     count = count+1

# twin1.plot(x, mean_OA_BC, '-', color=color_ratio, label='ΔOA/ΔBC')
# twin1.set_ylabel('ΔOA/ΔBC', color=color_ratio, fontsize=12)
# twin1.tick_params(axis='y', labelcolor=color_ratio)
#twin1.set_ylim(0,1)

#plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/BCproperties_9_vols_Hysplit_time_plume_vs_bkg_23102025v.png', dpi=300)


# %% ### ------- *----- Figure 2: Evolution of MAC with tresholds in plume *-------------###

# plume = pd.concat([F28_plume,F30_plume,F32_plume,F36_plume])
# bkg = pd.concat([F28_bkg,F30_bkg,F32_bkg,F36_bkg])
# dfs_mixing = [F28, F30, F32, F36_hg]

# list_exc_co=[]
# Ratio_BC_CO_exc = []
# rsquared=[]
# xx=np.arange(0,100)

# ##**** plume*****###
# # x=plume['CO']
# # y=plume['BC_STP']* 1000

# x=plume['BC_STP']
# y=plume['Org']


# mask_plume = ~np.isnan(x) & ~np.isnan(y)
# x_clean = x[mask_plume]
# y_clean = y[mask_plume]

# slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
# #y_pred_plume2 = slope * x_clean + intercept

# popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
# print(*popt_a)

# ### Excess calculation ##
# exc_co_plume = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
# list_exc_co.append(exc_co_plume)
# rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

# BC_COexc_co_plume = y_clean/(x_clean-exc_co_plume)
# #Ratio_BC_CO_exc.append(BC_COexc_co.mean())

# x_plume = x_clean-exc_co_plume
# y_plume = y_clean

# popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
# print(*popt_a_plume)


# ###****-- bkg --****###
# # x=bkg['CO']
# # y=bkg['BC_STP']* 1000

# x=bkg['BC_STP']
# y=bkg['Org']

# mask_bkg = ~np.isnan(x) & ~np.isnan(y)
# x_clean = x[mask_bkg]
# y_clean = y[mask_bkg]

# slope, intercept, r_value_bkg, p_value, std_err = linregress(x_clean, y_clean)
# #y_pred_plume2 = slope * x_clean + intercept

# popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
# print(*popt_a)

# ### Excess calculation ##
# exc_co_bkg = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
# list_exc_co.append(exc_co_bkg)
# rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

# BC_COexc_co_bkg = y_clean/(x_clean-exc_co_bkg)
# #Ratio_BC_CO_exc.append(BC_COexc_co.mean())

# x_bkg = x_clean-exc_co_bkg
# y_bkg = y_clean

# popt_a_bkg, pcov_a_bkg = curve_fit(affine, x_bkg, y_bkg)
# print(*popt_a_bkg)
# print('--------------------------')


# # fig4, ax4 = plt.subplots(figsize=(8,8))
# # plt.subplots_adjust(left=0.20, bottom=0.25, right = 0.90, top=0.8, wspace=0, hspace=0)
# # plt.title('ΔBC/ΔCO in-plume conditions',fontsize=17,pad=10)#

# # ax4.plot(x_plume, y_plume, 'o', color= 'red',label='In plume')
# # ax4.plot(xx, popt_a_plume*xx, '-', color= 'red', label=f'y={popt_a_plume[0]:.2f}')#& Rsquared:{r_value_plume:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
# # ax4.plot(x_bkg, y_bkg, '.', color= 'blue',label='Background')
# # ax4.plot(xx, popt_a_bkg*xx, '-', color= 'blue', label=f'y={popt_a_bkg[0]:.2f}')#  & Rsquared:{r_value_bkg:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
# # ax4.legend()


# # ### ----- *- Filtering points using BC:CO ratio in plume values using an interquentile analysis -* -------- ##

# # plume['Ratio_BC_CO']=(plume['BC_STP']* 1000)/(plume['CO']-exc_co_plume)
# # bkg['Ratio_BC_CO']=(bkg['BC_STP']* 1000)/(bkg['CO']-exc_co_bkg)


# # plume['Ratio_OA_BC']=plume['SIA']/(plume['BC_STP']-exc_co_plume)
# # bkg['Ratio_OA_BC']=bkg['SIA']/(bkg['BC_STP']-exc_co_bkg)

# plume['Ratio_OA_BC']=plume['Org']/(plume['BC_STP']-exc_co_plume)
# bkg['Ratio_OA_BC']=bkg['Org']/(bkg['BC_STP']-exc_co_bkg)

# name_var = 'Age'#'tmp_hrs'

# plume_tresholds = Split_time_of_transport_by_tresholds(plume,name_var)


# flight_labels =plume['Flight'].astype(str).unique()
# flight_codes = {flight: i for i, flight in enumerate(flight_labels)}
# plume['Flight_code'] = plume['Flight'].map(flight_codes)

# fig2, ax1 = plt.subplots(figsize=(5,2.8))#3,3.8
# plt.subplots_adjust(left=0.15, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)
# sc=ax1.scatter(plume['Age'],plume['Eabs'], s=50, c=plume['Flight_code'], cmap='jet')
# cbar = plt.colorbar(sc, ax=ax1, ticks=np.arange(len(flight_labels)))
# cbar.set_label('Flight')
# cbar.set_ticklabels(flight_labels)
# ax1.set_xlabel('ΔOA/ΔSO$_{4}$$^{2-}$')
# ax1.set_ylabel('RH (%)')

stop
# cond= (plume['RH'] > 60) & (plume['Eabs'] >=3)
# plume.loc[cond, 'Ratio_AN_BC'] = np.nan

cond= (plume['RH'] > 60) & (plume['Eabs'] <2)
plume.loc[cond, 'Ratio_SIA_BC'] = np.nan
plume.loc[cond, 'Ratio_OA_BC'] = np.nan

cond= (plume['RH'] < 60) & (plume['Eabs'] >=3)
plume.loc[cond, 'Ratio_SIA_BC'] = np.nan
plume.loc[cond, 'Ratio_OA_BC'] = np.nan

cond= (plume['RH'] > 60) & (plume['Eabs'] <2.2)
plume.loc[cond, 'Ratio_NRPM1_BC'] = np.nan
cond= (plume['RH'] < 60) & (plume['Eabs'] >3)
plume.loc[cond, 'Ratio_NRPM1_BC'] = np.nan

x = plume['RH'].values
y = plume['Ratio_NRPM1_BC'].values

# Eliminar NaN si existen
mask = np.isfinite(x) & np.isfinite(y)
x = x[mask]
y = y[mask]

# Regresión lineal
slope, intercept, r_value, p_value, std_err = linregress(x, y)
x_fit = np.linspace(x.min(), x.max(), 200)
y_fit = slope * x_fit + intercept
y_pred = slope * x + intercept
residuals = y - y_pred
sigma = np.std(residuals)

orig_map=plt.cm.get_cmap('coolwarm')
reversed_map = orig_map.reversed()

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
scatter=ax2.scatter(plume['RH'],plume['Ratio_NRPM1_BC'],c=plume['Eabs'], cmap=reversed_map,marker='o',
            s=35,edgecolor='k',vmin=plume['Eabs'].quantile(0.25), vmax=plume['Eabs'].quantile(0.75),alpha=0.7)
cbar = plt.colorbar(scatter,orientation='horizontal')
cbar.set_label("E$_{abs,630nm}$")
ax2.set_xlabel('RH (%)')
ax2.set_xlim(39,80)
ax2.set_ylabel('ΔNR-PM${_1}$ / ΔBC')
ax2.set_xlim(39.5,80)
ax2.plot(
    x_fit, y_fit,
    color='grey', lw=2,alpha=0.6,
    label=rf"$Linear\ fit\ (Pearson\ Coefficient\ R = {abs(r_value):.2f}$)"
)
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.15),ncol=3)


orig_map=plt.cm.get_cmap('coolwarm')
reversed_map = orig_map.reversed()

fig2, axs = plt.subplots(2, 1, figsize=(5,2.8))
plt.subplots_adjust(left=0.12, bottom=0.23, right=0.80, top=0.90,
                    wspace=0.75, hspace=0.25)

x = plume['RH']
y = plume['Ratio_NRPM1_BC']
color = plume['Eabs']

# --- Panel 1: Organic Fraction ---
size = plume['OrgFra'] * 200
sc0 = axs[0].scatter(
    x, y, c=color, s=size, marker='o', alpha=0.7,
    cmap=reversed_map,
    vmin=color.quantile(0.25),
    vmax=color.quantile(0.75)
)

# --- Panel 2: Inorganic Fraction ---
size = plume['SIAFra'] * 200
sc1 = axs[1].scatter(
    x, y, c=color, s=size, marker='o', alpha=0.7,
    cmap=reversed_map,
    vmin=color.quantile(0.25),
    vmax=color.quantile(0.75)
)

# Colorbar
cbar = fig2.colorbar(sc1, ax=axs)
cbar.set_label("E$_{abs,630nm}$")

# Leyendas de tamaño
sizes_legend = [0.5, 1.0, 2.0]
legend_handles = [
    plt.scatter([], [], facecolors='none', edgecolors='black', s=s*50)
    for s in sizes_legend
]

axs[0].legend(legend_handles, [f"{s}" for s in sizes_legend],
              title="Organic Fraction", frameon=False,
              fontsize=7.5, title_fontsize=7.8,
              loc='center left', bbox_to_anchor=(1.19, 0.5))

axs[1].legend(legend_handles, [f"{s}" for s in sizes_legend],
              title="Inorganic Fraction", frameon=False,
              fontsize=7.5, title_fontsize=7.8,
              loc='center left', bbox_to_anchor=(1.19, 0.5))


ax2.set_ylabel('ΔNR-PM${_1}$ / ΔBC mass ratio')
ax2.set_xlabel('RH (%)')


# markers = {'Ratio_OA_BC':'o','Ratio_AS_BC':'s','Ratio_AN_BC':'d'}
# labels = ['ΔOA/ΔBC','ΔAS/ΔBC','ΔAN/ΔBC']
markers = {'Ratio_SIA_BC':'D','Ratio_OA_BC':'o'}
labels = ['ΔInorganic aerosols / ΔBC','ΔOrganic aerosols / ΔBC']
orig_map=plt.cm.get_cmap('coolwarm')
reversed_map = orig_map.reversed()

count=0
fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

for var_y, marker in markers.items():
    scatter=ax2.scatter(plume['RH'],plume[var_y],c=plume['Eabs'], cmap=reversed_map,marker=marker,
                s=25,edgecolor='k',vmin=plume['Eabs'].quantile(0.25), vmax=plume['Eabs'].quantile(0.75),alpha=0.7,
                label=labels[count])
    count=count+1

cbar = plt.colorbar(scatter,orientation='horizontal')
cbar.set_label("E$_{abs,630nm}$")
ax2.set_ylabel('Mass ratio of X aerosol species to BC')
ax2.set_xlabel('RH (%)')
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.15),ncol=3)
ax2.set_xlim(39,80)

ax = ax2.twinx()
ax.scatter(
    centroids.loc[cluster_alto, 'RH'],
    centroids.loc[cluster_alto, 'Eabs'],
    c='blue',
    s=300,
    marker='X',
    label='Centroides',edgecolor='white'
)
ax.set_ylabel("")
ax.set_yticks([])

ax = ax2.twinx()
ax.scatter(
    centroids.loc[cluster_bajo, 'RH'],
    centroids.loc[cluster_bajo, 'Eabs'],
    c='red',
    s=300,
    marker='X',
    label='Centroides',edgecolor='white'
)

ax.set_ylim(1,6.3)
ax.set_ylabel("")
ax.set_yticks([])

# %% ------> Kmeans cluster: Eabs, RH, Mass ratios of AMS aerosols species ------###

#vars_cluster = plume[['Eabs', 'RH', 'Ratio_OA_BC', 'Ratio_SIA_BC']].dropna()
vars_cluster = plume[['Eabs', 'RH', 'Ratio_NRPM1_BC']].dropna()

orig_map=plt.cm.get_cmap('coolwarm')
reversed_map = orig_map.reversed()

scaler = StandardScaler()
X = scaler.fit_transform(vars_cluster)


##----OPTION A----##
kmeans = KMeans(n_clusters=2, random_state=0, n_init=20,max_iter=300, tol=1e-4)#, random_state=42)
clusters = kmeans.fit_predict(X)

plume.loc[vars_cluster.index, 'cluster'] = clusters

# inertia = []
# K = range(1,7)

# for k in K:
#     km = KMeans(n_clusters=k, random_state=42)
#     km.fit(X)
#     inertia.append(km.inertia_)

# plt.plot(K, inertia, 'o-')
# plt.xlabel('Número de clusters')
# plt.ylabel('Inercia')

##----OPTION B----## Clustering jerárquico (muy usado en aerosoles),  Te permite ver relaciones entre variables y decidir el número de clusters después.
# agg = AgglomerativeClustering(n_clusters=2, linkage='ward')
# plume.loc[vars_cluster.index, 'cluster'] = agg.fit_predict(X)#plume['cluster'] = agg.fit_predict(X)
# ##plume['cluster'].value_counts(dropna=False)

# Z = linkage(X, method='ward')
# dendrogram(Z)

# df_plot = plume.loc[vars_cluster.index].copy()
# df_plot['cluster'] = df_plot['cluster'].astype(int)
# vars = ['Eabs', 'RH', 'Ratio_OA_BC', 'Ratio_SIA_BC']

# for v in vars:
#     plt.figure(figsize=(4,3))
#     sns.boxplot(x='cluster', y=v, data=df_plot)
#     plt.title(v)
# df_plot.groupby('cluster')[vars].mean()

# ##---OPTION C-----## más físico, Mejor si los clusters se solapan y no son esféricos.
# gmm = GaussianMixture(n_components=2, random_state=42)
# clusters = gmm.fit_predict(X)

# plume.loc[vars_cluster.index, 'cluster'] = clusters

# ###---OPTION D----### si sospechas transiciones o mezclas, Muy útil si hay transiciones o puntos atípicos. si los clusters no son esféricos o hay puntos de transición entre plumas.
# db = DBSCAN(eps=0.6, min_samples=8)
# clusters = db.fit_predict(X)

# plume.loc[vars_cluster.index, 'cluster'] = clusters

#### ---plotting-----##

centroids = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=vars_cluster.columns
)
print(centroids)#plume.groupby('cluster').mean()


cluster_alto = centroids[['Eabs', 'RH']].mean(axis=1).idxmax()
##print(f"Cluster alto RH / alto Eabs: {cluster_alto}")

cluster_bajo = centroids[['Eabs', 'RH']].mean(axis=1).idxmin()
##print(f"Cluster bajo RH / bajo Eabs: {cluster_bajo}")

vars_cluster = vars_cluster.copy()
vars_cluster['cluster'] = clusters

# sns.pairplot(
#     vars_cluster_plot,
#     vars=[
#         'Eabs',
#         'RH',
#         'Ratio_OA_BC',
#         'Ratio_SIA_BC'
#     ],
#     hue='cluster',
#     diag_kind='kde',
#     corner=True
# )

stop
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})
fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.80, top=0.90, wspace=0.95, hspace=0.25)

plt.scatter(
    vars_cluster['RH'],
#    vars_cluster['Ratio_NRPM1_BC'],
    vars_cluster['Ratio_OA_BC'],
    c=vars_cluster['cluster'] == cluster_alto,
    cmap=reversed_map,
    alpha=0.6,
    marker='o'
)

plt.scatter(
    vars_cluster['RH'],
    vars_cluster['Ratio_SIA_BC'],
    c=vars_cluster['cluster'] == cluster_alto,
    cmap=reversed_map,
    alpha=0.6,
    marker='s'
)

ax2.set_xlabel("RH (%)")
ax2.set_xlim(39,80)
ax2.set_ylabel('X / BC mass ratio')

ax = ax2.twinx()
ax.scatter(
    centroids['RH'],#.loc[cluster_alto, 'RH'],
    centroids['Eabs'],#.loc[cluster_alto, 'Eabs'],
    c='black',
    s=150,
    marker='X',
    label='Centroides'
)
ax.set_ylim(1,6.3)
ax.set_ylabel("E$_{abs,630nm}$")


# ### -----------figure 2~#### Crear una malla en el espacio RH–Eabs
x_min, x_max = 39, 80
y_min, y_max = 1, 6.3

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]

# Asignar cada punto de la malla al centroide más cercano
Z = pairwise_distances_argmin(
    grid,
    centroids[['RH', 'Eabs']].values
)
Z = Z.reshape(xx.shape)

fig2, ax2 = plt.subplots(figsize=(2.6, 2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90)

# Fondo coloreado por cluster
ax2.contourf(
    xx, yy, Z,
    alpha=0.25,
    cmap="coolwarm"
)

# Puntos
ax2.scatter(
    vars_cluster['RH'],
    vars_cluster['Eabs'],
    c=vars_cluster['cluster'],
    cmap="coolwarm",
    alpha=0.6
)

# Centroides
ax2.scatter(
    centroids['RH'],
    centroids['Eabs'],
    c='black',
    s=50,
    marker='X',
    label='Centroides'
)

ax2.set_xlim(39, 80)
ax2.set_ylim(1, 6.3)
ax2.set_xlabel("RH (%)")
ax2.set_ylabel("E$_{abs,630nm}$")


# fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
# plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

# sc = plt.scatter(
#     vars_cluster['RH'],
#     vars_cluster['Eabs'],
#     s=vars_cluster['Ratio_NRPM1_BC']*10,#vars_cluster['Ratio_OA_BC']*50,   # tamaño
#     c=vars_cluster['cluster'] == cluster_alto,#vars_cluster['Ratio_SIA_BC'],     # color
#     cmap=reversed_map,
#     alpha=0.6
# )

# plt.scatter(
#     centroids['RH'],
#     centroids['Eabs'],
#     c='black',
#     s=25,
#     marker='X',
#     label='Centroides'
# )

# plt.xlabel('Eabs')
# plt.ylabel('RH')
# plt.colorbar(sc, label='Inorganic aerosols BC')

# fig, ax = plt.subplots(1, 2, figsize=(12,5))

# sc = ax[0].scatter(
#     plume['RH'], plume['Ratio_OA_BC'],
#     c=plume['cluster'], cmap='tab10'
# )
# ax[0].set_xlabel('RH (%)')
# ax[0].set_ylabel('ΔOA / ΔBC')

# ax[1].scatter(
#     plume['RH'], plume['Ratio_SIA_BC'],
#     c=plume['cluster'], cmap='tab10'
# )
# ax[1].set_xlabel('RH (%)')
# ax[1].set_ylabel('ΔSIA / ΔBC')

# plt.colorbar(sc, label='Cluster')
# %% Principal component analysis PCA ###

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print('Varianza explicada:', pca.explained_variance_ratio_)
print('Varianza acumulada:', pca.explained_variance_ratio_.sum())

df_pca = pd.DataFrame(
    X_pca,
    columns=['PC1', 'PC2'],
    index=vars_cluster.index
)

df_pca['cluster'] = clusters

centroids_pca = pca.transform(kmeans.cluster_centers_)

features = ['Eabs', 'RH', 'Ratio_OA_BC', 'Ratio_SIA_BC']
#features = ['Eabs', 'RH', 'Ratio_NRPM1_BC']


X = scaler.fit_transform(plume[features].dropna())

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

loadings = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=features
)


plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})

fig2, ax = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

colors = ['#d62728','#1f77b4']  # rojo / azul (color-blind safe)
labels = ['RH$_{low}$','RH$_{high}$']

for c in sorted(df_pca['cluster'].unique()):
    subset = df_pca[df_pca['cluster'] == c]
    ax.scatter(
        subset['PC1'],
        subset['PC2'],
        s=20,
        alpha=0.6,
        color=colors[c],
        label=labels[c]
        #label=f'Cluster {c}'
    )

# centroides
ax.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    c='black',
    s=120,
    marker='X',
    label='Centroids'
)

# loadings (flechas discretas)
scale = 2.5
for var in loadings.index:
    ax.arrow(
        0, 0,
        loadings.loc[var, 'PC1'] * scale,
        loadings.loc[var, 'PC2'] * scale,
        color='gray',
        alpha=0.7,
        head_width=0.05,
        length_includes_head=True
    )
    ax.text(
        loadings.loc[var, 'PC1'] * scale * 1.1,
        loadings.loc[var, 'PC2'] * scale * 1.1,
        var,
        fontsize=9,
        color='gray'
    )

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')

ax.legend(frameon=False)
ax.grid(True, linestyle='--', alpha=0.4)


# %% -----------> Eabs test with RH -------###

# ===============================
# Datos
# ===============================

df = plume[['Eabs', 'RH']].dropna()
Eabs = df['Eabs'].values
RH = df['RH'].values

# RH = plume['RH']          # eje X
# Eabs = plume['Eabs']      # eje y
data = pd.DataFrame({'RH': RH, 'Eabs': Eabs})

###----- To test cuantos clusters -----###

#data = list(zip(Eabs, RH))
# inertias = []

# for i in range(1,11):
#     kmeans = KMeans(n_clusters=i)
#     kmeans.fit(data)
#     inertias.append(kmeans.inertia_)

scaler = StandardScaler()
#scaled_features = scaler.fit_transform(data)
X = scaler.fit_transform(data[['RH','Eabs']])

# kmeans_kwargs = {
#      "init": "random",
#      "n_init": 20,
#      "max_iter": 300,
#      "random_state": 0,#42
#  }

# sse = []
# for k in range(1, 11):
#      kmeans = KMeans(n_clusters=k, **kmeans_kwargs)
#      kmeans.fit(scaled_features)
#      sse.append(kmeans.inertia_)

# fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
# plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
# #plt.plot(range(1,11), inertias, marker='o')
# plt.plot(range(1, 11), sse)
# ##plt.title('Elbow method')
# plt.xlabel('Number of clusters')
# plt.ylabel('SSE')


# silhouette_coefficients = []
# # Notice you start at 2 clusters for silhouette coefficient
# for k in range(2, 11):
#      kmeans = KMeans(n_clusters=k, **kmeans_kwargs)
#      kmeans.fit(scaled_features)
#      score = silhouette_score(scaled_features, kmeans.labels_)
#      silhouette_coefficients.append(score)

# fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
# plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
# #plt.style.use("fivethirtyeight")
# plt.plot(range(2, 11), silhouette_coefficients)
# plt.xticks(range(2, 11))
# ax2.set_xlabel("Number of Clusters")
# ax2.set_ylabel("Silhouette Coefficient")


# ===============================
# Clustering K-means
# ===============================
#kmeans = KMeans(n_clusters=2, random_state=0)
kmeans = KMeans(n_clusters=2, random_state=0, n_init=20,max_iter=300, tol=1e-4)
data['cluster'] = kmeans.fit_predict(X)#(data[['RH','Eabs']])

##centroids = kmeans.cluster_centers_
###---> Centroides en escala estandarizada
cent_scaled = kmeans.cluster_centers_

###--->Volver a la escala original
centroids = scaler.inverse_transform(cent_scaled)
print(centroids)
# ===============================
# Identificar cuál cluster es “alto RH / alto Eabs”
# ===============================
# El cluster cuyo centro tenga menor RH será el ROJO (Cluster 1)
cluster_high = np.argmax(centroids[:, 0])    # índice del cluster con RH mayor
cluster_low  = 1 - cluster_high

data['cluster_color'] = data['cluster'].map({
    cluster_high: 'blue',
    cluster_low: 'red'
})

# ===============================
# Gráfico
# ===============================
# fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
# plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
# plt.scatter(data['Eabs'], data['RH'], c=data['cluster_color'], alpha=0.3, s=20)
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})
fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

# # Crear máscaras
# rh_high = data['RH'] >= 60
# rh_low  = data['RH'] < 60

# Graficar cada grupo con su etiqueta
# plt.scatter(data['Eabs'][rh_high], data['RH'][rh_high],
#             c=data['cluster_color'][rh_high], alpha=0.3, s=20, label='RH ≥ 60%')

# plt.scatter(data['Eabs'][rh_low], data['RH'][rh_low],
#             c=data['cluster_color'][rh_low], alpha=0.3, s=20, label='RH < 60%')

# plt.scatter(data['RH'][rh_high], data['Eabs'][rh_high],
#             c=data['cluster_color'][rh_high], alpha=0.3, s=20, label='RH ≥ 60%')

# plt.scatter(data['RH'][rh_low], data['Eabs'][rh_low],
#             c=data['cluster_color'][rh_low], alpha=0.3, s=20, label='RH < 60%')

plt.scatter(data['RH'], data['Eabs'], c=data['cluster_color'], alpha=0.3, s=20)

plt.scatter(centroids[:, 0], centroids[:, 1], c=['black'], marker='X', s=150,label='centroids')

plt.ylabel("E$_{abs,630nm}$")
plt.xlabel("RH (%)")
ax2.set_xlim(39,80)
ax2.set_ylim(1,6.3)
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.18),ncol=3)
#plt.title("Clustering K-means en 2 grupos")
# plt.grid(True)
# plt.show()

# ===============================
# Prueba estadística (t-test)
# ===============================
E_high = data.loc[data['cluster']==cluster_high, 'Eabs']
E_low  = data.loc[data['cluster']==cluster_low, 'Eabs']

tstat, pvalue = ttest_ind(E_high, E_low, equal_var=False)

print("=== Prueba t (Welch) ===")
print(f"t = {tstat:.3f},  p = {pvalue:.3e}")
if pvalue < 0.05:
    print("Diferencia significativa: Eabs del Cluster Rojo > Cluster Azul")
else:
    print("No hay diferencia significativa")

# ===============================
# ANOVA (opcional)
# ===============================
F, p_anova = f_oneway(E_high, E_low)
print("\n=== ANOVA ===")
print(f"F = {F:.3f}, p = {p_anova:.3e}")


# %% ####-------------------------------- correlation of species--------------------------------------####

MAC_ref = plume_tresholds[0]['MAC'].quantile(0.5)

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})
# fig2, ax2 = plt.subplots(figsize=(5,2.8))#3,3.8
# plt.subplots_adjust(left=0.12, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)
# twin = ax2.twinx()

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

# 1) Reunimos todos los valores
x_all = []
y_all = []

#for df_plume in plume_tresholds:
#MAC_ref = df_plume['MAC'].quantile(0.5)
x = plume['NH4_consumido']#df_plume["MAC"] / MAC_ref
y = plume["NH4"]#
# print(len(x[x<1]))
# print(len(x[x>1]))
# print('------')
mask = ~np.isnan(x) & ~np.isnan(y)
x_all.extend(x[mask])
y_all.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)

# 2) Dibujar con regplot -> banda incluida
r_value = stats.linregress(x_all, y_all).rvalue

sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',  # Cambia la forma del punto
    scatter_kws=dict(color=".3", alpha=0.6, s=12),  # tamaño y transparencia
    line_kws=dict(color="red", linewidth=2),
    label=rf"$Pearson\ Coefficient\ R = {abs(r_value):.2f}$"
)#            label="Tendencia Global con banda")

# sns.regplot(
#     x=x_all,
#     y=y_all,
#     ax=ax2,
#     marker='s',
#     scatter_kws=dict(color=".3", alpha=0.6, s=12),
#     fit_reg=False  # 🔴 No dibujar la línea automática
# )

# # 🔵 Regresión forzada al origen: y = m*x
# m = np.sum(x_all * y_all) / np.sum(x_all**2)

# # Dibujar la línea
# x_range = np.linspace(min(x_all), max(x_all), 100)
# ax2.plot(x_range, m * x_range, color="red", linewidth=2,
#          label=rf"$Forced\ Origin\ Slope = {m:.2f}$")

# Puedes añadir el coeficiente R si quieres
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.18))
ax2.set_ylabel('E$_{abs,630nm}$')#
ax2.set_ylim(1,6.3)
ax2.set_xlabel('ΔOA/ΔSO$_{4}$$^{2-}$')#ΔOA/ΔBC


stop

    #print(round(MAC_ref,2))
    #print(round(z.quantile(0.75),2))

    #sc=ax2.scatter(x, y, s=25, c=z, cmap='jet',vmin=z.quantile(0.25), vmax=z.quantile(0.75))#vmin=0,vmax=2.5
    #ax2.plot(x,y,'.g')

fig2, ax2 = plt.subplots(figsize=(5,2.8))#3,3.8
plt.subplots_adjust(left=0.12, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)

for df_plume, df_mixing in zip(plume_tresholds, resultados_plume):
    #MAC_ref = df_plume['MAC'].quantile(0.5)
    x = df_plume["Age"]
    y = df_plume["MAC"] / MAC_ref
    color = df_plume['RH']
    size = df_plume['Ratio_OA_SIA'] * 50   # multiplicador para ajustar tamaño visual

    scatter = plt.scatter(x, y, c=color, s=size, alpha=0.7, cmap='jet_r',vmin=color.quantile(0.25), vmax=color.quantile(0.75))

cbar = plt.colorbar(scatter)
cbar.set_label("RH (%)")
sizes_legend = [0.5, 1.0, 2.0]   # puedes ajustar valores
# for s in sizes_legend:
#     plt.scatter([], [], c='gray', alpha=0.6, s=s*50, label=f"{s}")

ax2.set_ylim(0,2.95)
ax2.set_ylabel('ΔMAC$_{BC,630nm}$')#('E$_{abs,630nm}$')
ax2.set_xlabel('Plmue age (hours)')
#legend_handles = [plt.scatter([], [], c='black', s=s*50, alpha=0.6) for s in sizes_legend]
legend_handles = [
    plt.scatter([], [], facecolors='none', edgecolors='black', s=s*50, alpha=0.8)
    for s in sizes_legend
]

ax2.legend(legend_handles,
          [f"{s}" for s in sizes_legend],     # solo los números
          title="ΔOA/ΔSIA",                     # aparece solo una vez aquí
          frameon=False,                      # sin caja
          fontsize=7.5,                         # texto reducido
          title_fontsize=7.8,
          loc='center left',
          bbox_to_anchor=(1.19, 0.5)          # desplaza para que no choque con la barra de color
          )


# ax2.plot([1.9,5,10,16], mean_MAC1_RH, color='blue', label='RH >= 60%', linewidth=2)
# ax2.plot([1.9,5,10,16], mean_MAC2_RH, color='red', label='RH < 60%', linewidth=2)
    #twin.plot(x,df_plume["Ratio_SIA_BC"], '.m')

# cbar = plt.colorbar(sc, ax=ax2, ticks=np.arange(len(flight_labels)))
# cbar.set_label('Flight number')#, fontsize=12)
# cbar.set_ticklabels(flight_labels)

#ax2.axhline(y=2.5, color='black', linestyle='--', linewidth=1.5)

# ax2.set_ylabel('ΔMAC$_{BC,630nm}$')
# ax2.set_xlabel('Plmue age (hours)')
# # cbar = plt.colorbar(sc)
# # cbar.set_label('ΔOA/ΔSIA')#('RH (%)')#'ΔOA/ΔBC')



fig2, ax2 = plt.subplots(figsize=(5,2.8))#3,3.8
plt.subplots_adjust(left=0.15, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)
#sc=ax2.scatter(plume['SO4'], plume['Org'], s=25, c=plume['Eabs'], cmap='jet',vmin=plume['Eabs'].quantile(0.25), vmax=plume['Eabs'].quantile(0.75))
sc=ax2.scatter(plume['BC_STP'], plume['ABS_R'], s=25, c=plume['Eabs'], cmap='jet',vmin=plume['Eabs'].min(), vmax=plume['Eabs'].max())
ax2.set_ylabel('OA (µg m$^{-3}$)')
ax2.set_xlabel('SO$_{4}$ (µg m$^{-3}$)')
cbar = plt.colorbar(sc)
cbar.set_label('E$_{abs,630nm}$')#('RH (%)')#'ΔOA/ΔBC')
ax2.set_ylim(0.5,3.8)

# ax2.axhline(y=2.5, color='black', linestyle='--', linewidth=0.5)

# # ax2.axhline(y=2, color='black', linestyle='--', linewidth=0.5)
# # ax2.axhline(y=1, color='black', linestyle='--', linewidth=0.5)
# # ax2.axhline(y=3, color='black', linestyle='--', linewidth=0.5)

# ax2.set_ylim(0.5,6.13)


x = plume['Age']
y = plume['Eabs']
color = plume['RH']
size = plume['Ratio_OA_SO4'] * 80   # multiplicador para ajustar tamaño visual

fig2, ax2 = plt.subplots(figsize=(5,2.8))#3,3.8
plt.subplots_adjust(left=0.12, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)

scatter = plt.scatter(x, y, c=color, s=size, alpha=0.7, cmap='jet_r',vmin=color.quantile(0.25), vmax=color.quantile(0.75))
cbar = plt.colorbar(scatter)
cbar.set_label("RH (%)")

sizes_legend = [0.5, 1.0, 2.0]   # puedes ajustar valores
# for s in sizes_legend:
#     plt.scatter([], [], c='gray', alpha=0.6, s=s*50, label=f"{s}")


ax2.set_ylabel('E$_{abs,630nm}$')
ax2.set_xlabel('Plmue age (hours)')
legend_handles = [
    plt.scatter([], [], facecolors='none', edgecolors='black', s=s*50, alpha=0.8)
    for s in sizes_legend
]

ax2.legend(legend_handles,
          [f"{s}" for s in sizes_legend],     # solo los números
          title="ΔOA/ΔSO$_{4}$$^{2-}$",                     # aparece solo una vez aquí
          frameon=False,                      # sin caja
          fontsize=7.5,                         # texto reducido
          title_fontsize=7.8,
          loc='center left',
          bbox_to_anchor=(1.19, 0.5)          # desplaza para que no choque con la barra de color
          )

ax2.set_ylim(0.5,6.2)
ax2.set_xlim(2,14.54)

# # %% ###

# fig, ax2 = plt.subplots(figsize=(7,5))

# #for df_plume in plume_tresholds:

# xerr = plume['Eabs'].std()
# yerr = plume['RH'].std()


# # === Tu scatter con barras de error ===
# ax2.errorbar(
#     plume['Eabs'],
#     plume['RH'],
#     xerr=xerr,
#     yerr=yerr,
#     fmt='o',
#     capsize=4,
#     markersize=5,
# #    label='Datos'
#     alpha=0.3,
# #        color='black'
# )


# df = plume[['Eabs', 'RH']].dropna()

# x = df['Eabs'].values
# y = df['RH'].values


# # Línea desde 0 hasta el máximo valor de Eabs
# # Pendiente m tal que y = m*x
# m = np.sum(x * y) / np.sum(x**2)

# x_line = np.linspace(0, x.max(), 200)
# y_line = m * x_line

# ax2.plot(x_line, y_line, 'r-', label=f'Regresión (forzada a 0), m={m:.3f}')

# # === Estética ===
# ax2.set_xlabel("Eabs")
# ax2.set_ylabel("RH")


# # # === REGRESIÓN LINEAL: y = m*x + b ===
# # m, b = np.polyfit(x, y, 1)

# # # Línea para graficar
# # x_line = np.linspace(x.min(), x.max(), 200)
# # y_line = m * x_line + b

# # fig, ax2 = plt.subplots(figsize=(7,5))

# # # plot con barras de error
# # ax2.errorbar(plume['Eabs'], plume['RH'], xerr=xerr, yerr=yerr, fmt='o', capsize=4)

# # # agregar línea de regresión
# # ax2.plot(x_line, y_line, 'r-', label=f'Regresión: y = {m:.3f} x + {b:.3f}')

# # ax2.set_xlabel("Eabs")
# # ax2.set_ylabel("RH")
# # ax2.legend()

# name_var = 'Age'#'Age'

# plume_tresholds_Eabs = Split_time_of_transport_by_tresholds(plume,name_var)

# RH_median = []
# RH_err25 = []
# RH_err75 = []

# Eabs_median = []
# Eabs_err25 = []
# Eabs_err75 = []

# for df in plume_tresholds_Eabs:

#     # RH
#     ratio, err25, err75 = get_median_and_error(df, 'RH')
#     RH_median.append(ratio)
#     RH_err25.append(err25)
#     RH_err75.append(err75)

#     # Eabs
#     ratio, err25, err75 = get_median_and_error(df, 'Age')
#     Eabs_median.append(ratio)
#     Eabs_err25.append(err25)
#     Eabs_err75.append(err75)

# RH_median = np.array(RH_median)
# RH_err = np.array([RH_err25, RH_err75])  # [inf, sup]

# Eabs_median = np.array(Eabs_median)
# Eabs_err = np.array([Eabs_err25, Eabs_err75])  # [inf, sup]

# plt.figure(figsize=(7,5))

# plt.errorbar(
#     Eabs_median,               # eje X
#     RH_median,                 # eje Y
#     xerr=Eabs_err,             # barras de error en X
#     yerr=RH_err,               # barras de error en Y
#     fmt='o',
#     capsize=4,
#     ecolor='gray',
#     markersize=6,
# )

# plt.xlabel("Eabs (mediana)")
# plt.ylabel("Humedad Relativa RH (mediana)")
# plt.title("Relación entre Eabs y RH con barras de error")
# plt.grid(True)
# plt.tight_layout()
# plt.show()

# %% #### Linear regression tresholds

# stop
# fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
# plt.subplots_adjust(left=0.15, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
# twin = ax2.twinx()

# ax2.plot(plume['Age'][plume['RH']>=60],plume['Eabs'][plume['RH']>=60],'.b')
# ax2.plot(plume['Age'][plume['RH']<60],plume['Eabs'][plume['RH']<60],'.r')
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})


fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.15, bottom=0.22, right=0.90, top=0.90)

x_all = []
y_all = []

x = plume['Age'][plume['RH']>=60]   # CORREGIDO
y = plume['Eabs'][plume['RH']>=60]  # CORREGIDO

# x = plume['Age'][(plume['RH']>=60) & (plume['Ratio_OA_SO4']>=0.8)]
# y = plume['Eabs'][(plume['RH']>=60) & (plume['Ratio_OA_SO4']>=0.8)]

mask = ~np.isnan(x) & ~np.isnan(y)
x_all.extend(x[mask])
y_all.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)

res = stats.linregress(x_all, y_all)
m = res.slope
b = res.intercept
r_value = res.rvalue

label = (
    "RH >= 60%\n"                                  # Línea 1: descripción del grupo / color
    + rf"$y = {m:.2f} x + {b:.2f}\ Pearson\ Coefficient\ R = {abs(r_value):.2f} $"#rf"$y = {m:.2f}x + {b:.2f}$"              # Línea 2: modelo
#    + rf"$R = {abs(r_value):.2f}$"                # Línea 3: coeficiente
)

sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',
    scatter_kws=dict(color="blue", alpha=0.3, s=12),
    line_kws=dict(color="blue", linewidth=2),
    label=label)#f'Regresión: y = {m:.3f} x + {b:.3f}'


x_all = []
y_all = []

x = plume['Age'][plume['RH']<60]
y = plume['Eabs'][plume['RH']<60]

# x = plume['Age'][(plume['RH']<60) & (plume['Ratio_OA_SO4']<0.8)]
# y = plume['Eabs'][(plume['RH']<60) & (plume['Ratio_OA_SO4']<0.8)]


mask = ~np.isnan(x) & ~np.isnan(y)
x_all.extend(x[mask])
y_all.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)

res = stats.linregress(x_all, y_all)
m = res.slope
b = res.intercept
r_value = res.rvalue

label = (
    "RH < 60%\n"                                  # Línea 1: descripción del grupo / color
    + rf"$y = {m:.2f} x + {b:.2f}\ Pearson\ Coefficient\ R = {abs(r_value):.2f} $"#rf"$y = {m:.2f}x + {b:.2f}$"              # Línea 2: modelo
#    + rf"$R = {abs(r_value):.2f}$"                # Línea 3: coeficiente
)

sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',  # Cambia la forma del punto
    scatter_kws=dict(color="red", alpha=0.3, s=12),  # tamaño y transparencia
    line_kws=dict(color="red", linewidth=2),
    label=label#rf"$y = {m:.2f} x + {b:.2f}\ Pearson\ Coefficient\ R = {abs(r_value):.2f} $"
)#  
ax2.legend(fontsize=7.5, ncol=3,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.30))
ax2.set_ylabel('E$_{abs,630nm}$')
ax2.set_xlabel('Plume age (hours)')#ΔOA/ΔBC

stp

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.15, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

x_all = []
y_all = []

x_all_RH_low = []
y_all_RH_low = []

MAC_ref = plume_tresholds[0]['MAC'].quantile(0.5)

for df_plume in plume_tresholds:
    x = df_plume['Age'][df_plume['RH']>=60]
    y = df_plume["MAC"][df_plume['RH']>=60] / MAC_ref
    
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_all.extend(x[mask])
    y_all.extend(y[mask])

    x = df_plume['Age'][df_plume['RH']<60]
    y = df_plume["MAC"][df_plume['RH']<60] / MAC_ref
    
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_all_RH_low.extend(x[mask])
    y_all_RH_low.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)
x_all_RH_low = np.array(x_all_RH_low)
y_all_RH_low = np.array(y_all_RH_low)

# 2) Dibujar con regplot -> banda incluida
r_value = stats.linregress(x_all, y_all).rvalue
sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',
    scatter_kws=dict(color="blue", alpha=0.3, s=12),
    line_kws=dict(color="blue", linewidth=2),
    label=rf"$Pearson\ Coefficient\ R = {abs(r_value):.2f}$")


r_value = stats.linregress(x_all_RH_low, y_all_RH_low).rvalue
sns.regplot(
    x=x_all_RH_low,
    y=y_all_RH_low,
    ax=ax2,
    marker='s',  # Cambia la forma del punto
    scatter_kws=dict(color="red", alpha=0.3, s=12),  # tamaño y transparencia
    line_kws=dict(color="red", linewidth=2),
    label=rf"$Pearson\ Coefficient\ R = {abs(r_value):.2f}$"
)#  

MACBCore = [5.3,5.4,5.4,5.2]#[5.277058541720637, 5.225487354768791, 5.4640387800897425, 5.681320042395831]
intervals = [0,1,2,3]
deltaMACBCcore = []

for i in intervals:
    deltaMACBCcore.append(MACBCore[i]/MACBCore[0])

intervals = [3,5,7,9]
ax2.plot(intervals, deltaMACBCcore,'^k', label='MAC$_{bare,BC}$', markersize=5)#linewidth=1.5,
ax2.set_ylabel('ΔMAC$_{BC,630nm}$')
ax2.set_xlabel('Plume age (hours)')#ΔOA/ΔBC
ax2.set_ylim(0,2.9)
ax2.set_xlim(1.35,15)#(2,15)
ax2.legend(fontsize=7.5, ncol=3,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.18))

# %%----------------------- Mixing state without aging time instead ratio OA/BC and RH% -----------###
dfs_mixing = [F26, F28, F29, F30, F32, F33, F34_hg, F35, F36_hg]
treshold = 2.5
tolerancia = pd.Timedelta(seconds=1)#
#tolerancia = pd.Timedelta(minutes=1)#

# df1=plume[(plume['RH']>=60) & (plume['Ratio_OA_SO4']>=0.8)]
# df2=plume[(plume['RH']<60) & (plume['Ratio_OA_SO4']<0.8)]

df1=plume[plume['RH']>=60]
df2=plume[plume['RH']<60]


# Lista para almacenar los nuevos dataframes
intervalos_plume = [df1, df2]
resultados_plume = []

# Iterar sobre cada intervalo
for intervalo in intervalos_plume:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:## ------------------------> Mixing
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume.append(df_resultado)
    


fracciones_HC_plume = []
fracciones_LC_plume = []

# Calcular fracciones en un loop
for df in resultados_plume:
    # Filtrar por el treshold
    df_HC = df[df['deltat'] >= treshold]
    df_LC = df[df['deltat'] < treshold]
    
    # Calcular el total de registros
    total_registros = len(df_HC) + len(df_LC)
    
    # Calcular y almacenar las fracciones
    fracciones_HC_plume.append(len(df_HC) / total_registros)
    fracciones_LC_plume.append(len(df_LC) / total_registros)

####---- ---------figura 1--------------###,labels=labels
labels = ['Thickly ', 'Thinly ']
#colores = ["indigo","royalblue","teal",'goldenrod']

colores_por_plot = [['blue','deepskyblue'],
                    ['red','lightcoral'],
    ]
#     ["#808080","#DCDCDC"],    #gray
#     ["#4B0082", "#9A4DFF"],   # Indigo fuerte y claro
#     ["#4169E1", "#87CEFA"],   # Royalblue fuerte y claro
#     ["#008080", "#66CDAA"],   # Teal fuerte y claro
#     ["#DAA520", "#FFD700"]    # Goldenrod fuerte y claro
# ]

fig, ax = plt.subplots(1,2,figsize=(2.8,2.8))
plt.subplots_adjust(wspace=0.5)
sizes=[fracciones_HC_plume[0], fracciones_LC_plume[0]]
ax[0].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#{'size': 'medium'},
              radius=0.95,
              colors=colores_por_plot[0])#,labels=labels)


sizes=[fracciones_HC_plume[1], fracciones_LC_plume[1]]
ax[1].pie(sizes,
              autopct='%.0f%%',
              textprops={'fontsize': 8},#{'size': 'medium'},
              radius=0.95,
              colors=colores_por_plot[1])

ax[0].set_title('RH>=60% and ΔOA/ΔBC>=6',fontsize=7.5)   # ← Título del primer subplot
ax[1].set_title('RH<60% and ΔOA/ΔBC<6',fontsize=7.5) 

fig2, ax1 = plt.subplots(figsize=(3.5,3.5))
plt.subplots_adjust(left=0.25, bottom=0.20, right = 0.90, top=0.9, wspace=0, hspace=0)
#plt.xlim(xmin=-0,xmax=15)
plt.tick_params(axis = 'both', labelsize = 12)
plt.ylabel("Density [-]",size=12)
ax1.legend()
ax1.set_xlabel('ΔT',size=12)
bins = 100
ax1.hist(resultados_plume[1]['deltat'],density=True, bins=bins, histtype='step',lw=2.5, color='red',label='RH<60% & ΔOA/ΔBC<6')
ax1.hist(resultados_plume[0]['deltat'],density=True, bins=bins, histtype='step',lw=2.5, color='blue',label='RH>=60% & ΔOA/ΔBC>=6')
ax1.set_ylim(0, 0.95)
ax1.set_xlim(0,6.5)


# %%----------------------- Mixing state with aging time and RH% -----------###
dfs_mixing = [F26, F28, F29, F30, F32, F33, F34_hg, F35, F36_hg]

dfs_tresholds_higher_RH60 = []
dfs_tresholds_lower_RH60 = []


for df in plume_tresholds:

###------------------------------- RH treshold---------------------###
    df1_treshold = df[df['RH'] >= 60]
    df2_treshold = df[df['RH'] < 60]

    dfs_tresholds_higher_RH60.append(df1_treshold)
    dfs_tresholds_lower_RH60.append(df2_treshold)


x = [1,2,3,4]
intervalos = ['3h','5h','7h','9h']


tolerancia = pd.Timedelta(seconds=1)#
#tolerancia = pd.Timedelta(minutes=1)#


# Lista para almacenar los nuevos dataframes
resultados_plume1 = []
resultados_plume2 = []

# Iterar sobre cada intervalo
for intervalo in dfs_tresholds_higher_RH60:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume1.append(df_resultado)
    


# Iterar sobre cada intervalo
for intervalo in dfs_tresholds_lower_RH60:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume2.append(df_resultado)
    



umbral = 2.5

# Guarda TODAS las fracciones individuales
fracciones_plume1_ind = []
fracciones_plume2_ind = []

# Valores promedio por intervalo
fracciones_plume1_mean = []
fracciones_plume2_mean = []

# Desviación estándar para barras de error
fracciones_plume1_std = []
fracciones_plume2_std = []


x = [3, 5, 7, 9]
offset = 0.20
subsample_size = 200
umbral = 2.5

def procesar_plume_SEM(resultados):
####----> Standard Error of the Mean -> muesta la incertidumbre de la media, no la dispersión de los datos
    fracciones_sub = []
    fracciones_mean = []
    fracciones_sem  = []

    for df in resultados:
        grupos = [df[i:i+subsample_size] for i in range(0, len(df), subsample_size)]
        fracs = [(g['deltat'] > umbral).mean() for g in grupos]

        fracciones_sub.append(fracs)
        fracciones_mean.append(np.mean(fracs))
        fracciones_sem.append(np.std(fracs) / np.sqrt(len(fracs)))

    return fracciones_sub, np.array(fracciones_mean), np.array(fracciones_sem)

# Procesar plume1 y plume2
sub1, mean1, sem1 = procesar_plume_SEM(resultados_plume1)
sub2, mean2, sem2 = procesar_plume_SEM(resultados_plume2)

fig, ax = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90)

# Cruces plume1
for i, fracs in enumerate(sub1):
    ax.scatter(np.array([x[i]]*len(fracs)) - offset,
               fracs, marker='x', color='blue', alpha=0.10)#, s = 18)

# SEM plume1
ax.errorbar(np.array(x) - offset, mean1,
            yerr=sem1, fmt='o', color='blue', capsize=4, markersize = 4)

# Cruces plume2
for i, fracs in enumerate(sub2):
    ax.scatter(np.array([x[i]]*len(fracs)) + offset,
               fracs, marker='x', color='red', alpha=0.10)#, s = 18)

# SEM plume2
ax.errorbar(np.array(x) + offset, mean2,
            yerr=sem2, fmt='o', color='red', capsize=4, markersize = 4)

plt.ylim(0.1,0.45)
plt.ylabel('Number fraction of thickly-coated BC')#("Número fracción de BC thick (Δt > 2.5)")
plt.xlabel("Plume age (hours)")


stop

x = [3, 5, 7, 9]
offset = 0.20
subsample_size = 200
umbral = 2.5
Nboots = 2000   # número de bootstrap

def procesar_plume_bootstrap(resultados):
    fracciones_sub = []
    fracciones_mean = []
    fracciones_low  = []
    fracciones_high = []

    for df in resultados:

        # Crear subgrupos
        grupos = [df[i:i+subsample_size] for i in range(0, len(df), subsample_size)]
        fracs = [(g['deltat'] > umbral).mean() for g in grupos]

        # Guardar fracciones individuales (cruces)
        fracciones_sub.append(fracs)

        # Media original
        fracciones_mean.append(np.mean(fracs))

        # ---------------------------
        # Bootstrap
        # ---------------------------
        boots = []
        for _ in range(Nboots):
            sample = np.random.choice(fracs, size=len(fracs), replace=True)
            boots.append(np.mean(sample))

        fracciones_low.append(np.percentile(boots, 2.5))
        fracciones_high.append(np.percentile(boots, 97.5))

    return (fracciones_sub,
            np.array(fracciones_mean),
            np.array(fracciones_low),
            np.array(fracciones_high))

# Procesar plume1 y plume2
sub1, mean1, low1, high1 = procesar_plume_bootstrap(resultados_plume1)
sub2, mean2, low2, high2 = procesar_plume_bootstrap(resultados_plume2)

# Barras de error (asimétricas)
lower_err1 = mean1 - low1
upper_err1 = high1 - mean1

lower_err2 = mean2 - low2
upper_err2 = high2 - mean2

fig, ax = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90)

# Cruces plume1
for i, fracs in enumerate(sub1):
    ax.scatter(np.array([x[i]]*len(fracs)) - offset,
               fracs, marker='x', color='blue', alpha=0.15)

# Bootstrap plume1
ax.errorbar(np.array(x) - offset, mean1,
            yerr=[lower_err1, upper_err1],
            fmt='o', color='blue', capsize=4)

# Cruces plume2
for i, fracs in enumerate(sub2):
    ax.scatter(np.array([x[i]]*len(fracs)) + offset,
               fracs, marker='x', color='red', alpha=0.15)

# Bootstrap plume2
ax.errorbar(np.array(x) + offset, mean2,
            yerr=[lower_err2, upper_err2],
            fmt='o', color='red', capsize=4)

ax.set_xlabel("Intervalo (h)")
ax.set_ylabel("Fracción (deltat > 2.5)")
ax.set_ylim(0, 1)
plt.show()








stop
for df_res in resultados_plume1:
    if len(df_res) > 0:
        fracs = (df_res['deltat'] > umbral).astype(int)
        fracciones_plume1_ind.append(fracs)

        fracciones_plume1_mean.append(fracs.mean())
        fracciones_plume1_std.append(fracs.std())
    else:
        fracciones_plume1_ind.append([])
        fracciones_plume1_mean.append(np.nan)
        fracciones_plume1_std.append(np.nan)


for df_res in resultados_plume2:
    if len(df_res) > 0:
        fracs = (df_res['deltat'] > umbral).astype(int)
        fracciones_plume2_ind.append(fracs)

        fracciones_plume2_mean.append(fracs.mean())
        fracciones_plume2_std.append(fracs.std())
    else:
        fracciones_plume2_ind.append([])
        fracciones_plume2_mean.append(np.nan)
        fracciones_plume2_std.append(np.nan)


fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)

x = [3, 5, 7, 9]   # intervalos en horas
offset = 0.2  # separación entre plume1 y plume2

subsample_size = 200
fracciones_sub = []   # cruces
fracciones_mean = []  # puntos grandes
fracciones_std  = []  # barras de error

for df in resultados_plume1:

    # subgrupos del tamaño indicado
    grupos = [df[i:i+subsample_size] for i in range(0, len(df), subsample_size)]

    # fracciones individuales (cruces)
    fracs = []
    for g in grupos:
        f = (g['deltat'] > 2.5).mean()
        fracs.append(f)

    fracciones_sub.append(fracs)
    fracciones_mean.append(np.mean(fracs))
    fracciones_std.append(np.std(fracs))

# cruces (submuestras)
# for i, fracs in enumerate(fracciones_sub):
#     plt.scatter([x[i]]*len(fracs), fracs, marker='x', color='blue', alpha=0.3)

# # punto grande y barras de error
# plt.errorbar(
#     x,
#     fracciones_mean,
#     yerr=fracciones_std,
#     fmt='o',
#     color='blue',
#     markersize=10,
#     capsize=5,
# )


# plume1
for i, fracs in enumerate(fracciones_sub):
    plt.scatter(np.array([x[i]]*len(fracs)) - offset,
                fracs, marker='x', color='blue', alpha=0.15)

plt.errorbar(np.array(x) - offset, fracciones_mean,  yerr=fracciones_std,
             fmt='o', color='blue')


fracciones_sub2 = []   # cruces
fracciones_mean2 = []  # puntos grandes
fracciones_std2  = []  # barras de error

for df in resultados_plume2:

    # subgrupos del tamaño indicado
    grupos = [df[i:i+subsample_size] for i in range(0, len(df), subsample_size)]

    # fracciones individuales (cruces)
    fracs = []
    for g in grupos:
        f = (g['deltat'] > 2.5).mean()
        fracs.append(f)

    fracciones_sub2.append(fracs)
    fracciones_mean2.append(np.mean(fracs))
    fracciones_std2.append(np.std(fracs))


# plume2
for i, fracs in enumerate(fracciones_sub2):
    plt.scatter(np.array([x[i]]*len(fracs)) + offset,
                fracs, marker='x', color='red', alpha=0.15)
plt.errorbar(np.array(x) + offset, fracciones_mean2, yerr=fracciones_std2,
             fmt='o', color='red')


# for i, fracs in enumerate(fracciones_sub2):
#     plt.scatter([x[i]]*len(fracs), fracs, marker='x', color='red', alpha=0.3)

# # punto grande y barras de error
# plt.errorbar(
#     x,
#     fracciones_mean,
#     yerr=fracciones_std,
#     fmt='o',
#     color='red',
#     markersize=10,
#     capsize=5,
# )


plt.ylim(0,0.5)
plt.ylabel('Number fraction of thickly-coated BC')#("Número fracción de BC thick (Δt > 2.5)")
plt.xlabel("Plume age (hours)")
#plt.show()



# stop

# plt.figure(figsize=(7,5))

# # --- Puntos individuales al fondo (cruces) ---
# for i, fracs in enumerate(fracciones_plume1_ind):
#     plt.scatter([x[i]] * len(fracs), fracs, marker='x', color='gray', alpha=0.6)

# # --- Punto grande (promedio) ---
# plt.errorbar(
#     x,
#     fracciones_plume1_mean,
#     yerr=fracciones_plume1_std,
#     fmt='o',
#     color='black',
#     markersize=10,
#     capsize=5,
#     label='RH ≥ 60%'
# )

# # Configuración general
# plt.ylim(0, 1)
# plt.xlabel('t_age (h)')
# plt.ylabel('Fracción de BC con Δt > 2.5')
# plt.legend()
# plt.grid(alpha=0.2)
# plt.show()


# stop

# umbral = 2.5
# fracciones_plume1 = []
# fracciones_plume2 = []

# # Para RH >= 60%
# for df_res in resultados_plume1:
#     if len(df_res) > 0:
#         frac = (df_res['deltat'] > umbral).sum() / len(df_res)
#     else:
#         frac = np.nan
#     fracciones_plume1.append(frac)

# # Para RH < 60%
# for df_res in resultados_plume2:
#     if len(df_res) > 0:
#         frac = (df_res['deltat'] > umbral).sum() / len(df_res)
#     else:
#         frac = np.nan
#     fracciones_plume2.append(frac)

# plt.figure(figsize=(6,4))
# plt.scatter(x, fracciones_plume1, label='RH ≥ 60%')
# plt.scatter(x, fracciones_plume2, label='RH < 60%')

# plt.xlabel('Intervalos (h)')
# plt.ylabel('Fracción Δt > 2.5')
# plt.ylim(0,1)
# plt.legend()
# plt.show()
# %% ---------------------- colinearidad -----------------##
#vars_interes = plume[['Eabs', 'Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC']]
vars_interes = plume[['Eabs', 'Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC']]

corr_matrix = vars_interes.corr(method='pearson')
print(corr_matrix)

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
sns.pairplot(vars_interes)

X = vars_interes.copy()
X = X.dropna()   # VIF no acepta NaNs

vif = pd.DataFrame()
vif["Variable"] = X.columns
vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

print(vif)### VIF = 1 → No colinealidad; VIF 1–5 → Colinealidad moderada; VIF >10 → Colinealidad severa

# %%----------------------- Multiple linear regression to identify species playing a major role in Eabs -----------###

# 1. Seleccionamos columnas de interés
cols = ['Eabs', 'Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC']
#cols = ['Eabs', 'Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC']

df_clean = plume[cols]

# 2. Convertimos a numérico
df_clean = df_clean.apply(pd.to_numeric, errors='coerce')

# 3. Eliminamos filas con NaN
df_clean = df_clean.dropna()

# 4. Definimos X e y
#X = df_clean[['Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC']]
X = df_clean[['Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC']]
y = df_clean['Eabs']

print(len(X), len(y))  # Comprobación


## Variables independientes y dependiente
## X = df[['Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Chl_BC']]
## y = df['Eabs']

# Crear modelo
reg = LinearRegression()

# Ajustar modelo
reg.fit(X, y)

# Coeficientes
print("Intercepto (β0):", reg.intercept_)
print("Coeficientes (β1-β5):", reg.coef_)

####-------------------- Manual stats from MLR------------------###

betas = np.concatenate(([reg.intercept_], reg.coef_))
print(betas)

# X con intercepto
X_ = np.column_stack([np.ones(len(X)), X])

# Predicciones
y_pred = reg.predict(X)

# Residuales
residuals = y - y_pred

# Varianza del error
n = X_.shape[0]
p = X_.shape[1]
sigma2 = (residuals @ residuals) / (n - p)

# Matriz de varianzas/covarianzas
cov_matrix = sigma2 * np.linalg.inv(X_.T @ X_)

# Std error
std_errors = np.sqrt(np.diag(cov_matrix))


t_stats = betas / std_errors


df = n - p
p_values = 2 * (1 - t.cdf(np.abs(t_stats), df))


t_critical = t.ppf(0.975, df)

lower = betas - t_critical * std_errors
upper = betas + t_critical * std_errors


results = pd.DataFrame({
    "coef": betas,
    "std_error": std_errors,
    "t_stat": t_stats,
    "p_value": p_values,
    "CI_lower": lower,
    "CI_upper": upper
})

results.index = ["Intercepto"] + list(X.columns)
print(results)

### R^2
r2 = reg.score(X, y)

# Número de observaciones y número de variables
n = X.shape[0]
p = X.shape[1]

# R^2 ajustado
r2_adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("R²:", r2)
#print("R² ajustado:", r2_adj)

####---------- Predicciones (estimación de y)
y_hat = reg.predict(X)

# Residuales
residuals = y - y_hat

# Residuales estandarizados
std_residuals = residuals / np.std(residuals)

#### ------------------ Imprimir valores ------------------
print("Valores observados (y):")
print(y)

print("\nValores estimados (ŷ):")
print(y_hat)

print("\nResiduales estandarizados:")
print(std_residuals)

#### ------------------ QQ-PLOT ------------------
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})
# fig2, ax2 = plt.subplots(figsize=(5,2.8))#3,3.8
# plt.subplots_adjust(left=0.12, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)
# twin = ax2.twinx()


# 1) Reunimos todos los valores
x_all = []
y_all = []

x = y
y = y_hat

mask = ~np.isnan(x) & ~np.isnan(y)
x_all.extend(x[mask])
y_all.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)

# 2) Dibujar con regplot -> banda incluida
r_value = stats.linregress(x_all, y_all).rvalue

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',  # Cambia la forma del punto
    scatter_kws=dict(color=".3", alpha=0.6, s=12),  # tamaño y transparencia
    line_kws=dict(color="red", linewidth=2),
    label=rf"$Pearson\ Coefficient\ R = {abs(r_value):.2f}$"
)#            label="Tendencia Global con banda")

ax2.set_ylabel('E$_{abs,630nm}$ predicted')
ax2.set_xlabel('E$_{abs,630nm}$ measured')
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.18))
ax2.set_ylim(1,6.3)
ax2.set_xlim(1,6.3)

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
stats.probplot(std_residuals, dist="norm", plot=plt)
#plt.title("QQ-plot de residuales estandarizados")

# ------------------ Distribución de residuales ------------------
fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
#plt.hist(std_residuals, bins=20, edgecolor="black")
sns.kdeplot(std_residuals , bw = 0.5 , fill = True, color = 'black', ax=ax2)
#plt.title("Distribución de frecuencia de residuales estandarizados")
plt.xlabel("Standardized residual")
plt.ylabel("Frecuency")


###---->pip install statsmodels----####
# import statsmodels.api as sm ###---->pip install statsmodels
# from statsmodels.stats.outliers_influence import variance_inflation_factor

# ##### Agregar constante para intercepto
# X_sm = sm.add_constant(X)

# # Ajustar modelo
# model = sm.OLS(y, X_sm).fit()

# # Resumen completo
# print(model.summary())

# # X debe incluir solo las variables independientes (sin y)
# vif_df = pd.DataFrame()
# vif_df["variable"] = X.columns
# vif_df["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
# vif_df["Tolerance"] = 1 / vif_df["VIF"]

# print(vif_df)
# %% --------------------------- MLR including RH in the model -----------------####
# 1. Seleccionamos columnas de interés
cols = ['Eabs', 'Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC','RH']
#cols = ['Eabs', 'Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC','RH']

df_clean = plume[cols]

# 2. Convertimos a numérico
df_clean = df_clean.apply(pd.to_numeric, errors='coerce')

# 3. Eliminamos filas con NaN
df_clean = df_clean.dropna()

# 4. Definimos X e y
#X = df_clean[['Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC']]
X = df_clean[['Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC']]
y = df_clean['Eabs']

df_clean['I_HR_alta'] = (df_clean['RH'] >= 60).astype(int)
df_clean['OA_inter'] = df_clean['Ratio_OA_BC'] * df_clean['I_HR_alta']
df_clean['AS_inter'] = df_clean['Ratio_AS_BC'] * df_clean['I_HR_alta']
df_clean['AN_inter'] = df_clean['Ratio_AN_BC'] * df_clean['I_HR_alta']

X_extended = df_clean[
    ['Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC', 
      'I_HR_alta', 
      'OA_inter', 'AS_inter', 'AN_inter']
]


# df_clean['I_HR_alta'] = (df_clean['RH'] >= 60).astype(int)
# df_clean['OA_inter'] = df_clean['Ratio_OA_BC'] * df_clean['I_HR_alta']
# df_clean['SO4_inter'] = df_clean['Ratio_SO4_BC'] * df_clean['I_HR_alta']
# df_clean['NO3_inter'] = df_clean['Ratio_NO3_BC'] * df_clean['I_HR_alta']
# df_clean['NH4_inter'] = df_clean['Ratio_NH4_BC'] * df_clean['I_HR_alta']
# df_clean['Cl_inter'] = df_clean['Ratio_Cl_BC'] * df_clean['I_HR_alta']


# X_extended = df_clean[
#     ['Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC',
#       'I_HR_alta', 
#       'OA_inter', 'SO4_inter', 'NO3_inter', 'NH4_inter', 'Cl_inter']
# ]


X_train, X_test, y_train, y_test = train_test_split(X_extended, y, test_size=0.4, random_state=1)

reg = linear_model.LinearRegression()
reg.fit(X_train, y_train)

print('Coefficients: ', reg.coef_)

# variance score: 1 means perfect prediction
print('Variance score: {}'.format(reg.score(X_test, y_test)))

# setting plot style
plt.style.use('fivethirtyeight')

# plotting residual errors in training data
plt.scatter(reg.predict(X_train),
            reg.predict(X_train) - y_train,
            color="green", s=10,
            label='Train data')

# plotting residual errors in test data
plt.scatter(reg.predict(X_test),
            reg.predict(X_test) - y_test,
            color="blue", s=10,
            label='Test data')

# plotting line for zero residual error
plt.hlines(y=0, xmin=0, xmax=50, linewidth=2)

# plotting legend
plt.legend(loc='upper right')

# plot title
plt.title("Residual errors")

# reg = LinearRegression()
# reg.fit(X_extended, y)

# coef = pd.DataFrame({
#     'Variable': X_extended.columns,
#     'Coeficiente': reg.coef_
# })
# print(coef)
# print("Intercept:", reg.intercept_)

stop

import statsmodels.api as sm

# Agregar constante (beta_0)
X_extended = sm.add_constant(X_extended)

y = df_clean['Eabs']
model = sm.OLS(y, X_extended).fit()
print(model.summary())


# Predicciones del modelo
y_pred = model.predict(X_extended)


plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})

# 1) Reunimos todos los valores
x_all = []
y_all = []

x = y
y = y_pred

mask = ~np.isnan(x) & ~np.isnan(y)
x_all.extend(x[mask])
y_all.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)

# 2) Dibujar con regplot -> banda incluida
r_value = stats.linregress(x_all, y_all).rvalue

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',  # Cambia la forma del punto
    scatter_kws=dict(color=".3", alpha=0.6, s=12),  # tamaño y transparencia
    line_kws=dict(color="red", linewidth=2),
    label=rf"$Pearson\ Coefficient\ R = {abs(r_value):.2f}$"
)#            label="Tendencia Global con banda")

ax2.set_ylabel('E$_{abs,630nm}$ predicted')
ax2.set_xlabel('E$_{abs,630nm}$ measured')
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.18))
ax2.set_ylim(1,6.3)
ax2.set_xlim(1,6.3)

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
sm.qqplot(model.resid, line='45', fit=True, ax=ax2)


# ------------------ Distribución de residuales ------------------
fig2, ax2 = plt.subplots(figsize=(2.6, 2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90,
                    top=0.90, wspace=0.95, hspace=0.25)
#plt.hist(std_residuals, bins=20, edgecolor="black")
std_resid = model.get_influence().resid_studentized_internal
sns.kdeplot(std_resid, bw=0.5, fill=True, color='black', ax=ax2)
#plt.title("Distribución de frecuencia de residuales estandarizados")
plt.xlabel("Standardized residual")
plt.ylabel("Frecuency")
# # Curva normal teórica
# xmin, xmax = plt.xlim()
# x = np.linspace(xmin, xmax, 100)
# plt.plot(x, stats.norm.pdf(x, 0, 1), 'r--')


# %%----------------------- MLR dividing RH>60% and <60% to identify species playing a major role in Eabs -----------###

df1 = plume[plume['RH']>=60]
df2 = plume[plume['RH']<60]

# 1. Seleccionamos columnas de interés
cols = ['Eabs', 'Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC']
#cols = ['Eabs', 'Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC']

df_clean = df2[cols]

# 2. Convertimos a numérico
df_clean = df_clean.apply(pd.to_numeric, errors='coerce')

# 3. Eliminamos filas con NaN
df_clean = df_clean.dropna()

# 4. Definimos X e y
#X = df_clean[['Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Cl_BC']]
X = df_clean[['Ratio_OA_BC', 'Ratio_AS_BC', 'Ratio_AN_BC']]
y = df_clean['Eabs']

print(len(X), len(y))  # Comprobación

from sklearn.linear_model import LinearRegression
from scipy.stats import t

# Variables independientes y dependiente
# X = df[['Ratio_OA_BC', 'Ratio_SO4_BC', 'Ratio_NO3_BC', 'Ratio_NH4_BC', 'Ratio_Chl_BC']]
# y = df['Eabs']

# Crear modelo
reg = LinearRegression()

# Ajustar modelo
reg.fit(X, y)

# Coeficientes
print("Intercepto (β0):", reg.intercept_)
print("Coeficientes (β1-β5):", reg.coef_)

####-------------------- Manual stats from MLR------------------###

betas = np.concatenate(([reg.intercept_], reg.coef_))
print(betas)

# X con intercepto
X_ = np.column_stack([np.ones(len(X)), X])

# Predicciones
y_pred = reg.predict(X)

# Residuales
residuals = y - y_pred

# Varianza del error
n = X_.shape[0]
p = X_.shape[1]
sigma2 = (residuals @ residuals) / (n - p)

# Matriz de varianzas/covarianzas
cov_matrix = sigma2 * np.linalg.inv(X_.T @ X_)

# Std error
std_errors = np.sqrt(np.diag(cov_matrix))


t_stats = betas / std_errors


df = n - p
p_values = 2 * (1 - t.cdf(np.abs(t_stats), df))


t_critical = t.ppf(0.975, df)

lower = betas - t_critical * std_errors
upper = betas + t_critical * std_errors


results = pd.DataFrame({
    "coef": betas,
    "std_error": std_errors,
    "t_stat": t_stats,
    "p_value": p_values,
    "CI_lower": lower,
    "CI_upper": upper
})

results.index = ["Intercepto"] + list(X.columns)
print(results)

# R^2
r2 = reg.score(X, y)

# Número de observaciones y número de variables
n = X.shape[0]
p = X.shape[1]

# R^2 ajustado
r2_adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("R²:", r2)

####---------- Predicciones (estimación de y)
y_hat = reg.predict(X)

# Residuales
residuals = y - y_hat

# Residuales estandarizados
std_residuals = residuals / np.std(residuals)

#### ------------------ Imprimir valores ------------------
print("Valores observados (y):")
print(y)

print("\nValores estimados (ŷ):")
print(y_hat)

print("\nResiduales estandarizados:")
print(std_residuals)

#### ------------------ QQ-PLOT ------------------
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.3,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})
# fig2, ax2 = plt.subplots(figsize=(5,2.8))#3,3.8
# plt.subplots_adjust(left=0.12, bottom=0.23, right = 0.90, top=0.90, wspace=0.95, hspace=0.25)
# twin = ax2.twinx()


# 1) Reunimos todos los valores
x_all = []
y_all = []

x = y
y = y_hat

mask = ~np.isnan(x) & ~np.isnan(y)
x_all.extend(x[mask])
y_all.extend(y[mask])

x_all = np.array(x_all)
y_all = np.array(y_all)

# 2) Dibujar con regplot -> banda incluida
r_value = stats.linregress(x_all, y_all).rvalue

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
sns.regplot(
    x=x_all,
    y=y_all,
    ax=ax2,
    marker='s',  # Cambia la forma del punto
    scatter_kws=dict(color=".3", alpha=0.6, s=12),  # tamaño y transparencia
    line_kws=dict(color="red", linewidth=2),
    label=rf"$Pearson\ Coefficient\ R = {abs(r_value):.2f}$"
)#            label="Tendencia Global con banda")

ax2.set_ylabel('E$_{abs,630nm}$ predicted')
ax2.set_xlabel('E$_{abs,630nm}$ measured')
ax2.legend(fontsize=7.5, title_fontsize=7.5,frameon=False, loc='upper center',bbox_to_anchor=(0.5, 1.18))
ax2.set_ylim(1,6.3)
ax2.set_xlim(1,6.3)

fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
stats.probplot(std_residuals, dist="norm", plot=plt)
#plt.title("QQ-plot de residuales estandarizados")

# ------------------ Distribución de residuales ------------------
fig2, ax2 = plt.subplots(figsize=(2.6,2.3))
plt.subplots_adjust(left=0.17, bottom=0.22, right=0.90, top=0.90, wspace=0.95, hspace=0.25)
plt.hist(std_residuals, bins=20, edgecolor="black")
#plt.title("Distribución de frecuencia de residuales estandarizados")
plt.xlabel("Residual estandarizado")
plt.ylabel("Frecuencia")

stop
# %% ----> Possible relative contribution of species --------###
t_age = []
WSOC_high, SO4_high, NH4_high, NO3_high, Cl_high = [], [], [], [], []
WSOC_low, SO4_low, NH4_low, NO3_low,Cl_low = [], [], [], [], []

for i, df in enumerate(plume_tresholds):

    # Guardamos el índice como tiempo
    #t_age.append(i)

    # Subconjuntos por RH
    df_high = df[df["RH"] >= 60]
    df_low  = df[df["RH"] < 60]

    # ---- RH >= 60 ----
    WSOC_high.append(df_high["Ratio_OA_BC"].mean())
    SO4_high.append(df_high["Ratio_SO4_BC"].mean())
    NH4_high.append(df_high["Ratio_NH4_BC"].mean())
    NO3_high.append(df_high["Ratio_NO3_BC"].mean())
    Cl_high.append(df_high["Ratio_Cl_BC"].mean())

    # ---- RH < 60 ----
    WSOC_low.append(df_low["Ratio_OA_BC"].mean())
    SO4_low.append(df_low["Ratio_SO4_BC"].mean())
    NH4_low.append(df_low["Ratio_NH4_BC"].mean())
    NO3_low.append(df_low["Ratio_NO3_BC"].mean())
    Cl_low.append(df_low["Ratio_Cl_BC"].mean())

def stacked_with_numbers(ax, t_age, WSOC, SO4, NH4, NO3, Cl):
    
    WSOC = np.array(WSOC)
    SO4  = np.array(SO4)
    NH4  = np.array(NH4)
    NO3  = np.array(NO3)
    Cl  = np.array(Cl)

    # Capas
    ax.bar(t_age, WSOC, color="limegreen", label="OA")
    ax.bar(t_age, SO4,  bottom=WSOC, color="lightcoral", label="SO$_{4}$$^{2-}$")
    ax.bar(t_age, NH4,  bottom=WSOC+SO4, color="gold", label="NH$_{4}$$^{+}$")
    ax.bar(t_age, NO3,  bottom=WSOC+SO4+NH4, color="lightskyblue", label="NO$_{3}$$^{-}$")
    ax.bar(t_age, Cl,  bottom=WSOC+SO4+NH4+NO3, color="magenta", label="Chl$^{-}$")

    # Números dentro de cada color
    for i in range(len(t_age)):
        ax.text(t_age[i], WSOC[i]/2, f"{WSOC[i]:.1f}", ha="center", va="center", fontsize=5.5)
        ax.text(t_age[i], WSOC[i] + SO4[i]/2, f"{SO4[i]:.1f}", ha="center", va="center", fontsize=5.5)
        ax.text(t_age[i], WSOC[i] + SO4[i] + NH4[i]/2, f"{NH4[i]:.1f}", ha="center", va="center", fontsize=5.5)
        ax.text(t_age[i], WSOC[i] + SO4[i] + NH4[i] + NO3[i]/2, f"{NO3[i]:.1f}", ha="center", va="center", fontsize=5.5)
        ax.text(t_age[i], WSOC[i] + SO4[i] + NH4[i] + NO3[i] + Cl[i]/2, f"{Cl[i]:.1f}", ha="center", va="center", fontsize=5.5)

    #ax.set_ylabel("X / BC mass ratio")
    #ax.set_title(title)
    ax.set_xticks(t_age)
    #ax.grid(axis='y', alpha=0.3)

t_age = [3,5,7,9]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.8,3.8), sharex=True)
plt.subplots_adjust(left=0.15, bottom=0.20, right = 0.90, top=0.9, wspace=0.25, hspace=0)
stacked_with_numbers(ax1, t_age, WSOC_high, SO4_high, NH4_high, NO3_high, Cl_high)#,
#                      "RH ≥ 60 %")

stacked_with_numbers(ax2, t_age, WSOC_low, SO4_low, NH4_low, NO3_low, Cl_low)
#                      "RH < 60 %")

# Leyenda común
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', fontsize=7.5, ncol=5,frameon=False)

ax1.set_xlabel("Plume age (hours)")
ax2.set_xlabel("Plume age (hours)")
ax1.set_ylabel("X / BC mass ratio")
#plt.tight_layout()
plt.show()


# Paso 1: Obtener vuelos únicos y mapearlos a códigos numéricos
# flight_labels = plume2['Flight'].astype(str).unique()
# flight_codes = {flight: i for i, flight in enumerate(flight_labels)}
# plume2['Flight_code'] = plume2['Flight'].map(flight_codes)

# fig2, ax1 = plt.subplots(figsize=(4,4))
# plt.subplots_adjust(left=0.20, bottom=0.25, right = 0.90, top=0.8, wspace=0, hspace=0)
# sc=ax1.scatter(plume2['NH4_consumido'], plume2['NH4'], s=50, c=plume2['Flight_code'], cmap='jet')
# cbar = plt.colorbar(sc, ax=ax1, ticks=np.arange(len(flight_labels)))
# cbar.set_label('Flight', fontsize=12)
# cbar.set_ticklabels(flight_labels)

# %% Trazar figura 2

mean_MACT1 = []
mean_MACT2 = []
mean_MAC1 = []
error25_MAC1 = []
error75_MAC1 = []
mean_MAC2 = []
error25_MAC2 = []
error75_MAC2 = []

mean_MACT1_RH = []
mean_MACT2_RH = []
mean_MAC1_RH = []
error25_MAC1_RH = []
error75_MAC1_RH = []
mean_MAC2_RH = []
error25_MAC2_RH = []
error75_MAC2_RH = []

mean_T1 = []
mean_T2 = []


#ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
#twin1 = ax.twinx()

# for i, df in enumerate(plume_tresholds):
#     print(f"\n--- Plume {i} ---")

#     ###---------------- OA/BC threshold ----------------###
#     df2_treshold = df[df['Ratio_OA_BC'] < 0.034]

#     print(f"  Rows in df2_treshold: {len(df2_treshold)}")

#     if df2_treshold.empty:
#         print("  ⚠️  df2_treshold is EMPTY. Skipping.")
#         mean_MACT2.append(np.nan)
#         mean_MAC2.append(np.nan)
#         error25_MAC2.append(np.nan)
#         error75_MAC2.append(np.nan)
#         mean_T2.append(np.nan)
#         continue

#     # Compute MAC_ref2 safely
#     mac_median2 = df2_treshold['MAC'].quantile(0.50)
#     print(f"  Median MAC: {mac_median2}")

#     if pd.isna(mac_median2) or mac_median2 == 0:
#         print("  ⚠️  Invalid MAC_ref2 (NaN or 0). Skipping calculation.")
#         MAC_ref2 = 1
#     else:
#         MAC_ref2 = mac_median2

#     df2_treshold['MAC2'] = df2_treshold['MAC'] / MAC_ref2
#     print(f"  First MAC2 values:\n{df2_treshold['MAC2'].head()}")

#     if df2_treshold['MAC2'].dropna().empty:
#         print("  ⚠️  All MAC2 values are NaN after normalization.")
#         mean_MAC2.append(np.nan)
#         error25_MAC2.append(np.nan)
#         error75_MAC2.append(np.nan)
#         mean_T2.append(np.nan)
#         continue

#     # Get stats
#     ratio, err25, err75 = get_median_and_error(df2_treshold, 'MAC2')
#     print(f"  ✅ ratio: {ratio}, err25: {err25}, err75: {err75}")

#     # Append results
#     mean_MACT2.append(round(mac_median2, 1))
#     mean_MAC2.append(ratio)
#     error25_MAC2.append(err25)
#     error75_MAC2.append(err75)

#     t, _, _ = get_median_and_error(df2_treshold, name_var)
#     mean_T2.append(t)


for df in plume_tresholds:

    # df1_treshold = df[df['Ratio_SIA_BC'] >= 5]
    # df2_treshold = df[df['Ratio_SIA_BC'] < 5]

###------------------------------- OA/BC treshold---------------------###
    df1_treshold=df[df['Ratio_OA_BC']>=6.5]##treshold 9flights: OA/BC -> 6.5, SIA/BC->5
    df2_treshold=df[df['Ratio_OA_BC']<6.5]#tresholdf 4 flights: 0.45

    mean_MACT1.append(round(df1_treshold['MAC'].quantile(0.50),1))
    mean_MACT2.append(round(df2_treshold['MAC'].quantile(0.50),1))
    
    # MAC_ref = 6.5 #5.7 ##---> Mie code with size distribution measured / 6.5 --> Bond et al
    MAC_ref = mean_MACT1[0]
    MAC_ref2 = mean_MACT2[0]

    df1_treshold['MAC2']=df1_treshold['MAC']/MAC_ref
    df2_treshold['MAC2']=df2_treshold['MAC']/MAC_ref2

    ratio, ratio_err25, ratio_err75 = get_median_and_error(df1_treshold, 'MAC2')
    mean_MAC1.append(ratio)
    error25_MAC1.append(ratio_err25)
    error75_MAC1.append(ratio_err75)

    ratio, ratio_err25, ratio_err75 = get_median_and_error(df2_treshold, 'MAC2')
    mean_MAC2.append(ratio)
    error25_MAC2.append(ratio_err25)
    error75_MAC2.append(ratio_err75)

    t, ratio_err25, ratio_err75 = get_median_and_error(df1_treshold, name_var)#
    mean_T1.append(t)

    t, ratio_err25, ratio_err75 = get_median_and_error(df2_treshold, name_var)
    mean_T2.append(t)

for df in plume_tresholds:

###------------------------------- RH treshold---------------------###
    df1_treshold=df[df['RH']>=60]#plume2['tmp_hrs'][plume2['RH']>=63],plume2['MAC'][plume2['RH']>=63]
    df2_treshold=df[df['RH']<60]

    mean_MACT1_RH.append(round(df1_treshold['MAC'].quantile(0.50),1))
    mean_MACT2_RH.append(round(df2_treshold['MAC'].quantile(0.50),1))
    
    # MAC_ref = 6.5 #5.7 ##---> Mie code with size distribution measured / 6.5 --> Bond et al
    MAC_ref = mean_MACT1_RH[0]
    MAC_ref2 = mean_MACT2_RH[0]

    df1_treshold['MAC2']=df1_treshold['MAC']/MAC_ref
    df2_treshold['MAC2']=df2_treshold['MAC']/MAC_ref2

    ratio, ratio_err25, ratio_err75 = get_median_and_error(df1_treshold, 'MAC2')
    mean_MAC1_RH.append(ratio)
    error25_MAC1_RH.append(ratio_err25)
    error75_MAC1_RH.append(ratio_err75)

    ratio, ratio_err25, ratio_err75 = get_median_and_error(df2_treshold, 'MAC2')
    mean_MAC2_RH.append(ratio)
    error25_MAC2_RH.append(ratio_err25)
    error75_MAC2_RH.append(ratio_err75)



MACBCore = [5.3,5.4,5.4,5.2]#[5.277058541720637, 5.225487354768791, 5.4640387800897425, 5.681320042395831]
intervals = [0,1,2,3]
deltaMACBCcore = []

for i in intervals:
    deltaMACBCcore.append(MACBCore[i]/MACBCore[0])
    


delta_MAC_total = mean_MACT1_RH[-1]-mean_MACT1_RH[0]
delta_time_total = mean_T1[-1]-mean_T1[0]

if delta_time_total !=0:
    tasa_cambio_promedio = delta_MAC_total/delta_time_total
    print(f"Tasa de cambio promedio for air measses >=60%RH: {tasa_cambio_promedio: .2f} m2 g-1 h-1")
else:
    print("No se puede calcular la tasa")

# delta_MAC_total = mean_MACT2_RH[-1]-mean_MACT2_RH[0]
# delta_time_total = mean_T1[-1]-mean_T1[0]

# if delta_time_total !=0:
#     tasa_cambio_promedio = delta_MAC_total/delta_time_total
#     print(f"Tasa de cambio promedio for air measses <60%RH: {tasa_cambio_promedio: .2f} m2 g-1 h-1")
# else:
#     print("No se puede calcular la tasa")



# %% ###

# fig2, ax2 = plt.subplots(3,1,figsize=(6,6))
# plt.subplots_adjust(left=0.15, bottom=0.20, right = 0.65, top=0.95, wspace=0, hspace=0.25)

# ax2[0].fill_between(mean_T1, error25_MAC1, error75_MAC1, color='forestgreen', alpha=0.5)
# ax2[0].plot(mean_T1, mean_MAC1, color='forestgreen', label='ΔOA/ΔBC >= 0.45', linewidth=2)

# ax2[0].fill_between(mean_T1, error25_MAC2, error75_MAC2, color='lime', alpha=0.5)
# ax2[0].plot(mean_T1, mean_MAC2, color='lime', label='ΔOA/ΔBC < 0.45', linewidth=2)

# # twin1 = ax2[0].twinx()
# # twin1.plot(mean_T1, deltaMACBCcore, '--' ,color='grey', label='MAC$_{BCcore}$', linewidth=1.5)
# # twin1.set_ylim(0.5,2.3)
# # twin1.set_yticks([]) 
# # twin1.legend()
# ax2[0].plot(mean_T1, deltaMACBCcore, '--' ,color='grey', label='MAC$_{BCcore}$', linewidth=1.5)

# ax2[1].fill_between(mean_T1, error25_MAC1, error75_MAC1, color='red', alpha=0.5)
# ax2[1].plot(mean_T1, mean_MAC1, color='red', label='RH >= 60%', linewidth=2)

# ax2[1].fill_between(mean_T1, error25_MAC2, error75_MAC2, color='blue', alpha=0.5)
# ax2[1].plot(mean_T1, mean_MAC2, color='blue', label='RH < 60%', linewidth=2)

# # twin1 = ax[1].twinx()
# # twin1.plot(mean_T1, deltaMACBCcore, '--' ,color='grey', label='MAC$_{BCcore}$', linewidth=1.5)
# # twin1.set_ylim(0.5,2.3)
# # twin1.set_yticks([]) 
# # twin1.legend()
# ax2[1].plot(mean_T1, deltaMACBCcore, '--' ,color='grey', label='MAC$_{BCcore}$', linewidth=1.5)

# ax2[0].set_ylabel('Δ MAC$_{BC,630nm}$ ')#,size =12)#('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =12)Absorption enhacement
# ax2[0].set_ylim(0.5,2.3)#ax.set_ylim(0.5,4.75)
# ax2[0].set_xlim(3.20,8.65)
# ax2[0].legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')

# ax2[1].set_ylabel('Δ MAC$_{BC,630nm}$ ')#,size =12)#('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =12)Absorption enhacement
# ax2[1].set_ylim(0.5,2.3)#ax.set_ylim(0.5,4.75)
# ax2[1].set_xlim(3.20,8.65)
# ax2[1].legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')

# ax2[2].set_ylabel('Δ DRF$_{BC,630nm}$ ')#,size =12)
# ax2[2].set_xlabel('Time of transport (hours)')#,size =12)#Relative plume age Δt
# ax2[2].set_xlim(3.15,8.65)

# #plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/Evolution_delta_MAC.png', dpi=300)


## %% ## Fracrion of thickly coated BC with thresolds ###

dfs_tresholds_higher_RH60 = []
dfs_tresholds_lower_RH60 = []

dfs_tresholds_higher_OA = []
dfs_tresholds_lower_OA = []

for df in plume_tresholds:

###------------------------------- RH treshold---------------------###
    df1_treshold = [df['RH']>=60]#df[(df['RH'] >= 60) & (df['Ratio_OA_BC'] >= 6)]#plume2['tmp_hrs'][plume2['RH']>=63],plume2['MAC'][plume2['RH']>=63]
    df2_treshold= [df['RH']<60]#df[(df['RH'] < 60) & (df['Ratio_OA_BC'] < 6)]#

    dfs_tresholds_higher_RH60.append(df1_treshold)
    dfs_tresholds_lower_RH60.append(df2_treshold)

###------------------------------- OA/BC treshold---------------------###
    

    # df1_treshold = df[df['Ratio_SIA_BC'] >= 5]
    # df2_treshold = df[df['Ratio_SIA_BC'] < 5]

    df1_treshold = df[df['Ratio_OA_BC'] >= 6.5]
    df2_treshold = df[df['Ratio_OA_BC'] < 6.5]

    dfs_tresholds_higher_OA.append(df1_treshold)
    dfs_tresholds_lower_OA.append(df2_treshold)

x = [1,2,3,4]
intervalos = ['1h','2h','4h','6h']


tolerancia = pd.Timedelta(seconds=1)#
#tolerancia = pd.Timedelta(minutes=1)#


##############----------------------------------- RH mixing-----------------------------------------###################


# Lista para almacenar los nuevos dataframes
resultados_plume1 = []

# Iterar sobre cada intervalo
for intervalo in dfs_tresholds_higher_RH60:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume1.append(df_resultado)
    
# Lista para almacenar los nuevos dataframes
resultados_plume2 = []

# Iterar sobre cada intervalo
for intervalo in dfs_tresholds_lower_RH60:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume2.append(df_resultado)
    


treshold = 2.5
intervalos = ['1','2','4','6']

# Listas para almacenar las fracciones
fracciones_HC1 = []
fracciones_LC1 = []

# Calcular fracciones en un loop
for df in resultados_plume1:
    # Filtrar por el treshold
    df_HC = df[df['deltat'] >= treshold]
    df_LC = df[df['deltat'] < treshold]
    
    # Calcular el total de registros
    total_registros = len(df_HC) + len(df_LC)
    
    # Calcular y almacenar las fracciones
    fracciones_HC1.append(len(df_HC) / total_registros)
    fracciones_LC1.append(len(df_LC) / total_registros)

fracciones_HC2 = []
fracciones_LC2 = []

# Calcular fracciones en un loop
for df in resultados_plume2:
    # Filtrar por el treshold
    df_HC = df[df['deltat'] >= treshold]
    df_LC = df[df['deltat'] < treshold]
    
    # Calcular el total de registros
    total_registros = len(df_HC) + len(df_LC)
    
    # Calcular y almacenar las fracciones
    fracciones_HC2.append(len(df_HC) / total_registros)
    fracciones_LC2.append(len(df_LC) / total_registros)

fracciones_HC1 = np.array(fracciones_HC1)
fracciones_HC2 = np.array(fracciones_HC2)

BC_HC_T = fracciones_HC1 + fracciones_HC2

# Ahora puedes dividir correctamente
frac_HC1_norm = (fracciones_HC1 / BC_HC_T)*100
frac_HC2_norm = (fracciones_HC2 / BC_HC_T)*100


##############----------------------------------- OA/BC mixing-----------------------------------------###################

# Lista para almacenar los nuevos dataframes
resultados_plume1_OA = []

# Iterar sobre cada intervalo
for intervalo in dfs_tresholds_higher_OA:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume1_OA.append(df_resultado)
    
# Lista para almacenar los nuevos dataframes
resultados_plume2_OA = []

# Iterar sobre cada intervalo
for intervalo in dfs_tresholds_lower_OA:
    df_resultado = pd.DataFrame()  # Crear un dataframe vacío para almacenar los resultados de este intervalo
    
    # Iterar sobre cada fila del intervalo
    for i, row in intervalo.iterrows():
        tiempo_intervalo = row['TIME']
        
        # Buscar en cada dataframe de dfsT
        for dfT in dfs_mixing:
            #print(dfT['TIME'])
            
            # Encontrar filas en dfT donde el tiempo está dentro de la tolerancia
            coincidencias = dfT[(dfT['TIME'] >= tiempo_intervalo - tolerancia) & (dfT['TIME'] <= tiempo_intervalo + tolerancia)]
            
            # Añadir estas coincidencias al dataframe resultado
            if not coincidencias.empty:
                df_resultado = pd.concat([df_resultado, coincidencias], ignore_index=True)
    
    # Añadir el dataframe resultado a la lista de resultados
    resultados_plume2_OA.append(df_resultado)
    


treshold = 2.5
intervalos = ['1','2','4','6']

# Listas para almacenar las fracciones
fracciones_HC1_OA = []
fracciones_LC1_OA = []

# Calcular fracciones en un loop
for df in resultados_plume1_OA:
    # Filtrar por el treshold
    df_HC = df[df['deltat'] >= treshold]
    df_LC = df[df['deltat'] < treshold]
    
    # Calcular el total de registros
    total_registros = len(df_HC) + len(df_LC)
    
    # Calcular y almacenar las fracciones
    fracciones_HC1_OA.append(len(df_HC) / total_registros)
    fracciones_LC1_OA.append(len(df_LC) / total_registros)

fracciones_HC2_OA = []
fracciones_LC2_OA = []

# Calcular fracciones en un loop
for df in resultados_plume2_OA:
    # Filtrar por el treshold
    df_HC = df[df['deltat'] >= treshold]
    df_LC = df[df['deltat'] < treshold]
    
    # Calcular el total de registros
    total_registros = len(df_HC) + len(df_LC)
    
    # Calcular y almacenar las fracciones
    fracciones_HC2_OA.append(len(df_HC) / total_registros)
    fracciones_LC2_OA.append(len(df_LC) / total_registros)

fracciones_HC1_OA = np.array(fracciones_HC1_OA)
fracciones_HC2_OA = np.array(fracciones_HC2_OA)

BC_HC_T_OA = fracciones_HC1_OA + fracciones_HC2_OA

# Ahora puedes dividir correctamente
frac_HC1_norm_OA = (fracciones_HC1_OA / BC_HC_T_OA)*100
frac_HC2_norm_OA = (fracciones_HC2_OA / BC_HC_T_OA)*100



##############----------------------------------- Figure 2-----------------------------------------###################


barWidth = 0.75
x1 = [3.3, 5.05, 7.12, 9]#[3.3, 4.8, 6.5, 9.6]# [3, 4, 5, 7.3]##[3.85,5,7,8]#
x2 = [mean_T1[0]+0.25,mean_T1[1]+0.25,mean_T1[2]+0.25,mean_T1[3]+0.25]

# plt.rcParams.update({
#     'font.family': 'Times New Roman',  # Fuente
#     'font.size': 11.8,                    # Tamaño general de fuente
#     'legend.fontsize': 10
# })

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.8,                    # Tamaño general de fuente
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.8
})

# plt.rcParams.update({
#     'font.family': 'Times New Roman',  # Fuente
#     'axes.labelsize': 8.8,                    # Tamaño general de fuente
#     'xtick.labelsize': 7.8,
#     'ytick.labelsize': 7.8,
# })


# fig2, ax2 = plt.subplots(4,1,figsize=(2.8,3.8))#5.2,6.5
# plt.subplots_adjust(left=0.25, bottom=0.12, right = 0.85, top=0.95, wspace=0, hspace=0.35)

fig2, ax2 = plt.subplots(2,2,figsize=(7,3.8))#3,3.8
plt.subplots_adjust(left=0.12, bottom=0.15, right = 0.90, top=0.90, wspace=0.3, hspace=0)

#ax2[0].stackplot(x1, frac_HC2_norm, frac_HC1_norm, labels=['RH < 60%', 'RH ≥ 60%'], colors=['red', 'blue'])
#ax2[0].set_xlim(3.20,8.65)

ax2[0,0].plot(mean_T1, mean_MAC1_RH, color='blue', label='RH >= 60%', linewidth=2)
ax2[0,0].fill_between(mean_T1, error25_MAC1_RH, error75_MAC1_RH, color='blue', alpha=0.5)
ax2[0,0].plot(mean_T1, mean_MAC2_RH, color='red', label='RH < 60%', linewidth=2)
ax2[0,0].fill_between(mean_T1, error25_MAC2_RH, error75_MAC2_RH, color='red', alpha=0.5)
ax2[0,0].plot(mean_T1, deltaMACBCcore, '.-' ,color='black', label='MAC$_{bare,BC}$', linewidth=0.25)
ax2[0,0].set_ylabel('Δ MAC$_{BC,630nm}$ ')#,size =12)#('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =12)Absorption enhacement
#ax2[0,0].set_ylim(0.5,2)#ax.set_ylim(0.5,4.75)
#ax2[1].set_xlim(3.20,8.65)

ax2[1,0].bar(x1,frac_HC1_norm, width = barWidth, color ='blue', label ='RH ≥ 60%')
#ax2[0].bar(x2,frac_HC1_norm, width = 0.5, color ='blue', label ='RH >= 60%')
ax2[1,0].bar(x1, frac_HC2_norm, width=barWidth, color='red', label='RH < 60%', bottom=frac_HC1_norm)
ax2[1,0].set_ylabel('Fraction of thickly\ncoated BC (%)')
ax2[1,0].set_ylim(0,100)#0.85
ax2[1,0].set_xlabel('Plume age (hours)')



stacked_with_numbers(ax2[0,1], x1, WSOC_low, SO4_low, NH4_low, NO3_low,
                     )#"RH < 60 %"

stacked_with_numbers(ax2[1,1], x1, WSOC_high, SO4_high, NH4_high, NO3_high,
                     )#"RH ≥ 60 %"
ax2[1,1].set_ylabel('X / BC mass ratio')
ax2[1,1].set_xlabel('Plume age (hours)')


ax2[0,0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), ncol=3 ,frameon=False)
ax2[1,1].legend(loc='upper center', bbox_to_anchor=(0.5, 2.25), ncol=4,frameon=False)

ax2[0,0].set_ylim(0.25,2.3)
ax2[0,0].set_xlim(2.9,9.9)#3.1
ax2[1,1].set_ylim(0,16.5)


stop

ax2[0,1].fill_between(mean_T1, error25_MAC1, error75_MAC1, color='forestgreen', alpha=0.5)
ax2[0,1].plot(mean_T1, mean_MAC1, color='forestgreen', label='ΔOA/ΔBC >= 6.5', linewidth=2)#6.5
ax2[0,1].fill_between(mean_T1, error25_MAC2, error75_MAC2, color='lime', alpha=0.5)
ax2[0,1].plot(mean_T1, mean_MAC2, color='lime', label='ΔOA/ΔBC < 6.5', linewidth=2)#6.5
ax2[0,1].plot(mean_T1, deltaMACBCcore, '.-' ,color='black', label='MAC$_{bare,BC}$', linewidth=0.25)#MAC$_{BCcore}$
ax2[0,1].set_ylabel('Δ MAC$_{BC,630nm}$ ')#,size =12)#('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =12)Absorption enhacement
#ax2[0,1].set_ylim(0.5,2)#ax.set_ylim(0.5,4.75)
#ax2[2].set_xlim(3.20,8.65)


ax2[1,1].bar(x1,frac_HC1_norm_OA, width = barWidth, color ='forestgreen', label ='ΔOA/ΔBC >= 6.5')
ax2[1,1].bar(x1, frac_HC2_norm_OA, width=barWidth, color='lime', label='ΔOA/ΔBC < 6.5', bottom=frac_HC1_norm_OA)
ax2[1,1].set_ylim(0,100)#0.85
ax2[1,1].set_ylabel('Fraction of thickly\ncoated BC (%)')#,size =12)
ax2[1,1].set_xlabel('Plume age (hours)')#,size =12)#Relative plume age Δt #Time of transport
#ax2[3].set_xlim(3.20,8.65)


#plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/Evolution_delta_MAC.png', dpi=300)

ax2[0,0].set_ylim(0.25,2.3)
ax2[0,1].set_ylim(0.25,2.3)

ax2[0,0].set_xlim(2.9,9.9)#3.1
ax2[0,1].set_xlim(2.9,9.9)
ax2[1,0].set_xlim(2.7,9.9)
ax2[1,1].set_xlim(2.7,9.9)

# --- Ajustar leyendas arriba de cada subplot ---

ax2[0,1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), ncol=3,frameon=False)
# ax2[1,0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), ncol=2)
# ax2[1,1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), ncol=2)

#plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/Evolution_MAC_9_vols_Hysplit_time_plume_23102025v.png', dpi=300)

# ztop

# ax2[2].set_xlim(2.6,8)
# ax2[1].set_xlim(2.6,8)#5.25
# ax2[0].set_xlim(2.6,8)



stop

# %% Ratio OA and SIA

list_exc_co=[]
Ratio_BC_CO_exc = []
rsquared=[]
xx=np.arange(0,100)

##**** plume*****###
# x=plume['CO']
# y=plume['BC_STP']* 1000

x=plume['BC_STP']
y=plume['Org']


mask_plume = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_plume]
y_clean = y[mask_plume]

slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co_plume = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co_plume)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_plume = y_clean/(x_clean-exc_co_plume)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_plume = x_clean-exc_co_plume
y_plume = y_clean

popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
print(*popt_a_plume)


###****-- bkg --****###
# x=bkg['CO']
# y=bkg['BC_STP']* 1000

x=bkg['BC_STP']
y=bkg['Org']

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value_bkg, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co_bkg = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co_bkg)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_bkg = y_clean/(x_clean-exc_co_bkg)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_bkg = x_clean-exc_co_bkg
y_bkg = y_clean

popt_a_bkg, pcov_a_bkg = curve_fit(affine, x_bkg, y_bkg)
print(*popt_a_bkg)
print('--------------------------')


# fig4, ax4 = plt.subplots(figsize=(8,8))
# plt.subplots_adjust(left=0.20, bottom=0.25, right = 0.90, top=0.8, wspace=0, hspace=0)
# plt.title('ΔBC/ΔCO in-plume conditions',fontsize=17,pad=10)#

# ax4.plot(x_plume, y_plume, 'o', color= 'red',label='In plume')
# ax4.plot(xx, popt_a_plume*xx, '-', color= 'red', label=f'y={popt_a_plume[0]:.2f}')#& Rsquared:{r_value_plume:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
# ax4.plot(x_bkg, y_bkg, '.', color= 'blue',label='Background')
# ax4.plot(xx, popt_a_bkg*xx, '-', color= 'blue', label=f'y={popt_a_bkg[0]:.2f}')#  & Rsquared:{r_value_bkg:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
# ax4.legend()

# plume['Ratio_BC_CO']=(plume['BC_STP']* 1000)/(plume['CO']-exc_co_plume)
# bkg['Ratio_BC_CO']=(bkg['BC_STP']* 1000)/(bkg['CO']-exc_co_bkg)

plume['Ratio_OA_BC']=plume['Org']/(plume['BC_STP']-exc_co_plume)
bkg['Ratio_OA_BC']=bkg['Org']/(bkg['BC_STP']-exc_co_bkg)

#############################################################################
list_exc_co=[]
Ratio_BC_CO_exc = []
rsquared=[]


x=plume['BC_STP']
y=plume['SIA']###---> SIA


mask_plume = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_plume]
y_clean = y[mask_plume]

slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co_plume = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co_plume)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_plume = y_clean/(x_clean-exc_co_plume)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_plume = x_clean-exc_co_plume
y_plume = y_clean

popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
print(*popt_a_plume)


x=bkg['BC_STP']
y=bkg['SIA']

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value_bkg, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co_bkg = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co_bkg)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_bkg = y_clean/(x_clean-exc_co_bkg)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_bkg = x_clean-exc_co_bkg
y_bkg = y_clean

popt_a_bkg, pcov_a_bkg = curve_fit(affine, x_bkg, y_bkg)
print(*popt_a_bkg)
print('--------------------------')


plume['Ratio_SIA_BC']=plume['SIA']/(plume['BC_STP']-exc_co_plume)
bkg['Ratio_SIA_BC']=bkg['SIA']/(bkg['BC_STP']-exc_co_bkg)






# %% Ratio BC:CO
list_exc_co=[]
Ratio_BC_CO_exc = []
rsquared=[]
xx=np.arange(0,100)

##**** plume*****###
x=plume['CO']
y=plume['BC_STP']* 1000

mask_plume = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_plume]
y_clean = y[mask_plume]

slope, intercept, r_value_plume, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co_plume = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co_plume)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_plume = y_clean/(x_clean-exc_co_plume)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_plume = x_clean-exc_co_plume
y_plume = y_clean

popt_a_plume, pcov_a_plume = curve_fit(affine, x_plume, y_plume)
print(*popt_a_plume)


###****-- bkg --****###
x=bkg['CO']
y=bkg['BC_STP']* 1000

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value_bkg, p_value, std_err = linregress(x_clean, y_clean)
#y_pred_plume2 = slope * x_clean + intercept

popt_a, pcov_a = curve_fit(affine_free, x_clean, y_clean)
print(*popt_a)

### Excess calculation ##
exc_co_bkg = - popt_a[1]/popt_a[0]#a et b (first order coefficients) 
list_exc_co.append(exc_co_bkg)
rsquared.append(round(np.corrcoef(x_clean, y_clean)[0,1],3))

BC_COexc_co_bkg = y_clean/(x_clean-exc_co_bkg)
#Ratio_BC_CO_exc.append(BC_COexc_co.mean())

x_bkg = x_clean-exc_co_bkg
y_bkg = y_clean

popt_a_bkg, pcov_a_bkg = curve_fit(affine, x_bkg, y_bkg)
print(*popt_a_bkg)
print('--------------------------')



### ----- *- Filtering points using BC:CO ratio in plume values using an interquentile analysis -* -------- ##
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 11.8,                    # Tamaño general de fuente
    'xtick.labelsize': 10.8,
    'ytick.labelsize': 10.8,
})

plume['Ratio_BC_CO']=(plume['BC_STP']* 1000)/(plume['CO']-exc_co_plume)
bkg['Ratio_BC_CO']=(bkg['BC_STP']* 1000)/(bkg['CO']-exc_co_bkg)

fig4, ax4 = plt.subplots(figsize=(4.5,3.5))
plt.subplots_adjust(left=0.15, bottom=0.15, right = 0.90, top=0.9, wspace=0, hspace=0)
#plt.title('ΔBC/ΔCO in-plume conditions',fontsize=17,pad=10)#

ax4.plot(x_plume, y_plume, 'o', color= 'red',label='In plume')
ax4.plot(xx, popt_a_plume*xx, '-', color= 'red', label=f'y={popt_a_plume[0]:.2f}')#& Rsquared:{r_value_plume:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
ax4.plot(x_bkg, y_bkg, '.', color= 'blue',label='Background')
ax4.plot(xx, popt_a_bkg*xx, '-', color= 'blue', label=f'y={popt_a_bkg[0]:.2f}')#  & Rsquared:{r_value_bkg:.2f} / 'y=' + str(round(popt_a_plume[0],2)))
ax4.legend()
ax4.set_ylabel('ΔBC')
ax4.set_xlabel('ΔCO')
ax4.set_ylim(0,400)
ax4.set_xlim(0,100)

# %% ### ------- *----- Figure 3: SSA vs BCFraction *-------------###
from scipy import stats

#plume.loc[(plume['BC_STP'] >= 0.1) & (plume['SSA_R'] == 1), 'SSA_R'] = np.nan

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 15.8,                    # Tamaño general de fuente
    'xtick.labelsize': 10.8,
    'ytick.labelsize': 10.8,
})

fig3, ax3 = plt.subplots(1, 3, figsize=(11.8, 3.5))
plt.subplots_adjust(left=0.10, bottom=0.20, right=0.95, top=0.79, wspace=0.35, hspace=0)

# --- PRIMER GRÁFICO: BCFra vs SSA_R ---
x = plume['BCFra']#BC_STP
y = plume['SSA_R']

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)
###--->> r_value es el coeficiente de pearson & R2 es r_value**2


# Error en la intersección
n = len(x_clean)
x_mean = np.mean(x_clean)
SE_intercept = std_err * np.sqrt(np.sum(x_clean**2) / (n * np.sum((x_clean - x_mean)**2)))

sns.regplot(x=x, y=y, ax=ax3[0], marker="x", color=".3", line_kws=dict(color="r"),label=rf"$Pearson Coefficient R = {abs(r_value):.3f}$")
ax3[0].set_xlabel('BC fraction')
ax3[0].set_ylabel('SSA$_{aer,630nm}$')
#ax3[0].set_ylim(0.74, 1.02)#0.95
#ax3[0].set_ylim(0, 0.1)
ax3[0].legend()


eq_text = (
    rf"$y = ({slope:.3f} \pm {std_err:.3f})x + ({intercept:.3f} \pm {SE_intercept:.3f})$" + "\n"
    rf"$Pearson coefficient R = {abs(r_value):.3f}$"
)
# ax3[0].text(0.05, 0.95, eq_text, transform=ax3[0].transAxes,
#             fontsize=11, verticalalignment='top',
#             bbox=dict(boxstyle="round", facecolor='white', alpha=0.5))

# fig3.text(0.27, 0.85, eq_text, fontsize=10, va='bottom', ha='center',
#           bbox=dict(boxstyle="round", facecolor='white', alpha=0.5))

# --- SEGUNDO GRÁFICO: MAC vs SSA_R ---
x = plume['MAC']
y = plume['SSA_R']

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)

# Error en la intersección
n = len(x_clean)
x_mean = np.mean(x_clean)
SE_intercept = std_err * np.sqrt(np.sum(x_clean**2) / (n * np.sum((x_clean - x_mean)**2)))

sns.regplot(x=x, y=y, ax=ax3[1], marker="x", color=".3", line_kws=dict(color="r"),label=rf"$Pearson Coefficient R = {abs(r_value):.3f}$")
ax3[1].set_xlabel('MAC$_{BC,630nm}$')
ax3[1].set_ylabel('SSA$_{aer,630nm}$')
ax3[1].set_ylim(0.74, 1.02)
ax3[1].legend()

eq_text = (
    rf"$y = ({slope:.3f} \pm {std_err:.3f})x + ({intercept:.3f} \pm {SE_intercept:.3f})$" + "\n"
    rf"$Pearson coefficient R = {abs(r_value):.3f}$"
)
# ax3[1].text(0.05, 0.95, eq_text, transform=ax3[1].transAxes,
#             fontsize=11, verticalalignment='top',
#             bbox=dict(boxstyle="round", facecolor='white', alpha=0.5))
# fig3.text(0.73, 0.85, eq_text, fontsize=10, va='bottom', ha='center',
#           bbox=dict(boxstyle="round", facecolor='white', alpha=0.5))

# --- TERCER GRÁFICO: BC mass Con vs SSA_R ---
x = plume['BC_STP']
y = plume['SSA_R']

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)

# Error en la intersección
n = len(x_clean)
x_mean = np.mean(x_clean)
SE_intercept = std_err * np.sqrt(np.sum(x_clean**2) / (n * np.sum((x_clean - x_mean)**2)))

sns.regplot(x=x, y=y, ax=ax3[2], marker="x", color=".3", line_kws=dict(color="r"),label=rf"$Pearson Coefficient R = {abs(r_value):.3f}$")
ax3[2].set_xlabel('BC (µg m$^{-3}$)')
ax3[2].set_ylabel('SSA$_{aer,630nm}$')
#ax3[2].set_ylim(0.74, 1.02)
ax3[2].legend()

eq_text = (
    rf"$y = ({slope:.3f} \pm {std_err:.3f})x + ({intercept:.3f} \pm {SE_intercept:.3f})$" + "\n"
    rf"$Pearson coefficient R = {abs(r_value):.3f}$"
)
# ax3[1].text(0.05, 0.95, eq_text, transform=ax3[1].transAxes,
#             fontsize=11, verticalalignment='top',
#             bbox=dict(boxstyle="round", facecolor='white', alpha=0.5))
# fig3.text(0.73, 0.85, eq_text, fontsize=10, va='bottom', ha='center',
#           bbox=dict(boxstyle="round", facecolor='white', alpha=0.5))

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 11.8,                    # Tamaño general de fuente
    'xtick.labelsize': 10.8,
    'ytick.labelsize': 10.8,
})

fig3, ax3 = plt.subplots(figsize=(3.5, 3.5))
plt.subplots_adjust(left=0.15, bottom=0.20, right=0.95, top=0.79, wspace=0.35, hspace=0)

# --- PRIMER GRÁFICO: BCFra vs SSA_R ---
x = plume['Ratio_BC_CO']#BC_STP
y = plume['MAC']

mask_bkg = ~np.isnan(x) & ~np.isnan(y)
x_clean = x[mask_bkg]
y_clean = y[mask_bkg]

slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)
###--->> r_value es el coeficiente de pearson & R2 es r_value**2


# Error en la intersección
n = len(x_clean)
x_mean = np.mean(x_clean)
SE_intercept = std_err * np.sqrt(np.sum(x_clean**2) / (n * np.sum((x_clean - x_mean)**2)))

sns.regplot(x=x, y=y, ax=ax3, marker="x", color=".3", line_kws=dict(color="r"),label=rf"$Pearson Coefficient R = {abs(r_value):.3f}$")
ax3.set_xlabel('ΔBC/ΔCO')
ax3.set_ylabel('MAC$_{BC,630nm}$')
ax3.set_ylim(0, 30)#0.95
ax3.set_xlim(1.8,6)
ax3.legend()


fig2, ax1 = plt.subplots(figsize=(4.5,3.5))
plt.subplots_adjust(left=0.20, bottom=0.25, right = 0.90, top=0.8, wspace=0, hspace=0)
sc=ax1.scatter(plume2['MAC'], plume2['Ratio_OA_BC'], s=50, c=plume2['RH'], cmap='jet',vmin=plume2['RH'].quantile(0.25), vmax=plume2['RH'].quantile(0.75))
ax1.set_ylabel('ΔOA/ΔBC')
ax1.set_xlabel('MAC$_{BC,630nm}$')
cbar = plt.colorbar(sc)
cbar.set_label('RH (%)')




############################################### THE END ###########################################
###################################################################################################"

# %% --------------------------------------- Map -------------------------------- ###
from cartopy.io.img_tiles import GoogleTiles
import cartopy.crs as ccrs
import cartopy.geodesic as cgeo
from cartopy.io.img_tiles import Stamen
import cartopy.feature as cfeature
import cartopy.io.img_tiles as cimgt
import matplotlib.patheffects as pe
import shapely
import cartopy
import PIL
import xarray as xr
import netCDF4 as nc
import netCDF4


### -- SAFIR -- ###
dir_path = '/home/velazqueza/ACROSS_spyder/SAFIR/TERMODYNAMICS/L2/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
file_type='*.nc'
dir_files = glob.glob(dir_path+file_type)# dir_files.append(glob.glob(dir_path+file_type))
dir_files = sorted(dir_files)

def lit_fichier(chemin_Safire_vol25,mois,jour):
    nc = netCDF4.Dataset(chemin_Safire_vol25)
    print(nc)
    df = pd.DataFrame()
    df['Tmp'] = nc.variables['time'][:]
    df['TIME'] = pd.to_datetime(df['Tmp'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')# redondear los segundos
    
    df.drop(columns=['Tmp'],inplace=True)
    
    df['LAT'] = nc.variables['LATITUDE'][:]
    df['LON'] = nc.variables['LONGITUDE'][:]
    df['ALT'] = nc.variables['ALTITUDE'][:]
    
    # df['WD'] = nc.variables['WD'][:]
    df['WS'] = nc.variables['WS'][:]
    # df['T'] = nc.variables['TEMP1'][:]
    # df['RH'] = nc.variables['RH1'][:]
    # df['PRESS'] = nc.variables['PRES'][:]
    # df['Mixing_ratio'] = nc.variables['MR3'][:]
    # df['PRESS_ALT'] = nc.variables['ALTP1'][:]
    
    df.set_index('TIME',inplace=True)
    df=df.resample('1T').mean()
    df.reset_index('TIME',inplace=True)
    return df

# F24_SAFIR = lit_fichier(dir_files[1],6,17)
vol25_SAFIR = lit_fichier(dir_files[2],6,18)
vol26_SAFIR = lit_fichier(dir_files[3],6,21)
# F27_SAFIR = lit_fichier(dir_files[4],6,22)
vol28_SAFIR = lit_fichier(dir_files[5],6,23)
vol29_SAFIR = lit_fichier(dir_files[6],6,25)
vol30_SAFIR = lit_fichier(dir_files[7],6,27)
vol31_SAFIR = lit_fichier(dir_files[8],6,28)
vol32_SAFIR = lit_fichier(dir_files[9],6,29)
vol33_SAFIR = lit_fichier(dir_files[10],7,1)
vol34_SAFIR = lit_fichier(dir_files[11],7,2)
vol35_SAFIR = lit_fichier(dir_files[12],7,4)
vol36_SAFIR = lit_fichier(dir_files[13],7,5)

## *-*-* Clean the time series *-*-* ###
df_peaks_time=pd.read_csv('/home/velazqueza/ACROSS_spyder/SP2/ACROSS_Time_Flights_v2.csv',sep=',')
Start_df = pd.to_datetime(df_peaks_time['StartTime'], format='%Y-%m-%d %H:%M:%S')
End_df = pd.to_datetime(df_peaks_time['EndTime'], format='%Y-%m-%d %H:%M:%S')

# Create an empty list to store the filtered dataframes
cut_Rdataframes = {}
flights_plume = [vol25_SAFIR,vol26_SAFIR,vol28_SAFIR,vol29_SAFIR,vol30_SAFIR,vol31_SAFIR,vol32_SAFIR,vol33_SAFIR,vol34_SAFIR,vol35_SAFIR,vol36_SAFIR]

# Loop through each start and end dataframe
for i in range(len(df_peaks_time)):
    start_df = Start_df[i]
    end_df = End_df[i]
    
    for j in range(len(flights_plume)):
        main_df = flights_plume[j]
       # print(main_df)
        
        # Filter the main dataframe based on the start and end points
        filtered_df = main_df[(main_df['TIME'] >= start_df) & (main_df['TIME'] <=  end_df)]
        #filtered_df = main_df[main_df['TIME'] <=  end_df]

        # Do further operations on the filtered dataframe
        # For example, print the filtered dataframe
        print("Filtered DataFrame for iteration", i, "in main DataFrame", j)
        print(filtered_df)
        print("------------------------------------")
        
        # Store the filtered dataframe in the cut_dataframes dictionary
        if j not in cut_Rdataframes:
            cut_Rdataframes[j] = [filtered_df]
        else:
            cut_Rdataframes[j].append(filtered_df)
            


# dummy=cut_Rdataframes[0]
# vol25_SAF=dummy[0]

dummy=cut_Rdataframes[0]
vol26_SAF=dummy[0]


dummy=cut_Rdataframes[1]
vol28_SAF=dummy[1]

dummy=cut_Rdataframes[2]
vol29_SAF=dummy[2]


dummy=cut_Rdataframes[2]
vol30_SAF=dummy[2]


dummy=cut_Rdataframes[3]
vol31_SAF=dummy[3]

dummy=cut_Rdataframes[4]
vol32_SAF=dummy[4]


dummy=cut_Rdataframes[5]
vol33_SAF=dummy[5]


dummy=cut_Rdataframes[6]
vol34_SAF=dummy[6]

dummy=cut_Rdataframes[7]
vol35_SAF=dummy[7]


dummy=cut_Rdataframes[8]
vol36_SAF=dummy[8]

vols_SAF = [vol26_SAF, vol28_SAF, vol29_SAF, vol30_SAF, vol32_SAF, vol33_SAF, vol34_SAF, vol35_SAF, vol36_SAF]


plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.8,                    # Tamaño general de fuente
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
})

tiler = GoogleTiles(style="satellite")
#tiler = Stamen('terrain-background')  # más estable

mercator = tiler.crs

fig = plt.figure(figsize=(3.5,3.5))#6,6
plt.subplots_adjust(left=0.16, bottom=0.15, right=0.85, top=0.90)
ax = fig.add_subplot(1, 1, 1, projection=mercator)
ax.set_extent([-0.5,5,47.4,50.6], crs=ccrs.PlateCarree())##---->-0.5,4.6,47.5,50.42
ax.add_image(tiler, 8)#10
ax.coastlines('10m')

####------ add circles and text ------ ####
lat_Pontoise, lon_Pontoise=49.0548,2.0227
lat_Rambouillet, lon_Rambouillet=48.686669, 1.704354
lat_Paris,lon_Paris = 48.864716, 2.349014
lat_SIRTA,lon_SIRTA = 48.71725, 2.2088
ccol,lw = 'black',0.5


list_r = [5000,18000,50000,100000,150000,200000]
for radius in list_r : 
    circle_points = cgeo.Geodesic().circle(lon=lon_Paris, lat=lat_Paris, radius=radius)
    geom = shapely.geometry.Polygon(circle_points)
    ax.add_geometries((geom,), crs=ccrs.PlateCarree(),edgecolor=ccol, facecolor='none', linestyle = '-.',linewidth=lw)
    stroke = [pe.Stroke(linewidth=5, foreground='black'), pe.Normal()]

## affichage des bords et de la grille:
gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(),color='k',lw=0.2)
gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
gl.xlabels_top = False
gl.ylabels_left = True
gl.ylabels_right = False


#flights_of_interest = [0,1,5,7]
flights_of_interest = [0,1,2,3,4,5,6,7,8]

for i in flights_of_interest:

    ax.plot(vols_SAF[i]['LON'],vols_SAF[i]['LAT'],'-w',transform=ccrs.PlateCarree(), zorder=2, linewidth=1)

stop

scatter_plot2 = ax.scatter(plume['LON'],plume['LAT'], s=10, 
                            c=plume['Age'], cmap='viridis',
                            vmin=plume['Age'].quantile(0.25), vmax=plume['Age'].quantile(0.75), transform=ccrs.PlateCarree(), zorder=3)

    # cb = fig.colorbar(contour, ax=ax, orientation='horizontal', fraction=0.046, pad=0.12)#, shrink=0.8
    # cb.set_label('BC$_{simulated}$ Paris-to-regional ratio (A.U)', fontsize=10)

    # cbar2 = plt.colorbar(scatter_plot, ax=ax, orientation='horizontal', fraction=0.046, pad=0.10)
    # cbar2.set_label("BC$_{observed}$ (µg m$^{-3}$)",size=10)

cbar3 = plt.colorbar(scatter_plot2, ax=ax, orientation='vertical', fraction=0.046, pad=0.12)
cbar3.set_label("Plume age (hours)",size=10)#Age of trajectory



# %% ---------------- Previous graph--------###
#treshold1_RH=plume2[plume2['RH']>=60]#plume2['tmp_hrs'][plume2['RH']>=63],plume2['MAC'][plume2['RH']>=63]
#treshold2_RH=plume2[plume2['RH']<60]#plume2['tmp_hrs'][plume2['RH']<60],plume2['MAC'][plume2['RH']<60]

# flight_labels = treshold1_RH['Flight'].astype(str).unique()
# flight_codes = {flight: i for i, flight in enumerate(flight_labels)}
# treshold1_RH['Flight_code'] = treshold1_RH['Flight'].map(flight_codes)

# fig2, ax1 = plt.subplots(figsize=(4,4))
# plt.subplots_adjust(left=0.20, bottom=0.25, right = 0.90, top=0.8, wspace=0, hspace=0)
# sc=ax1.scatter(treshold1_RH['tmp_hrs'],treshold1_RH['MAC'], s=50, c=treshold1_RH['Flight_code'], cmap='jet')
# cbar = plt.colorbar(sc, ax=ax1, ticks=np.arange(len(flight_labels)))
# cbar.set_label('Flight', fontsize=12)
# cbar.set_ticklabels(flight_labels)
# ax1.set_xlabel('Transport time in hours',size=14)
# ax1.set_ylabel('MAC$_{BC,630nm}$',size=14)

mean_MACT1 = []
mean_MACT2 = []
mean_T1 = []
mean_T2 = []


fig, ax = plt.subplots(figsize=(6,4))
plt.subplots_adjust(left=0.18, bottom=0.20, right = 0.70, top=0.85, wspace=0, hspace=0)

#ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
#twin1 = ax.twinx()

# for df in dfs_tresholds:
    
#     # df1_treshold=df[df['RH']>=60]#plume2['tmp_hrs'][plume2['RH']>=63],plume2['MAC'][plume2['RH']>=63]
#     # df2_treshold=df[df['RH']<60]
    
#     df1_treshold=df[df['Ratio_OA_BC']>=0.45]##treshold Org mass -> 2.5, OA fraction<=0.62, SIA>=1.4
#     df2_treshold=df[df['Ratio_OA_BC']<0.45]

for df in plume_tresholds:

    df1_treshold = df[df['Ratio_OA_BC'] >= 0.45]
    df2_treshold = df[df['Ratio_OA_BC'] < 0.45]

    # df1_treshold = df[df['Ratio_OA_BC'] >= 0.034]
    # df2_treshold = df[df['Ratio_OA_BC'] < 0.034]

    # Verificar que ambos grupos tienen al menos 4 puntos
    # if len(df1_treshold) < 3 or len(df2_treshold) < 3:
    #     continue  # Saltar esta iteración del loop
    
    #mean_SSAR.append(round(df1_treshold['RH'].quantile(0.50),5))
    #mean_SSAR2.append(round(df2_treshold['RH'].quantile(0.50),5))
    
    mean_MACT1.append(round(df1_treshold['MAC'].quantile(0.50),1))
    mean_MACT2.append(round(df2_treshold['MAC'].quantile(0.50),1))
    
    mean_T1.append(round(df1_treshold['relative_time'].quantile(0.50),1))
    mean_T2.append(round(df2_treshold['relative_time'].quantile(0.50),1))
    
    # MAC_ref = 6.5 #5.7 ##---> Mie code with size distribution measured / 6.5 --> Bond et al
    MAC_ref = mean_MACT1[0]
    MAC_ref2 = mean_MACT2[0]
    
    df1_treshold['MAC2']=df1_treshold['MAC']/MAC_ref
    df2_treshold['MAC2']=df2_treshold['MAC']/MAC_ref2
    
    
    xerr1 = [df1_treshold['relative_time'].quantile(0.50) - df1_treshold['relative_time'].quantile(0.25), 
            df1_treshold['relative_time'].quantile(0.75) - df1_treshold['relative_time'].quantile(0.50)]
    yerr1 = [df1_treshold['MAC2'].quantile(0.50) - df1_treshold['MAC2'].quantile(0.25),
            df1_treshold['MAC2'].quantile(0.75) - df1_treshold['MAC2'].quantile(0.50)]
    
    xerr_mean1 = np.mean(xerr1)
    yerr_mean1 = np.mean(yerr1)
    
    xerr2 = [df2_treshold['relative_time'].quantile(0.50) - df2_treshold['relative_time'].quantile(0.25), 
            df2_treshold['relative_time'].quantile(0.75) - df2_treshold['relative_time'].quantile(0.50)]
    yerr2 = [df2_treshold['MAC2'].quantile(0.50) - df2_treshold['MAC2'].quantile(0.25),
            df2_treshold['MAC2'].quantile(0.75) - df2_treshold['MAC2'].quantile(0.50)]
    
    xerr_mean2 = np.mean(xerr2)
    yerr_mean2 = np.mean(yerr2)
    
    # ax.plot(df1_treshold['tmp_hrs'].quantile(0.50),df1_treshold['MAC2'].quantile(0.50),'-.', markersize=4,color='red',label='RH% > 60')
    # ax.plot(df2_treshold['tmp_hrs'].quantile(0.50),df1_treshold['MAC2'].quantile(0.50),'-.', markersize=4,color='blue',label='RH% < 60')
    
    # ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
    
    ax.plot(df1_treshold['relative_time'],df1_treshold['MAC2'],'o', markersize=4,color=(0,0,1,0.15))
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F26'],df1_treshold['MAC2'][df1_treshold['Flight']=='F26'],'o', markersize=4,color='blue')#,label=vols[0])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F28'],df1_treshold['MAC2'][df1_treshold['Flight']=='F28'],'o', markersize=4,color='blue')#,label=vols[1])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F29'],df1_treshold['MAC2'][df1_treshold['Flight']=='F29'],'o', markersize=4,color='blue')#,label=vols[2])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F30'],df1_treshold['MAC2'][df1_treshold['Flight']=='F30'],'o', markersize=4,color='blue')#,label=vols[3])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F32'],df1_treshold['MAC2'][df1_treshold['Flight']=='F32'],'o', markersize=4,color='blue')#,label=vols[4])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F33'],df1_treshold['MAC2'][df1_treshold['Flight']=='F33'],'o', markersize=4,color='blue')#,label=vols[5])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F34'],df1_treshold['MAC2'][df1_treshold['Flight']=='F34'],'o', markersize=4,color='blue')#,label=vols[6])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F35'],df1_treshold['MAC2'][df1_treshold['Flight']=='F35'],'o', markersize=4,color='blue')#,label=vols[7])
    # ax.plot(df1_treshold['tmp_hrs'][df1_treshold['Flight']=='F36'],df1_treshold['MAC2'][df1_treshold['Flight']=='F36'],'o', markersize=4,color='blue')#,label=vols[8])
    
    ax.errorbar(df1_treshold['relative_time'].quantile(0.50), 
                df1_treshold['MAC2'].quantile(0.50), 
                xerr=xerr_mean1, 
                yerr=yerr_mean1, 
                color = 'blue', fmt='s-', capsize=6)
    
    ax.plot(df2_treshold['relative_time'], df2_treshold['MAC2'], 'o', markersize=4, color=(1,0,0,0.15))
    # Solo graficar df2_treshold si tiene más de 2 puntos
    if len(df2_treshold) > 2:
        
        ax.errorbar(df2_treshold['relative_time'].quantile(0.50), 
                    df2_treshold['MAC2'].quantile(0.50), 
                    xerr=np.mean([df2_treshold['relative_time'].quantile(0.50) - df2_treshold['relative_time'].quantile(0.25), 
                                  df2_treshold['relative_time'].quantile(0.75) - df2_treshold['relative_time'].quantile(0.50)]), 
                    yerr=np.mean([df2_treshold['MAC2'].quantile(0.50) - df2_treshold['MAC2'].quantile(0.25), 
                                  df2_treshold['MAC2'].quantile(0.75) - df2_treshold['MAC2'].quantile(0.50)]), 
                    color='red', fmt='s-', capsize=6)
    
    
    ###*******--------------------------------------------------------------------------*****#####
#     xerr1 = [df1_treshold['tmp_hrs'].quantile(0.50) - df1_treshold['tmp_hrs'].quantile(0.25), 
#             df1_treshold['tmp_hrs'].quantile(0.75) - df1_treshold['tmp_hrs'].quantile(0.50)]
#     yerr1 = [df1_treshold['RH'].quantile(0.50) - df1_treshold['RH'].quantile(0.25),
#             df1_treshold['RH'].quantile(0.75) - df1_treshold['RH'].quantile(0.50)]
    
#     xerr_mean1 = np.mean(xerr1)
#     yerr_mean1 = np.mean(yerr1)
    
#     xerr2 = [df2_treshold['tmp_hrs'].quantile(0.50) - df2_treshold['tmp_hrs'].quantile(0.25), 
#             df2_treshold['tmp_hrs'].quantile(0.75) - df2_treshold['tmp_hrs'].quantile(0.50)]
#     yerr2 = [df2_treshold['RH'].quantile(0.50) - df2_treshold['RH'].quantile(0.25),
#             df2_treshold['RH'].quantile(0.75) - df2_treshold['RH'].quantile(0.50)]
    
#     xerr_mean2 = np.mean(xerr2)
#     yerr_mean2 = np.mean(yerr2)
    
#     twin1.errorbar(df1_treshold['tmp_hrs'].quantile(0.50),df1_treshold['RH'].quantile(0.50),xerr=xerr_mean1,yerr=yerr_mean1,color='blue',fmt='o-', capsize=4)
#     twin1.errorbar(df2_treshold['tmp_hrs'].quantile(0.50),df2_treshold['RH'].quantile(0.50),xerr=xerr_mean2,yerr=yerr_mean2,color='red',fmt='o-', capsize=4)
#     ###*******--------------------------------------------------------------------------*****#####
    

# twin1.set_ylabel('RH %',size =12)
# twin1.plot(mean_T1,mean_SSAR,'-', markersize=4,color='blue')#,label='RH%')
# twin1.plot(mean_T2,mean_SSAR2,'-', markersize=4,color='red')#,label='RH < 60%')
#twin1.set_ylim(0.25,0.85)
#twin1.legend(loc='upper right')

ax.set_ylabel('Δ MAC$_{BC,630nm}$ ',size =12)#('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =12)Absorption enhacement
ax.set_xlabel('Relative plume age Δt (hours)',size =12)
ax.set_ylim(0.5,2.3)#ax.set_ylim(0.5,4.75)
ax.set_xlim(0.12,6.5)


# Median_tmp_RH1 =[0,mean_T1[0],mean_T1[1],mean_T1[2],mean_T1[3]]
# Median_MAC_RH1 =[MAC_ref,mean_MACT1[0],mean_MACT1[1],mean_MACT1[2],mean_MACT1[3]]

# Median_tmp_RH2 =[0,mean_T2[0],mean_T2[1],mean_T2[2],mean_T2[3]]
# Median_MAC_RH2 =[MAC_ref,mean_MACT2[0],mean_MACT2[1],mean_MACT2[2],mean_MACT2[3]]

# ax.plot(Median_tmp_RH1,np.array(Median_MAC_RH1)/MAC_ref,'-.', markersize=4,color='blue',label='RH > 60%')
# ax.plot(Median_tmp_RH2,np.array(Median_MAC_RH2)/MAC_ref,'-.', markersize=4,color='red',label='RH < 60%')#mean_MACT2

# ax.axhline(y = 1, xmin=0, xmax=20, color = 'slategrey', linestyle ='-', label = 'MAC$_{BCfresh}$')

ax.plot(mean_T1,np.array(mean_MACT1)/MAC_ref,'-', markersize=4,color='blue',label='ΔOA/ΔBC >= 0.45')#RH > 60%
ax.plot(mean_T2,np.array(mean_MACT2)/MAC_ref2,'-', markersize=4,color='red',label='ΔOA/ΔBC < 0.45')#mean_MACT2RH < 60%

# ax.plot(mean_T1,np.array(mean_MACT1)/MAC_ref,'-.', markersize=4,color='blue',label='OA fraction >= 0.62')#RH > 60%
# ax.plot(mean_T2[0:2],np.array(mean_MACT2[0:2])/MAC_ref2,'-.', markersize=4,color='red',label='OA fraction < 0.62')#mean_MACT2RH < 60%


ax.legend(loc='upper left')#(bbox_to_anchor=(1.05, 1.0), loc='upper left')

# fig2, ax = plt.subplots(figsize=(8,5))  # x filas, x columnas
# plt.subplots_adjust(left=0.10, bottom=0.25, right = 0.75, top=0.9, wspace=0, hspace=0)
# sc=ax.scatter(plume2['tmp_hrs'], plume2['MAC'], s=50, c=plume2['OrgSO4'], cmap='jet',vmin=plume2['OrgSO4'].quantile(0.25),vmax=plume2['OrgSO4'].quantile(0.75))
# cbar = plt.colorbar(sc)
# cbar.set_label('SO4/Org',size=12)
# ax.set_ylabel('MAC$_{BC}$ at 630 nm [g$^{-1}$ m$^{2}$]',size =12)
# ax.set_xlabel('Processing time [Hours]',size =12)

delta_MAC_total = mean_MACT1[-1]-mean_MACT1[0]
delta_time_total = mean_T1[-1]-mean_T1[0]

if delta_time_total !=0:
    tasa_cambio_promedio = delta_MAC_total/delta_time_total
    print(f"Tasa de cambio promedio: {tasa_cambio_promedio: .2f} m2 g-1 h-1")
else:
    print("No se puede calcular la tasa")



# %% ### ----- *- Figure  MAC values in error bars -* -------- ##

### Previous version

# Inicializar listas
mean_T1, mean_BC, mean_SSAR, mean_OA_BC = [], [], [], []

# Crear figura y ejes
fig, ax = plt.subplots(figsize=(7,5))
plt.subplots_adjust(left=0.18, bottom=0.2, right=0.70, top=0.88)

# Ejes secundarios
twin1 = ax.twinx()
# twin2 = ax.twinx()
# twin2.spines['right'].set_position(('axes', 1.20))  # Mover eje derecho derecho

# Colores
color_bc = 'black'
color_ssa = 'darkred'
color_ratio = 'gray'

for df in plume_tresholds:
    # Obtener medianas y errores
    t, t_err = get_median_and_error(df, 'relative_time')

    # ssa, ssa_err = get_median_and_error(df, 'SSA_R')
    # mean_SSAR.append(ssa)
    # ax.errorbar(t, ssa, xerr=t_err, yerr=ssa_err, color=color_ssa, fmt='s', capsize=4)

    bc, bc_err = get_median_and_error(df, 'BCFra')
    mean_T1.append(t)
    mean_BC.append(bc)
    ax.errorbar(t, bc, xerr=t_err, yerr=bc_err, color=color_bc, fmt='s', capsize=4)

    ratio, ratio_err = get_median_and_error(df, 'MAC')
    mean_OA_BC.append(ratio)
    twin1.errorbar(t, ratio, xerr=t_err, yerr=ratio_err, color=color_ratio, fmt='s', capsize=4)

# Plot lines connecting points
ax.plot(mean_T1, mean_BC, '-', color=color_bc, label='BC fraction')
# ax.plot(mean_T1, mean_SSAR, '-', color=color_ssa, label='SSA$_{aer}$ 630 nm')
twin1.plot(mean_T1, mean_OA_BC, '-', color=color_ratio, label='MAC (m$^2$ g$^{-1}$)')

# Etiquetas y límites
ax.set_xlabel('Relative plume age Δt (hours)', fontsize=12)
# ax.set_ylabel('SSA$_{aer}$ 630 nm', color=color_ssa, fontsize=12)
# ax.set_ylim(0.75,0.90)
ax.set_ylabel('BC fraction', color=color_bc, fontsize=12)
#twin1.set_ylim(0.,0.90)
twin1.set_ylabel('MAC (m$^2$ g$^{-1}$)', color=color_ratio, fontsize=12)
twin1.set_ylim(2.5,23)

# Personalizar ticks de color para coincidir con líneas
ax.tick_params(axis='y', labelcolor=color_bc)
#ax.tick_params(axis='y', labelcolor=color_ssa)
twin1.tick_params(axis='y', labelcolor=color_ratio)

# Título opcional
#plt.title('Evolution of Aerosol Properties with Plume Age', fontsize=13)

# Combinar leyendas
# lines, labels = [], []
# for axis in [ax, twin1, twin2]:
#     line, label = axis.get_legend_handles_labels()
#     lines += line
#     labels += label
#ax.legend(lines, labels, loc='upper left', fontsize=10)

# y_median = bkg['SSA_R'].mean()#quantile(0.50)
# ax.plot([mean_T1[0], mean_T1[3]], [y_median, y_median], color='darkred', linestyle='--')#ax.axhline(y=y_median, color='k', linestyle='-')#, label='BC background')

y_median = bkg['BCFra'].mean()#quantile(0.50)
ax.plot([mean_T1[0], mean_T1[3]], [y_median, y_median], color='k', linestyle='--')#ax.axhline(y=y_median, color='k', linestyle='-')#, label='BC background')
#twin1.fill_between(mean_T1,bkg['BCFra'].quantile(0.10), bkg['BCFra'].quantile(0.75), color='black', label='BC$_{background}$', alpha=0.5)

y_median = bkg['MAC'].mean()#quantile(0.50)
twin1.plot([mean_T1[0], mean_T1[3]], [y_median, y_median], color='grey', linestyle='--')#ax.axhline(y=y_median, color='k', linestyle='-')#, label='BC background')
#twin2.fill_between(mean_T1,bkg['MAC'].quantile(0.25), bkg['MAC'].quantile(0.75), color='black', label='MAC$_{background}$', alpha=0.5)


# %% ### ----- *- Test -* -------- ##

# Inicializar listas
mean_T1, mean_BC, mean_SSAR, mean_OA_BC = [], [], [], []

# Crear figura y ejes
fig, ax = plt.subplots(figsize=(7,5))
plt.subplots_adjust(left=0.18, bottom=0.2, right=0.70, top=0.88)

# Ejes secundarios
twin1 = ax.twinx()
twin2 = ax.twinx()
twin2.spines['right'].set_position(('axes', 1.20))  # Mover eje derecho derecho

# Colores
color_bc = 'black'
color_ssa = 'darkred'
color_ratio = 'green'

for df in plume_tresholds:
    # Obtener medianas y errores
    t, t_err = get_median_and_error(df, 'relative_time')

    ssa, ssa_err = get_median_and_error(df, 'SSA_R')
    mean_SSAR.append(ssa)
    ax.errorbar(t, ssa, xerr=t_err, yerr=ssa_err, color=color_ssa, fmt='s', capsize=4)

    bc, bc_err = get_median_and_error(df, 'BCFra')
    mean_T1.append(t)
    mean_BC.append(bc)
    twin1.errorbar(t, bc, xerr=t_err, yerr=bc_err, color=color_bc, fmt='s', capsize=4)

    ratio, ratio_err = get_median_and_error(df, 'Ratio_OA_BC')
    mean_OA_BC.append(ratio)
    twin2.errorbar(t, ratio, xerr=t_err, yerr=ratio_err, color=color_ratio, fmt='s', capsize=4)

# Plot lines connecting points
twin1.plot(mean_T1, mean_BC, '-', color=color_bc, label='BC fraction')
ax.plot(mean_T1, mean_SSAR, '-', color=color_ssa, label='SSA$_{aer}$ 630 nm')
twin2.plot(mean_T1, mean_OA_BC, '-', color=color_ratio, label='ΔOA/ΔCO')

# Etiquetas y límites
ax.set_xlabel('Relative plume age Δt (hours)', fontsize=12)
ax.set_ylabel('SSA$_{aer}$ 630 nm', color=color_ssa, fontsize=12)
ax.set_ylim(0.75,0.90)
twin1.set_ylabel('BC fraction', color=color_bc, fontsize=12)
#twin1.set_ylim(0.,0.90)
twin2.set_ylabel('ΔOA/ΔBC', color=color_ratio, fontsize=12)
#twin2.set_ylim(0.2,0.7)

# Personalizar ticks de color para coincidir con líneas
twin1.tick_params(axis='y', labelcolor=color_bc)
ax.tick_params(axis='y', labelcolor=color_ssa)
twin2.tick_params(axis='y', labelcolor=color_ratio)

# Título opcional
#plt.title('Evolution of Aerosol Properties with Plume Age', fontsize=13)

# Combinar leyendas
lines, labels = [], []
for axis in [ax, twin1, twin2]:
    line, label = axis.get_legend_handles_labels()
    lines += line
    labels += label
#ax.legend(lines, labels, loc='upper left', fontsize=10)

y_median = bkg['BCFra'].quantile(0.50)
twin1.plot([mean_T1[0], mean_T1[3]], [y_median, y_median], color='k', linestyle='-')#ax.axhline(y=y_median, color='k', linestyle='-')#, label='BC background')
twin1.fill_between(mean_T1,bkg['BCFra'].quantile(0.10), bkg['BCFra'].quantile(0.75), color='black', label='BC$_{background}$', alpha=0.5)

# y_median = bkg['Ratio_OA_BC'].quantile(0.50)
# twin2.plot([mean_T1[0], mean_T1[3]], [y_median, y_median], color='green', linestyle='-')#ax.axhline(y=y_median, color='k', linestyle='-')#, label='BC background')
# twin2.fill_between(mean_T1,bkg['Ratio_OA_BC'].quantile(0.25), bkg['Ratio_OA_BC'].quantile(0.75), color='green', label='MAC$_{background}$', alpha=0.5)

# %%
stop

mean_T1, mean_BC, mean_SSAR, mean_OA_BC = [], [], [], []

# Crear figura y ejes
fig, ax = plt.subplots(figsize=(7,5))
plt.subplots_adjust(left=0.18, bottom=0.2, right=0.70, top=0.88)

# Ejes secundarios
twin1 = ax.twinx()
#twin2 = ax.twinx()
#twin2.spines['right'].set_position(('axes', 1.20))  # Mover eje derecho derecho

# Colores
color_bc = 'indigo'
color_ssa = 'red'
color_ratio = 'green'

for df in plume_tresholds:
    # Obtener medianas y errores
    t, t_err = get_median_and_error(df, 'relative_time')

    ratio, ratio_err = get_median_and_error(df, 'Ratio_OA_BC')
    mean_OA_BC.append(ratio)
    ax.errorbar(t, ratio, xerr=t_err, yerr=ratio_err, color=color_ratio, fmt='s', capsize=4)

    bc, bc_err = get_median_and_error(df, 'PCA')
    mean_T1.append(t)
    mean_BC.append(bc)
    twin1.errorbar(t, bc, xerr=t_err, yerr=bc_err, color=color_bc, fmt='s', capsize=4)

    # ssa, ssa_err = get_median_and_error(df, 'ABS_R')
    # mean_SSAR.append(ssa)
    # twin2.errorbar(t, ssa, xerr=t_err, yerr=ssa_err, color=color_ssa, fmt='s', capsize=4)


# Plot lines connecting points
twin1.plot(mean_T1, mean_BC, '-', color=color_bc, label='PCA')
#twin2.plot(mean_T1, mean_SSAR, '-', color=color_ssa, label='Absorption$_{aer}$ 630 nm')
ax.plot(mean_T1, mean_OA_BC, '-', color=color_ratio, label='ΔOA/ΔBC')

# Etiquetas y límites
ax.set_xlabel('Relative plume age Δt (hours)', fontsize=12)
twin1.set_ylabel('log(O$_3$/NOx)', color=color_bc, fontsize=12)
#twin2.set_ylabel('Absorption$_{aer}$ 630 nm', color=color_ssa, fontsize=12)
ax.set_ylabel('ΔOA/ΔBC', color=color_ratio, fontsize=12)

# Personalizar ticks de color para coincidir con líneas
twin1.tick_params(axis='y', labelcolor=color_bc)
#twin2.tick_params(axis='y', labelcolor=color_ssa)
ax.tick_params(axis='y', labelcolor=color_ratio)

# Título opcional
#plt.title('Evolution of Aerosol Properties with Plume Age', fontsize=13)

# Combinar leyendas
lines, labels = [], []
for axis in [ax, twin1, twin2]:
    line, label = axis.get_legend_handles_labels()
    lines += line
    labels += label
#ax.legend(lines, labels, loc='upper left', fontsize=10)

# y_median = bkg['BC_STP'].quantile(0.50)
# ax.plot([mean_T1[0], mean_T1[3]], [y_median, y_median], color='k', linestyle='-')#ax.axhline(y=y_median, color='k', linestyle='-')#, label='BC background')
# ax.fill_between(mean_T1,bkg['BC_STP'].quantile(0.25), bkg['BC_STP'].quantile(0.75), color='black', label='BC$_{background}$', alpha=0.5)

# %%
def plot_stacked(t_age, WSOC, SO4, NH4, NO3, title):
    width = 0.6

    plt.figure(figsize=(8,5))

    plt.bar(t_age, WSOC, color="khaki", label="WSOC / BC")
    plt.bar(t_age, SO4, bottom=WSOC, color="lightcoral", label="SO₄ / BC")

    bottom2 = np.array(WSOC) + np.array(SO4)
    plt.bar(t_age, NH4, bottom=bottom2, color="lightgreen", label="NH₄ / BC")

    bottom3 = bottom2 + np.array(NH4)
    plt.bar(t_age, NO3, bottom=bottom3, color="mediumpurple", label="NO₃ / BC")

    plt.ylabel("X / BC mass ratio")
    plt.xlabel("t_age (h)")
    plt.title(title)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    for i in range(len(t_age)):
        total = WSOC[i] + SO4[i] + NH4[i] + NO3[i]
        plt.text(t_age[i], total + 0.1, f"{total:.1f}", ha="center")

    plt.tight_layout()
    plt.show()

# Figura RH >= 60
plot_stacked(t_age, WSOC_high, SO4_high, NH4_high, NO3_high,
             "Ratio X/BC para RH ≥ 60")

# Figura RH < 60
plot_stacked(t_age, WSOC_low, SO4_low, NH4_low, NO3_low,
             "Ratio X/BC para RH < 60")


# %% ------> K-neighbors models: Eabs, RH, Mass ratios of AMS aerosols species ------###
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.neighbors import KNeighborsClassifier

vars_cluster = plume[['Eabs', 'RH', 'Ratio_OA_BC', 'Ratio_SIA_BC']].dropna()
scaler = StandardScaler()

X = vars_cluster[['Ratio_OA_BC', 'Ratio_SIA_BC']]
y = vars_cluster[['Eabs']]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
scaled_X_train = scaler.fit_transform(X_train)

X_plot = X[["RH", "Eabs"]]
X_plot_scaled = scaler.fit_transform(X_plot)
clf = KNeighborsClassifier(n_neighbors=20)


def fit_and_plot_model(X_plot, y, clf, ax):
    clf.fit(X_plot, y)
    disp = DecisionBoundaryDisplay.from_estimator(
        clf,
        X_plot,
        response_method="predict",
        alpha=0.5,
        ax=ax,
    )
    disp.ax_.scatter(X_plot["proline"], X_plot["hue"], c=y, s=20, edgecolor="k")
    disp.ax_.set_xlim((X_plot["proline"].min(), X_plot["proline"].max()))
    disp.ax_.set_ylim((X_plot["hue"].min(), X_plot["hue"].max()))
    return disp.ax_


fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 6))

fit_and_plot_model(X_plot, y, clf, ax1)
ax1.set_title("KNN without scaling")

fit_and_plot_model(X_plot_scaled, y, clf, ax2)
ax2.set_xlabel("scaled proline")
ax2.set_ylabel("scaled hue")
_ = ax2.set_title("KNN with scaling")