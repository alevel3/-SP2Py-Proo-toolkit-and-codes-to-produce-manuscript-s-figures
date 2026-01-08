#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 14:34:36 2025

@author: velazqueza
"""

### *-*- 1. Import of modules -*-*###
import os
import sys
import netCDF4
import netCDF4 as nc
import numpy as np
import pandas as pd
import datetime 
import datetime as dt
import glob
import math

from cartopy.io.img_tiles import Stamen
from cartopy.io.img_tiles import GoogleTiles
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.img_tiles as cimgt
import matplotlib.patheffects as pe
import cartopy.geodesic as cgeo
import shapely
import cartopy
import PIL
import xarray as xr

from shapely.geometry import Point
import geopandas

import cartopy
import plotly.io as pio
import plotly.express as px
pio.renderers.default='browser'
import plotly.graph_objects as go

from pykrige.ok import OrdinaryKriging
import folium
from folium.raster_layers import ImageOverlay
from PIL import Image

###--------------------------------------

#from geopy.distance import geodesic ##->> pip install...


def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # radio de la Tierra en km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))
    return R * c  # distancia en km

###---------------------------------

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

def lit_fichier_Hysplit_ensemble(dir_path,file_type,flight_number):
    
    colnames = ['Year','Month','Day','Hour_traj','zero','flag','age_traj','LAT','LON','ALT','PRESSURE','THETA','AIR_TEMP' ,'RAINFALL', 'MIXDEPTH', 'RELHUMID', 'TERR_MSL','SUN_FLUX']
    
    df = pd.read_csv(dir_path+flight_number+file_type, sep="\s+",skiprows = [i for i in range(0, 35) ],names=colnames, header=None,usecols=range(2,20))

    df['Year'] = df['Year'].apply(lambda y: 2000 + int(y) if int(y) < 100 else int(y))

    #### Crear columna de datetime
    df['TIME'] = pd.to_datetime(
        dict(year=df['Year'], month=df['Month'], day=df['Day'], hour=df['Hour_traj']),
        errors='coerce'  # para evitar errores si hay fechas inválidas
    )

    return df

def lit_fichier_Hysplit(dir_path,file_type,flight_number):
    
    colnames = ['Year','Month','Day','Hour_traj','zero','flag','age_traj','LAT','LON','ALT','PRESSURE','RAINFALL', 'MIXDEPTH', 'RELHUMID', 'TERR_MSL','SUN_FLUX']
    
    df = pd.read_csv(dir_path+flight_number+file_type, sep="\s+",skiprows = [i for i in range(0, 9) ],names=colnames, header=None,usecols=range(2,18))

    df['Year'] = df['Year'].apply(lambda y: 2000 + int(y) if int(y) < 100 else int(y))

    #### Crear columna de datetime
    df['TIME'] = pd.to_datetime(
        dict(year=df['Year'], month=df['Month'], day=df['Day'], hour=df['Hour_traj']),
        errors='coerce'  # para evitar errores si hay fechas inválidas
    )

    return df

def lit_fichier_SP2_1m(chemin,mois,jour):
    nc = netCDF4.Dataset(chemin)
    print(nc)
    df = pd.DataFrame()
    df['Tmp'] = nc.variables['time'][:]
    df['TIME'] = pd.to_datetime(df['Tmp'],unit='s',origin=pd.Timestamp(2022,int(mois),int(jour)))  # pour donner le jour comme il n'y est pas dans le fichier python
    df['TIME'] = df['TIME'].dt.floor('s')# redondear los segundos
    
    df['LAT'] = nc.variables['latitude'][:]
    df['LON'] = nc.variables['longitude'][:]
    df['ALT'] = nc.variables['altitude'][:]
    
    df['BC_µg'] = nc.variables['rBC_MassConc_corrected'][:]
    df['rBC_NumbConc_corrected'] = nc.variables['rBC_NumbConc_corrected'][:]
    df['rBC_MassConc'] = nc.variables['rBC_MassConc'][:]
    df['rBC_NumbConc'] = nc.variables['rBC_NumbConc'][:]
    
    df.drop(columns=['Tmp','rBC_NumbConc_corrected','rBC_MassConc','rBC_NumbConc'],inplace=True)    
    #df.dropna(inplace=True)
    
    df.set_index('TIME',inplace=True)
    df=df.resample('10S').mean()    
    return df

def get_lat_lon_time_data_variable_CHIMERE_non_ground(path,j,k):
    
    ds = xr.open_dataset(path)
    
    lat = ds['lat']
    lon = ds['lon']
    time = ds ['Times']
    data_variable = ds['BCRatio']
    
    data_at_specific_time = data_variable.isel(Time=j,bottom_top=k)

    return lat, lon, time, data_variable, data_at_specific_time

def interpolation_Hysplit(df,time_interpolation):
    
    # for i in flights_of_interest:
        
    df['profile_id'] = df.groupby('TIME').cumcount()
    
    # 3. Lista para guardar los resultados interpolados
    interpolated_profiles = []
    
    # 4. Interpolar cada perfil
    for profile in df['profile_id'].unique():
        sub_df = df[df['profile_id'] == profile].copy()
        
        # Asegúrate de que TIME esté ordenado
        sub_df = sub_df.sort_values('TIME')
        
        # Crear nuevo índice de tiempo por minuto entre el mínimo y máximo de ese perfil
        full_time_range = pd.date_range(start=sub_df['TIME'].min(), 
                                        end=sub_df['TIME'].max(), 
                                        freq=time_interpolation)##-->>> 1 min
    
        # Reindexar
        sub_df = sub_df.set_index('TIME').reindex(full_time_range)
    
        # Interpolar numéricamente
        sub_df = sub_df.interpolate(method='linear')
    
        # Rellenar columnas fijas como LAT, LON si no varían mucho
        sub_df['LAT'] = sub_df['LAT'].ffill().bfill()
        sub_df['LON'] = sub_df['LON'].ffill().bfill()
    
        # Restaurar columna de tiempo
        sub_df['TIME'] = sub_df.index
        sub_df['profile_id'] = profile
    
        interpolated_profiles.append(sub_df)
    
    # 5. Unir todos los perfiles interpolados
    interpolated_df = pd.concat(interpolated_profiles).reset_index(drop=True)
    
    return interpolated_df



##--------------------------------- Import files from Hysplit ---------------------###

### colnames = ['Year','Month','Day','Hour_traj','zero','flag','age_traj','LAT','LON','ALT','PRESSURE','THETA','AIR_TEMP' ,'RAINFALL', 'MIXDEPTH', 'RELHUMID', 'TERR_MSL','SUN_FLUX']
### df = pd.read_csv(dir_path+'F28'+file_type, sep="\s+",skiprows = [i for i in range(0, 35) ],names=colnames, header=None,usecols=range(2,20))


# dir_path = '/home/velazqueza/ACROSS_spyder/Backtrajectories/Forward/Forward_BTs_24hrs/Files_txt/Trayectory_ensemble_10h/'
# file_type='.txt'

# Traj_F26 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F26')
# Traj_F28 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F28')
# Traj_F29 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F29')
# Traj_F30 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F30')
# Traj_F32 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F32')
# Traj_F33 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F33')
# Traj_F34 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F34')
# Traj_F35 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F35')
# Traj_F36 = lit_fichier_Hysplit_ensemble(dir_path,file_type,'F36')


dir_path = '/home/velazqueza/ACROSS_spyder/Backtrajectories/Forward/Forward_BTs_24hrs/Files_txt/Single_trajectory_Starting_at_11h/'
file_type='.txt'

Traj_F26 = lit_fichier_Hysplit(dir_path,file_type,'F26_09h')
Traj_F28 = lit_fichier_Hysplit(dir_path,file_type,'F28_10')
Traj_F29 = lit_fichier_Hysplit(dir_path,file_type,'F29_13h')
Traj_F30 = lit_fichier_Hysplit(dir_path,file_type,'F30')
Traj_F32 = lit_fichier_Hysplit(dir_path,file_type,'F32')
Traj_F33 = lit_fichier_Hysplit(dir_path,file_type,'F33_13h')
Traj_F34 = lit_fichier_Hysplit(dir_path,file_type,'F34')
Traj_F35 = lit_fichier_Hysplit(dir_path,file_type,'F35')
Traj_F36 = lit_fichier_Hysplit(dir_path,file_type,'F36')


##--------------------------------- Import files from CHIMERE ---------------------###

#dir_path = '/home/velazqueza/ACROSS_spyder/CHIMERE/Flight_days/'#'---->> ground
dir_path = '/home/velazqueza/ACROSS_spyder/CHIMERE/Non_ground/'
file_type='*.nc'
dir_files_CHIMERE = glob.glob(dir_path+file_type)
dir_files_CHIMERE = sorted(dir_files_CHIMERE)

### ---- --------------------------Import SP2 for BC ------------------------------ ###

dir_path = '/home/velazqueza/ACROSS_spyder/SP2/nc_files_creation/NC_files_AERIS_updated/Updated_21032024/'#'/home/velazqueza/ACROSS_spyder/SP2/nc_files_creation/NC_files_AERIS_updated/Updated_15092023/'
#dir_path = '/sx/home/velazqueza/ACROSS_AVG/SP2/Output/NC_files_AERIS/Updated_15092023/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
file_type='*.nc'
dir_files = glob.glob(dir_path+file_type)# dir_files.append(glob.glob(dir_path+file_type))
dir_files = sorted(dir_files)

vol25 = lit_fichier_SP2_1m(dir_files[0],6,18)
vol26 = lit_fichier_SP2_1m(dir_files[1],6,21)
vol28 = lit_fichier_SP2_1m(dir_files[2],6,23)
vol29 = lit_fichier_SP2_1m(dir_files[3],6,25)
vol30 = lit_fichier_SP2_1m(dir_files[4],6,27)
vol31 = lit_fichier_SP2_1m(dir_files[5],6,28)
vol32 = lit_fichier_SP2_1m(dir_files[6],6,29)
vol33 = lit_fichier_SP2_1m(dir_files[7],7,1)
vol34 = lit_fichier_SP2_1m(dir_files[8],7,2)
vol35 = lit_fichier_SP2_1m(dir_files[9],7,4)
vol36 = lit_fichier_SP2_1m(dir_files[10],7,5)

####-------- Importing plume and background dataframes -------------#####

# -> In plume vs bkg: 1min time resolution <- #
dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/'

# -> In plume vs bkg: 15s time resolution <- #
#dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_15s_new_function_18Nov2024/'

# ->In plume vs bkg 1h30m time resolution <-#
#dir_path_save_dfs = '/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/VOCs_avg/'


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

# %% ## ----------------------------- *** Looking for LAT, LON: Hysplit, plume & bkg ********* ---------------------####

time_int = '1min'

# Interpolar trayectorias automáticamente
traj_ids = ['F26', 'F28', 'F29', 'F30', 'F32', 'F33', 'F34', 'F35', 'F36']
traj_dict = {f'Traj_{id}_int': interpolation_Hysplit(globals()[f'Traj_{id}'], time_int) for id in traj_ids}

Hysplit = [traj_dict[f'Traj_{id}_int'] for id in traj_ids]
vols_plume = [globals()[f'{id}_plume'] for id in traj_ids]
vols_bkg = [globals()[f'{id}_bkg'] for id in traj_ids]

vols = [vol26, vol28, vol29, vol30, vol32, vol33, vol34, vol35, vol36]

# Resultado como diccionario
coincidencias_dict = {}

spatial_tolerance_km =  50#--> bakcgound: 50 in plume: 25



for id_name, df_hysplit, df_vol in zip(traj_ids, Hysplit, vols_plume):
    coincidencias = []

    for _, row_vol in df_vol.iterrows():
        lat_vol, lon_vol = row_vol['LAT'], row_vol['LON']
        mejor_match = None
        mejor_distancia = float('inf')

        for _, row_hys in df_hysplit.iterrows():
            lat_hys, lon_hys, age_hour = row_hys['LAT'], row_hys['LON'], row_hys['age_traj']
            distance = haversine(lat_vol, lon_vol, lat_hys, lon_hys)

            if distance <= spatial_tolerance_km and distance < mejor_distancia:
                mejor_distancia = distance
                mejor_match = {
                    **row_vol.to_dict(),
                    'LAT_Hysplit': lat_hys,
                    'LON_Hysplit': lon_hys,
                    'Age': age_hour,
                    'DIST_KM': distance
                }

        if mejor_match:
            coincidencias.append(mejor_match)
        else:
            # Si no hubo coincidencia, puedes guardar la fila original o NaNs para columnas extra
            fila_sin_match = row_vol.to_dict()
            fila_sin_match.update({
                'LAT_Hysplit': None,
                'LON_Hysplit': None,
                'Age': None,
                'DIST_KM': None
            })
            coincidencias.append(fila_sin_match)

    coincidencias_dict[id_name] = pd.DataFrame(coincidencias)
    print(id_name)
    print('--------------------------------------------')


# Si necesitas acceder por separado:
F26 = coincidencias_dict['F26']
F28 = coincidencias_dict['F28']
F29 = coincidencias_dict['F29']
F30 = coincidencias_dict['F30']
F32 = coincidencias_dict['F32']
F33 = coincidencias_dict['F33']
F34 = coincidencias_dict['F34']
F35 = coincidencias_dict['F35']
F36 = coincidencias_dict['F36']

#F26.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/F26_plume.csv', sep = '\t',index=False)
# F26.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F26_background.csv', sep = '\t',index=False)
# F28.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F28_background.csv', sep = '\t',index=False)
# F29.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F29_background.csv', sep = '\t',index=False)
# F30.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F30_background.csv', sep = '\t',index=False)
# F32.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F32_background.csv', sep = '\t',index=False)
# F33.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F33_background.csv', sep = '\t',index=False)
# F34.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F34_background.csv', sep = '\t',index=False)
# F35.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F35_background.csv', sep = '\t',index=False)
# F36.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/1min30_VOCs/F36_background.csv', sep = '\t',index=False)

df_plume=pd.concat(coincidencias_dict)
# df_plume.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/dfs_inplume.csv', sep = '\t',index=False)

# df_bkg=pd.concat(coincidencias_dict)
# df_bkg.to_csv('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Dataframes/31Jul2024/In_plume_bkg_1min_new_function_31072024/Hysplit_analysis/dfs_bkg.csv', sep = '\t',index=False)


# %% ## 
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

# %%

colors = ['forestgreen','magenta','red','blue','slategray','saddlebrown','orange','dodgerblue','darkmagenta','lime','black']

# df = pd.concat([vol25_SAFIR,vol26_SAFIR,vol28_SAFIR,vol29_SAFIR,vol30_SAFIR,vol31_SAFIR,vol32_SAFIR,vol33_SAFIR,vol34_SAFIR,vol35_SAFIR,vol36_SAFIR])

# df = pd.DataFrame(df)

LAT_Paris = 48.864716
LON_Paris = 2.349014


flights_plume = [vol25_SAFIR,vol26_SAFIR,vol28_SAFIR,vol29_SAFIR,vol30_SAFIR,vol31_SAFIR,vol32_SAFIR,vol33_SAFIR,vol34_SAFIR,vol35_SAFIR,vol36_SAFIR]

for j in range(len(flights_plume)):
    #print('---- Starting: ',vols[j],' ------')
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
        
        
    

## *-*-* Clean the time series *-*-* ###
df_peaks_time=pd.read_csv('/home/velazqueza/ACROSS_spyder/SP2/ACROSS_Time_Flights_v2.csv',sep=',')
Start_df = pd.to_datetime(df_peaks_time['StartTime'], format='%Y-%m-%d %H:%M:%S')
End_df = pd.to_datetime(df_peaks_time['EndTime'], format='%Y-%m-%d %H:%M:%S')

# Create an empty list to store the filtered dataframes
cut_Rdataframes = {}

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
            


dummy=cut_Rdataframes[0]
vol25_SAF=dummy[0]

dummy=cut_Rdataframes[1]
vol26_SAF=dummy[1]


dummy=cut_Rdataframes[2]
vol28_SAF=dummy[2]

dummy=cut_Rdataframes[3]
vol29_SAF=dummy[3]


dummy=cut_Rdataframes[4]
vol30_SAF=dummy[4]


dummy=cut_Rdataframes[5]
vol31_SAF=dummy[5]

dummy=cut_Rdataframes[6]
vol32_SAF=dummy[6]


dummy=cut_Rdataframes[7]
vol33_SAF=dummy[7]


dummy=cut_Rdataframes[8]
vol34_SAF=dummy[8]

dummy=cut_Rdataframes[9]
vol35_SAF=dummy[9]


dummy=cut_Rdataframes[10]
vol36_SAF=dummy[10]

vols_SAF = [vol26_SAF, vol28_SAF, vol29_SAF, vol30_SAF, vol32_SAF, vol33_SAF, vol34_SAF, vol35_SAF, vol36_SAF]


# %% ## ------------ * Plotting points* -----------------#

df_coincidencias = [F26,F28,F29,F30,F32,F33,F34,F35,F36]

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 7.5,                    # Tamaño general de fuente
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
})

tiler = GoogleTiles(style="satellite")
#tiler = Stamen('terrain-background')  # más estable

mercator = tiler.crs

fig = plt.figure(figsize=(3.5,3.5))#6,6
plt.subplots_adjust(left=0.12, bottom=0.15, right=0.98, top=0.90)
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
gl.xlabel_style = {'size': 8.5}
gl.ylabel_style = {'size': 8.5}

color = 'black'#'white'
# Variables para manejar los plots y leyendas
contour_plot = None
scatter_plot = None

# Dos rangos de contornos
low_levels = np.arange(0, 30, 20)
high_levels = [25,30,35]#[30, 40, 50]

low_levels_F26 = np.arange(0, 30, 5) 
high_levels_F26 = [30, 40, 50]

levels_to_label = [50, 30]  # por ejemplo

hour_silumation = [11,11,14,16,14,11,15,15,11]

#flights_of_interest = [0,1,5,7]
flights_of_interest = [0,1,2,3,4,5,6,7,8]

for i in flights_of_interest:
    
    # fig = plt.figure(figsize=(3.5, 4.5))#3.5,6
    # plt.subplots_adjust(left=0.16, bottom=0.10, right=0.90, top=0.95)
    # ax = fig.add_subplot(1, 1, 1, projection=mercator)
    # ax.set_extent([-0.5,4.6,47.5,50.42], crs=ccrs.PlateCarree())##---->-0.5,5,47.5,50.5
    # ax.add_image(tiler, 8)
    # ax.coastlines('10m')
    
    # ####------ add circles and text ------ ####
    # lat_Pontoise, lon_Pontoise=49.0548,2.0227
    # lat_Rambouillet, lon_Rambouillet=48.686669, 1.704354
    # lat_Paris,lon_Paris = 48.864716, 2.349014
    # lat_SIRTA,lon_SIRTA = 48.71725, 2.2088
    # ccol,lw = 'white',0.5
    
    
    # # list_r = [5000,18000,50000,100000,150000,200000]
    # # for radius in list_r : 
    # #     circle_points = cgeo.Geodesic().circle(lon=lon_Paris, lat=lat_Paris, radius=radius)
    # #     geom = shapely.geometry.Polygon(circle_points)
    # #     ax.add_geometries((geom,), crs=ccrs.PlateCarree(),edgecolor=ccol, facecolor='none', linestyle = '-.',linewidth=lw)
    # #     stroke = [pe.Stroke(linewidth=5, foreground='black'), pe.Normal()]
    
    # ## affichage des bords et de la grille:
    # gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(),color='w',lw=0.2)
    # gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
    # gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
    # gl.xlabels_top = False
    # gl.ylabels_left = True
    # gl.ylabels_right = False


    # path = dir_files_CHIMERE[i]
    # lat_CHIMERE, lon_CHIMERE, time_CHIMERE, BCRatio_24h_CHIMERE, BCRatio_11h_CHIMERE = get_lat_lon_time_data_variable_CHIMERE_non_ground(path, hour_silumation[i], 4)
    # #lat_CHIMERE, lon_CHIMERE, time_CHIMERE, BCRatio_24h_CHIMERE, BCRatio_11h_CHIMERE = get_lat_lon_time_data_variable_CHIMERE_ground(path, 11)

    # if i==0:
        
    #     # contour = ax.contourf(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, transform=ccrs.PlateCarree(), cmap='binary', vmin=0, vmax=30)

    #     contour_plot = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=low_levels_F26, colors=color, 
    #                               linewidths=1, linestyles='dashed', label='WRF-CHIMERE', transform=ccrs.PlateCarree(),alpha = 0.75)#->solid
        
    #     # Líneas más tenues o punteadas para los niveles altos
    #     contour_plot2 = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=high_levels_F26, colors=color, 
    #                                 linewidths=0.8, linestyles='dashed', transform=ccrs.PlateCarree(),alpha = 0.48)
        
    # else:
    #     # contour = ax.contourf(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, transform=ccrs.PlateCarree(), cmap='binary', vmin=0, vmax=50)
    #     # Líneas suaves
    #     contour_plot = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=low_levels, colors=color, 
    #                 linewidths=1, linestyles='dashed', label='WRF-CHIMERE', transform=ccrs.PlateCarree(),alpha = 0.75)#->solid
        
    #     # Líneas más tenues o punteadas para los niveles altos
    #     contour_plot2 = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=high_levels, colors=color, 
    #                 linewidths=0.8, linestyles='dashed', transform=ccrs.PlateCarree(),alpha = 0.48)
        
    

    ax.plot(vols_SAF[i]['LON'],vols_SAF[i]['LAT'],'-w',transform=ccrs.PlateCarree(), zorder=2, linewidth=1)
    #ax.plot(vols_plume[i]['LON'], vols_plume[i]['LAT'], '.k', label='in-plume points',transform=ccrs.PlateCarree())
    #ax.plot(vols_bkg[i]['LON'], vols_bkg[i]['LAT'], '.k', label='in-plume points',transform=ccrs.PlateCarree())

    # vols[i]['BC_µg_rolling'] = vols[i]['BC_µg'].rolling(window=5).mean()
    # # Scatter plot (con escala de color)
    # scatter_plot = ax.scatter(
    #     vols[i]['LON'], vols[i]['LAT'], s=25,
    #     c=vols[i]['BC_µg_rolling'], cmap='cividis',#
    #     vmin=vols[i]['BC_µg_rolling'].quantile(0.25), vmax=vols[i]['BC_µg_rolling'].quantile(0.75), transform=ccrs.PlateCarree()
    # )


    # ax.plot(df_coincidencias[i]['LON'], df_coincidencias[i]['LAT'], '.', color = 'red', label='in-plume points whitin 25km', transform=ccrs.PlateCarree())
    # ax.scatter(Hysplit[i]['LON'],Hysplit[i]['LAT'], s=12,color='black',marker='.', label='Trajectory',transform=ccrs.PlateCarree())
    # ax.plot(df_coincidencias[i]['LON_Hysplit'], df_coincidencias[i]['LAT_Hysplit'], '*g', label='Trajectory points whitin 25km', transform=ccrs.PlateCarree())

    # scatter_plot2 = ax.scatter(Hysplit[i]['LON'],Hysplit[i]['LAT'], s=25, 
    #                             c=Hysplit[i]['age_traj'], cmap='viridis_r',
    #                             vmin=0, vmax=24, transform=ccrs.PlateCarree())

    scatter_plot2 = ax.scatter(df_coincidencias[i]['LON'],df_coincidencias[i]['LAT'], s=8, 
                                c=df_coincidencias[i]['Age'], cmap='viridis',
                                vmin=df_plume['Age'].quantile(0.25),
                                vmax=df_plume['Age'].quantile(0.75), 
                                transform=ccrs.PlateCarree(), zorder=3)

    # cb = fig.colorbar(contour, ax=ax, orientation='horizontal', fraction=0.046, pad=0.12)#, shrink=0.8
    # cb.set_label('BC$_{simulated}$ Paris-to-regional ratio (A.U)')#, fontsize=8)

    # cbar2 = plt.colorbar(scatter_plot, ax=ax, orientation='horizontal', fraction=0.046, pad=0.13)
    # cbar2.set_label("BC$_{observed}$ (µg m$^{-3}$)")#,size=8)
    

cbar3 = plt.colorbar(scatter_plot2, ax=ax, orientation='vertical', fraction=0.046, pad=0.15)#horizontal
cbar3.set_label("Plume age (hours)")#,size=8)#Age of trajectory
cbar3.ax.invert_yaxis()
cbar3.ax.yaxis.set_ticks_position('left')
cbar3.ax.yaxis.set_label_position('left')

    # plt.title(traj_ids[i])

    # ax.legend()
    
    
    # plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/SI/Hysplit_CHIMERE_insitu/methodology/'+traj_ids[i]+'map_09102025v.png', dpi=300,transparent=True)
    
    
    # plt.close()
    

stop

# %% ##--------------------------------------------- Kriggin of aging time -------------------------###

df= pd.concat(Hysplit)

latitude = df['LAT'].values
longitude = df['LON'].values
aqi_value = df['age_traj'].values

# gridx = np.linspace(min(longitude) -.35, max(longitude) +.35, 100)
# gridy = np.linspace(min(latitude) -.10, max(latitude) + .10, 100)

gridx = np.linspace(-0.51, 5.7, 100)#0.5,5,47.5,50.5
gridy = np.linspace(47.10, 50.75, 100)

OK = OrdinaryKriging(longitude, 
                     latitude, 
                     aqi_value, 
                     variogram_model='spherical', 
                     coordinates_type='geographic', 
                     verbose=True, 
                     enable_plotting=True)
z_interp, ss = OK.execute('grid', gridx, gridy)


# Create a figure and axis
fig, ax = plt.subplots(figsize=(8, 8))

# Plot the interpolation results
cax = ax.imshow(z_interp, 
                extent=[gridx.min(), 
                        gridx.max(), 
                        gridy.min(), 
                        gridy.max()], 
                origin='lower', 
                cmap='viridis', 
                alpha=1,vmin=0, vmax=24)

# Add color bar
cbar = fig.colorbar(cax, ax=ax, orientation='vertical', fraction=0.036, pad=0.04)
cbar.set_label('Age of trajectory (Hours)')

# Remove axes
#ax.axis('off')

# Save the image
fig.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/kriging_age_of_trajectory_Hysplit.png', transparent=True)#) bbox_inches='tight', pad_inches=0
plt.close(fig)

# Load the image with PIL
image = Image.open('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/kriging_age_of_trajectory_Hysplit.png')

#fig

# Create a base map centered on Paris
m = folium.Map(location=[48.864716, 2.349014], zoom_start=10) # Lat: 48.864716 lon: 2.349014

# Define the bounds where the image will be placed
bounds = [[gridy.min(), gridx.min()], [gridy.max(), gridx.max()]]

# Add the image overlay
image_overlay = ImageOverlay(
    image='/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/kriging_age_of_trajectory_Hysplit.png',
    bounds=bounds,
    opacity=.7,
    interactive=True,
    cross_origin=False,
    zindex=1,
)

image_overlay.add_to(m)

plume=pd.concat(vols_plume)

latitude = plume['LAT'].values
longitude = plume['LON'].values

# Add points for the measuring stations
for lat, lon in zip(latitude, longitude):
    folium.CircleMarker(
        location=[lat, lon],
        radius=2,
        color='red',
        fill=True,
        fill_color='red',
        fill_opacity=1
    ).add_to(m)
    

# Save the map to an HTML file
m.save('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/kriging_map_with_mesh.html')

# Display the map
m

# %% #### ----------------------------- Localization map ---------------------####

vols_SAF = [vol25_SAFIR,vol26_SAFIR, vol28_SAFIR, vol29_SAFIR, vol30_SAFIR, vol31_SAFIR, vol32_SAFIR, vol33_SAFIR, vol34_SAFIR, vol35_SAFIR, vol36_SAFIR]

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
plt.subplots_adjust(left=0.16, bottom=0.15, right=0.90, top=0.90)
ax = fig.add_subplot(1, 1, 1, projection=mercator)
#ax.set_extent([-25, 40, 34, 72], crs=ccrs.PlateCarree())
ax.set_extent([-0.5,5,47.4,50.6], crs=ccrs.PlateCarree())##----> zoom
ax.add_image(tiler, 8)
ax.coastlines('10m')

####------ add circles and text ------ ####
lat_Pontoise, lon_Pontoise=49.0548,2.0227
lat_Rambouillet, lon_Rambouillet=48.686669, 1.704354
lat_Paris,lon_Paris = 48.864716, 2.349014
lat_SIRTA,lon_SIRTA = 48.71725, 2.2088
ccol,lw = 'white',0.5


# list_r = [5000,18000,50000,100000,150000,200000]
# for radius in list_r : 
#     circle_points = cgeo.Geodesic().circle(lon=lon_Paris, lat=lat_Paris, radius=radius)
#     geom = shapely.geometry.Polygon(circle_points)
#     ax.add_geometries((geom,), crs=ccrs.PlateCarree(),edgecolor=ccol, facecolor='none', linestyle = '-.',linewidth=lw)
#     stroke = [pe.Stroke(linewidth=5, foreground='black'), pe.Normal()]

## affichage des bords et de la grille:
gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(),color='k',lw=0.2)
gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
gl.xlabels_top = False
gl.ylabels_left = True
gl.ylabels_right = False


# for i in range(len(vols_SAF)):
    
#     ax.plot(vols_SAF[i]['LON'],vols_SAF[i]['LAT'],'-r',transform=ccrs.PlateCarree(),linewidth=0.5)#, zorder=2)
#     print(i)

colores = ['yellow','lightpink','darkviolet','magenta','silver','orangered','blue','crimson','springgreen','lime','black']#aquamarine, lightyellow, springgreen
lineas=[2.8, 2.6, 3.8, 2.9, 2.8, 2.6, 2.8, 2.6, 1.45, 2.8, 2.6]
styleline = ['-','--','-','-','-','--','--','--','--','-','--']

vols = ['F25','F26','F28','F29','F30','F31','F32','F33','F34','F35','F36']

count= 0

for df in vols_SAF:
    #print('---- Starting: ',vols[j],' ------')
    # if count == 0 or count == 2 or count == 4 or count == 9:
    #     ax.plot(df['LON'],df['LAT'], color=colores[count], transform=ccrs.PlateCarree(),label=vols[count],linewidth=1.8,linestyle = '-')
        
    # elif count == 3 or count==6 or count==8:
    #     ax.plot(df['LON'],df['LAT'], color=colores[count], transform=ccrs.PlateCarree(),label=vols[count],linewidth=lineas[count],linestyle = '--')
    
    # else:
    #     ax.plot(df['LON'],df['LAT'], color=colores[count], transform=ccrs.PlateCarree(),label=vols[count],linewidth=1.6,linestyle = '--')
    
    ax.plot(df['LON'],df['LAT'], color=colores[count], transform=ccrs.PlateCarree(),label=vols[count],linewidth=lineas[count],linestyle = styleline[count])
    count= count+1

#ax.legend(bbox_to_anchor=(1.05, 1.0), loc='upper center', ncol=4)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09),
          frameon=False, ncol=5, fontsize=8)


# %% ## 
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


colors = ['forestgreen','magenta','red','blue','slategray','saddlebrown','orange','dodgerblue','darkmagenta','lime','black']

# df = pd.concat([vol25_SAFIR,vol26_SAFIR,vol28_SAFIR,vol29_SAFIR,vol30_SAFIR,vol31_SAFIR,vol32_SAFIR,vol33_SAFIR,vol34_SAFIR,vol35_SAFIR,vol36_SAFIR])

# df = pd.DataFrame(df)

LAT_Paris = 48.864716
LON_Paris = 2.349014


flights_plume = [vol25_SAFIR,vol26_SAFIR,vol28_SAFIR,vol29_SAFIR,vol30_SAFIR,vol31_SAFIR,vol32_SAFIR,vol33_SAFIR,vol34_SAFIR,vol35_SAFIR,vol36_SAFIR]

for j in range(len(flights_plume)):
    #print('---- Starting: ',vols[j],' ------')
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
        
        
    

## *-*-* Clean the time series *-*-* ###
df_peaks_time=pd.read_csv('/home/velazqueza/ACROSS_spyder/SP2/ACROSS_Time_Flights_v2.csv',sep=',')
Start_df = pd.to_datetime(df_peaks_time['StartTime'], format='%Y-%m-%d %H:%M:%S')
End_df = pd.to_datetime(df_peaks_time['EndTime'], format='%Y-%m-%d %H:%M:%S')

# Create an empty list to store the filtered dataframes
cut_Rdataframes = {}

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
            


dummy=cut_Rdataframes[0]
vol25_SAF=dummy[0]

dummy=cut_Rdataframes[1]
vol26_SAF=dummy[1]


dummy=cut_Rdataframes[2]
vol28_SAF=dummy[2]

dummy=cut_Rdataframes[3]
vol29_SAF=dummy[3]


dummy=cut_Rdataframes[4]
vol30_SAF=dummy[4]


dummy=cut_Rdataframes[5]
vol31_SAF=dummy[5]

dummy=cut_Rdataframes[6]
vol32_SAF=dummy[6]


dummy=cut_Rdataframes[7]
vol33_SAF=dummy[7]


dummy=cut_Rdataframes[8]
vol34_SAF=dummy[8]

dummy=cut_Rdataframes[9]
vol35_SAF=dummy[9]


dummy=cut_Rdataframes[10]
vol36_SAF=dummy[10]

vols_SAF = [vol26_SAF, vol28_SAF, vol29_SAF, vol30_SAF, vol32_SAF, vol33_SAF, vol34_SAF, vol35_SAF, vol36_SAF]

# %% ##----------------previous version----------------###

# for id_name, df_hysplit, df_vol in zip(traj_ids, Hysplit, vols_plume):#(traj_ids, Hysplit, vols_bkg):#
#     coincidencias = []

#     for _, row_vol in df_vol.iterrows():
#         lat_vol, lon_vol= row_vol['LAT'], row_vol['LON']#, row_vol['TIME']#, row_vol['tmp_hrs']#, tmp_hrs

#         for _, row_hys in df_hysplit.iterrows():
#             lat_hys, lon_hys, age_hour = row_hys['LAT'], row_hys['LON'], row_hys['age_traj']
#             distance = haversine(lat_vol, lon_vol, lat_hys, lon_hys)

#             if distance <= spatial_tolerance_km:

#                 # Copiamos todas las columnas de df_vol
#                 row_dict = row_vol.to_dict()

#                 # Añadimos las nuevas columnas de HYSPLIT y la distancia
#                 row_dict.update({
#                     'LAT_Hysplit': lat_hys,
#                     'LON_Hysplit': lon_hys,
#                     'Age': age_hour,
#                     'DIST_KM': distance
#                 })

#                 coincidencias.append(row_dict)

#     coincidencias_dict[id_name] = pd.DataFrame(coincidencias)
#     print(id_name)
#     print('--------------------------------------------')
    

# for id_name, df_hysplit, df_vol in zip(traj_ids, Hysplit, vols_plume):#(traj_ids, Hysplit, vols_bkg):#
#     coincidencias = []
#     Hysplit_lat = []
#     Hysplit_lon = []
#     Hysplit_age = []
#     Hsyplit_dist = []

#     for _, row_vol in df_vol.iterrows():
#         lat_vol, lon_vol= row_vol['LAT'], row_vol['LON']

#         for _, row_hys in df_hysplit.iterrows():
#             lat_hys, lon_hys, age_hour = row_hys['LAT'], row_hys['LON'], row_hys['age_traj']
#             distance = haversine(lat_vol, lon_vol, lat_hys, lon_hys)

#             if distance <= spatial_tolerance_km:
                
#                 Hysplit_lat.append(lat_hys)
#                 Hysplit_lon.append(lon_hys)
#                 Hysplit_age.append(age_hour)
#                 Hsyplit_dist.append(distance)
#                 #print(lat_vol)

#         row_dict = row_vol.to_dict()

#         # Añadimos las nuevas columnas de HYSPLIT y la distancia
#         row_dict.update({
#             'LAT_Hysplit': np.average(Hysplit_lat),#Hysplit_lat.mean(),
#             'LON_Hysplit': np.average(Hysplit_lon),#.mean(),
#             'Age': np.average(Hysplit_age),#.mean(),
#             'DIST_KM': np.average(Hsyplit_dist)#.mean()
#         })

#         coincidencias.append(row_dict)

#     coincidencias_dict[id_name] = pd.DataFrame(coincidencias)
#     print(id_name)
#     print('--------------------------------------------')
    











# %% ### --------------------------------- Plotting Forward trajectories vs 

# fig4, ax = plt.subplots(figsize=(4,4))
# plt.subplots_adjust(left=0.20, bottom=0.25, right = 0.90, top=0.8, wspace=0, hspace=0)
# scatter_plot = ax.scatter(
#     Traj_F26['LON'][0:26],Traj_F26['LAT'][0:26], s=50,
#     c=Traj_F26['age_traj'][0:26], cmap='viridis',#viridis
#     vmin=0, vmax=2)
# scatter_plot = ax.scatter(
#     Traj_F26['LON'][27:53],Traj_F26['LAT'][27:53], s=50,
#     c=Traj_F26['age_traj'][27:53], cmap='viridis',#viridis
#     vmin=0, vmax=2)
# scatter_plot = ax.scatter(
#     Traj_F28['LON'],Traj_F28['LAT'], s=50,
#     c=Traj_F28['age_traj'], cmap='viridis',#viridis
#     vmin=0, vmax=24)
# cbar = plt.colorbar(scatter_plot, ax=ax, orientation='horizontal', fraction=0.046, pad=0.10)

plt.rcParams.update({
    'font.family': 'Times New Roman',  # Fuente
    'axes.labelsize': 8.8,                    # Tamaño general de fuente
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
})

tiler = GoogleTiles(style="satellite")
#tiler = Stamen('terrain-background')  # más estable

mercator = tiler.crs

# fig = plt.figure(figsize=(3.5,3.5))#6,6
# plt.subplots_adjust(left=0.16, bottom=0.15, right=0.90, top=0.90)
# ax = fig.add_subplot(1, 1, 1, projection=mercator)
# ax.set_extent([-0.5,4.6,47.5,50.42], crs=ccrs.PlateCarree())##---->-0.5,5,47.5,50.5
# ax.add_image(tiler, 10)
# ax.coastlines('10m')

# ####------ add circles and text ------ ####
# lat_Pontoise, lon_Pontoise=49.0548,2.0227
# lat_Rambouillet, lon_Rambouillet=48.686669, 1.704354
# lat_Paris,lon_Paris = 48.864716, 2.349014
# lat_SIRTA,lon_SIRTA = 48.71725, 2.2088
# ccol,lw = 'black',0.5


# # list_r = [5000,18000,50000,100000,150000,200000]
# # for radius in list_r : 
# #     circle_points = cgeo.Geodesic().circle(lon=lon_Paris, lat=lat_Paris, radius=radius)
# #     geom = shapely.geometry.Polygon(circle_points)
# #     ax.add_geometries((geom,), crs=ccrs.PlateCarree(),edgecolor=ccol, facecolor='none', linestyle = '-.',linewidth=lw)
# #     stroke = [pe.Stroke(linewidth=5, foreground='black'), pe.Normal()]

# ## affichage des bords et de la grille:
# gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(),color='k',lw=0.2)
# gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
# gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
# gl.xlabels_top = False
# gl.ylabels_left = True
# gl.ylabels_right = False


vols = [vol26, vol28, vol29, vol30, vol32, vol33, vol34, vol35, vol36]
Hysplit = [Traj_F26, Traj_F28, Traj_F29, Traj_F30, Traj_F32, Traj_F33, Traj_F34, Traj_F35, Traj_F36]
#vols_plume = [F26_plume,F28_plume,F29_plume,F30_plume,F32_plume,F33_plume,F34_plume,F35_plume,F36_plume]

vols_name = ['F26','F28','F29','F30','F32','F33','F34','F35','F36']

#flights_of_interest = [1,2,4,5,11]  # índices de los archivos a usar para todos los vuelos en suelo
#vols = [vol25, vol26, vol28, vol29, vol30, vol31, vol32, vol33, vol34, vol35, vol36]
#vols = [vol26, vol29, vol34, vol30, vol32, vol33, vol28, vol35, vol36]
#Hysplit = [Traj_F26, Traj_F29, Traj_F34, Traj_F30, Traj_F32, Traj_F33, Traj_F28, Traj_F35, Traj_F36]

#flights_of_interest = [0,1,5,8]  # índices de los archivos a usar para todos los vuelos en 500 mts
flights_of_interest = [0,1,2,3,4,5,6,7,8]

# Variables para manejar los plots y leyendas
contour_plot = None
scatter_plot = None

# Dos rangos de contornos
low_levels = np.arange(0, 30, 20)
high_levels = [25,30,35]#[30, 40, 50]

low_levels_F26 = np.arange(0, 30, 5) 
high_levels_F26 = [30, 40, 50]

levels_to_label = [50, 30]  # por ejemplo

hour_silumation = [11,11,14,16,14,11,15,15,11]
#hour_silumation = [11,11,11,11,11,11,11,11,11]# F29(2) = 14hr / F32(4) -> 14hr / F34(6) -> 15h / F35(7) -> 15h

color = 'white'#

for i in flights_of_interest:
    
    

    fig = plt.figure(figsize=(4,5))#3.5,3.5 
    plt.subplots_adjust(left=0.16, bottom=0.15, right=0.90, top=0.95)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_extent([-0.5,4.6,47.5,50.42], crs=ccrs.PlateCarree())##---->-0.5,5,47.5,50.5
    ax.add_image(tiler, 10)
    ax.coastlines('10m')
    
    ####------ add circles and text ------ ####
    lat_Pontoise, lon_Pontoise=49.0548,2.0227
    lat_Rambouillet, lon_Rambouillet=48.686669, 1.704354
    lat_Paris,lon_Paris = 48.864716, 2.349014
    lat_SIRTA,lon_SIRTA = 48.71725, 2.2088
    ccol,lw = 'black',0.5
    
    
    # list_r = [5000,18000,50000,100000,150000,200000]
    # for radius in list_r : 
    #     circle_points = cgeo.Geodesic().circle(lon=lon_Paris, lat=lat_Paris, radius=radius)
    #     geom = shapely.geometry.Polygon(circle_points)
    #     ax.add_geometries((geom,), crs=ccrs.PlateCarree(),edgecolor=ccol, facecolor='none', linestyle = '-.',linewidth=lw)
    #     stroke = [pe.Stroke(linewidth=5, foreground='black'), pe.Normal()]
    
    # affichage des bords et de la grille:
    gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(),color='k',lw=0.2)
    gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
    gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
    gl.xlabels_top = False
    gl.ylabels_left = True
    gl.ylabels_right = False


    
    path = dir_files_CHIMERE[i]
    lat_CHIMERE, lon_CHIMERE, time_CHIMERE, BCRatio_24h_CHIMERE, BCRatio_11h_CHIMERE = get_lat_lon_time_data_variable_CHIMERE_non_ground(path, hour_silumation[i], 4)
    #lat_CHIMERE, lon_CHIMERE, time_CHIMERE, BCRatio_24h_CHIMERE, BCRatio_11h_CHIMERE = get_lat_lon_time_data_variable_CHIMERE_ground(path, 11)

    # VgN_min = BCRatio_11h_CHIMERE.min()
    # VgN_max = BCRatio_11h_CHIMERE.max()
    # number_of_contours = 15 #100# 5
    # power = 0.85#3
    # levels = np.linspace(VgN_min**(1/power), VgN_max**(1/power), number_of_contours)**power
    
    # contour_plot = ax.contour(
    #     lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE,
    #     transform=ccrs.PlateCarree(), cmap='viridis', vmin=VgN_min, vmax=VgN_max,linewidths=0.35, #seismic
    #     levels=levels,
    #     origin='lower'#,alpha=0.5,
        
    # )

    #BCRatio_transformed = np.sqrt(BCRatio_11h_CHIMERE)
    #BCRatio_transformed = np.log1p(BCRatio_11h_CHIMERE)
    # BCRatio_transformed = np.clip(BCRatio_11h_CHIMERE, 0, 15)
    
    # contour_plot = ax.contour(
    #     lon_CHIMERE, lat_CHIMERE, BCRatio_transformed,
    #     transform=ccrs.PlateCarree(),
    #     colors='black', linewidths=1.0, linestyles='-',alpha=0.5,
    #     levels= [5, 10, 15, 20, 30, 40, 50],#np.linspace(BCRatio_transformed.min(), BCRatio_transformed.max(), 10),
    #     origin='lower'
    # )
    if i==0:
        
        contour_plot = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=low_levels_F26, colors=color, 
                                  linewidths=1, linestyles='dashed', transform=ccrs.PlateCarree(),alpha = 0.75)#->solid
        
        # Líneas más tenues o punteadas para los niveles altos
        contour_plot2 = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=high_levels_F26, colors=color, 
                                   linewidths=0.8, linestyles='dashed', transform=ccrs.PlateCarree(),alpha = 0.48)
        
    else:
        # Líneas suaves
        contour_plot = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=low_levels, colors=color, 
                    linewidths=1, linestyles='dashed', transform=ccrs.PlateCarree(),alpha = 0.75)#->solid
        
        # Líneas más tenues o punteadas para los niveles altos
        contour_plot2 = ax.contour(lon_CHIMERE, lat_CHIMERE, BCRatio_11h_CHIMERE, levels=high_levels, colors=color, 
                    linewidths=0.8, linestyles='dashed', transform=ccrs.PlateCarree(),alpha = 0.48)
        
    

### -------- *** Rolling BC_mass **** ----------------##
    vols[i]['BC_µg_rolling'] = vols[i]['BC_µg'].rolling(window=5).mean()

    # Scatter plot (con escala de color)
    scatter_plot = ax.scatter(
        vols[i]['LON'], vols[i]['LAT'], s=25,
        c=vols[i]['BC_µg_rolling'], cmap='viridis',#viridis
        vmin=vols[i]['BC_µg_rolling'].quantile(0.25), vmax=vols[i]['BC_µg_rolling'].quantile(0.75), transform=ccrs.PlateCarree()
    )

###---------------------------------------------------#####

### -------- *** Time calculation with wind speed **** ----------------##

    # scatter_plot = ax.scatter(
    #     vols_SAF[i]['LON'], vols_SAF[i]['LAT'], s=25,
    #     c=vols_SAF[i]['tmp_hrs'], cmap='viridis',#viridis
    #     vmin=0, vmax=9, transform=ccrs.PlateCarree()
    # )

###---------------------------------------------------#####

##---------------- *** Hysplit *** ------------------#####

##  Crear un identificador de perfil único por bloque de 26 observaciones
    Hysplit[i]['profile_id'] = Hysplit[i].groupby('TIME').cumcount()
    
    # 3. Lista para guardar los resultados interpolados
    interpolated_profiles = []
    
    # 4. Interpolar cada perfil
    for profile in Hysplit[i]['profile_id'].unique():
        sub_df = Hysplit[i][Hysplit[i]['profile_id'] == profile].copy()
        
        # Asegúrate de que TIME esté ordenado
        sub_df = sub_df.sort_values('TIME')
        
        # Crear nuevo índice de tiempo por minuto entre el mínimo y máximo de ese perfil
        full_time_range = pd.date_range(start=sub_df['TIME'].min(), 
                                        end=sub_df['TIME'].max(), 
                                        freq='1min')##-->>> 1 min
    
        # Reindexar
        sub_df = sub_df.set_index('TIME').reindex(full_time_range)
    
        # Interpolar numéricamente
        sub_df = sub_df.interpolate(method='linear')
    
        # Rellenar columnas fijas como LAT, LON si no varían mucho
        sub_df['LAT'] = sub_df['LAT'].ffill().bfill()
        sub_df['LON'] = sub_df['LON'].ffill().bfill()
    
        # Restaurar columna de tiempo
        sub_df['TIME'] = sub_df.index
        sub_df['profile_id'] = profile
    
        interpolated_profiles.append(sub_df)
    
    # 5. Unir todos los perfiles interpolados
    interpolated_df = pd.concat(interpolated_profiles).reset_index(drop=True)


    scatter_plot2 = ax.scatter(
        interpolated_df['LON'],interpolated_df['LAT'], s=25,
        c=interpolated_df['age_traj'], cmap='cividis',#'tab20',
        vmin=0, vmax=24, transform=ccrs.PlateCarree())

    # ax.plot(interpolated_df['LON'],interpolated_df['LAT'], 'r-',transform=ccrs.PlateCarree())
    # ax.scatter(interpolated_df['LON'],interpolated_df['LAT'], s=25,#Hysplit[i]['age_traj'],
    #             color='red',marker='<',transform=ccrs.PlateCarree())

    # scatter_plot2 = ax.scatter(
    #     Hysplit[i]['LON'],Hysplit[i]['LAT'], s=50,
    #     c=Hysplit[i]['age_traj'], cmap='tab10',#hot
    #     vmin=0, vmax=9, transform=ccrs.PlateCarree())

    # ax.plot(Hysplit[i]['LON'],Hysplit[i]['LAT'], 'r-',transform=ccrs.PlateCarree())
    # ax.scatter(Hysplit[i]['LON'],Hysplit[i]['LAT'], s=25,#Hysplit[i]['age_traj'],
    #             color='red',marker='<',transform=ccrs.PlateCarree())

####------------------------------------------------------------------#####

###------------------- Plume points -----------------------#####

    #ax.plot(vols_plume[i]['LON'], vols_plume[i]['LAT'], '.k', transform=ccrs.PlateCarree())

    # scatter_plot = ax.scatter(vols_plume[i]['LON'], vols_plume[i]['LAT'], s=50, c=vols_plume[i]['tmp_hrs'], 
    #                           cmap='viridis',
    #                           vmin=vols_plume[i]['tmp_hrs'].quantile(0.25), vmax=vols_plume[i]['tmp_hrs'].quantile(0.75),
    #                           transform=ccrs.PlateCarree())

###------------------------------------------####

    cbar2 = plt.colorbar(scatter_plot, ax=ax, orientation='horizontal', fraction=0.046, pad=0.10)
    cbar2.set_label("BC (µg m$^{-3}$)",size=10)

    cbar3 = plt.colorbar(scatter_plot2, ax=ax, orientation='horizontal', fraction=0.046, pad=0.12)
    cbar3.set_label("Age of trajectory (Hours)",size=10)
    
    plt.title(vols_name[i])
    
    # plt.savefig('/home/velazqueza/ACROSS_spyder/Scripts_updated_transport_time_analysis/Updates_17072024/Figures/Paper_nature/Hysplit_CHIMERE_BCInsitu_maps/Single/Traject_interpolated_1min/'+vols_name[i]+'.png', dpi=300,transparent=True)
    
    # plt.close()

# Agregar barra de color para el contour
#ax.clabel(contour_plot, inline= True, inline_spacing = -1,fmt = '%d',fontsize=12)#ax.clabel(contour_plot, inline=True, fontsize=8, fmt='%d')
# cbar1 = plt.colorbar(contour_plot,ax=ax, orientation='horizontal', fraction=0.046, pad=0.12)
# cbar1.set_label("BC-Paris-to-regional ratio",size=10)

# cbar2 = plt.colorbar(scatter_plot, ax=ax, orientation='horizontal', fraction=0.046, pad=0.10)
# cbar2.set_label("BC (µg m$^{-3}$)",size=10)

# cbar3 = plt.colorbar(scatter_plot2, ax=ax, orientation='horizontal', fraction=0.046, pad=0.12)
# cbar3.set_label("Age of trajectory (Hours)",size=10)

# %% 


# plume = pd.concant(vols_plume)
# trajectories = pd.concant(Hysplit)

# for i in plume:
#     print(plume['LAT'][i])
    
    

# # Umbrales de tolerancia
# time_tolerance = pd.Timedelta(minutes=30)  # o por ejemplo 0.5 horas si es float
# spatial_tolerance_km = 5  # tolerancia espacial en kilómetros

# # Lista para almacenar coincidencias
# coincidencias = []

# # Comparar cada par de dataframe (volcán vs hysplit)
# for df_hysplit, df_vol in zip(Hysplit, vols_plume):
#     for idx_vol, row_vol in df_vol.iterrows():
#         lat_vol, lon_vol, time_vol = row_vol['LAT'], row_vol['LON'], pd.to_datetime(row_vol['TIME'])

#         for idx_hys, row_hys in df_hysplit.iterrows():
#             lat_hys, lon_hys, time_hys = row_hys['LAT'], row_hys['LON'], pd.to_datetime(row_hys['TIME'])

#             # Comparar tiempo
#             if abs(time_vol - time_hys) <= time_tolerance:
#                 # Comparar distancia
#                 #distance = geodesic((lat_vol, lon_vol), (lat_hys, lon_hys)).km
#                 distance = haversine(lat_vol, lon_vol, lat_hys, lon_hys)
                
#                 if distance <= spatial_tolerance_km:
#                     coincidencias.append({
#                         'LAT': lat_vol,
#                         'LON': lon_vol,
#                         'TIME': time_vol,
#                         'DIST_KM': distance
#                     })

# df_coincidencias = pd.DataFrame(coincidencias)

# F28_plume['LAT_r'] = F28_plume['LAT'].round(4)
# F28_plume['LON_r'] = F28_plume['LON'].round(4)
# F28_plume['LAT_r'] = F28_plume['LAT'].round(4)
# F28_plume['LON_r'] = F28_plume['LON'].round(4)

# df_common = pd.merge(F28_plume, Traj_F28, on=['LAT_r', 'LON_r'], how='inner')

# ages = df_common['age_traj']
# print(ages)

# from scipy.spatial import cKDTree


# traj_coords = np.vstack(( Traj_F28['LAT'].values, Traj_F28['LON'].values)).T
# black_coords = np.vstack(( F28_plume['LAT'].values, F28_plume['LON'].values)).T

# # Construir KDTree de las trayectorias
# tree = cKDTree(traj_coords)

# # Definir radio máximo de búsqueda en grados (por ejemplo ~0.01° ≈ 1 km)
# tolerance = 0.01

# # Buscar vecinos más cercanos dentro del radio
# distances, indices = tree.query(black_coords, distance_upper_bound=tolerance)

# # Filtrar los que están dentro del radio (índices válidos)
# valid_mask = indices != len(traj_coords)  # descartamos los que no tienen coincidencia cercana

# # Extraer edades correspondientes
# matched_ages = Traj_F28.iloc[indices[valid_mask]]['age_traj'].values

# # Coordenadas negras con coincidencia cercana
# matched_black_points = F28_plume.iloc[valid_mask]




# %%
# 1. Asegúrate de que TIME es tipo datetime
#Traj_F28['TIME'] = pd.to_datetime(df['TIME'])

# 2. Crear un identificador de perfil único por bloque de 26 observaciones
Traj_F28['profile_id'] = Traj_F28.groupby('TIME').cumcount()

# 3. Lista para guardar los resultados interpolados
interpolated_profiles = []

# 4. Interpolar cada perfil
for profile in Traj_F28['profile_id'].unique():
    sub_df = Traj_F28[Traj_F28['profile_id'] == profile].copy()
    
    # Asegúrate de que TIME esté ordenado
    sub_df = sub_df.sort_values('TIME')
    
    # Crear nuevo índice de tiempo por minuto entre el mínimo y máximo de ese perfil
    full_time_range = pd.date_range(start=sub_df['TIME'].min(), 
                                    end=sub_df['TIME'].max(), 
                                    freq='1min')

    # Reindexar
    sub_df = sub_df.set_index('TIME').reindex(full_time_range)

    # Interpolar numéricamente
    sub_df = sub_df.interpolate(method='linear')

    # Rellenar columnas fijas como LAT, LON si no varían mucho
    sub_df['LAT'] = sub_df['LAT'].ffill().bfill()
    sub_df['LON'] = sub_df['LON'].ffill().bfill()

    # Restaurar columna de tiempo
    sub_df['TIME'] = sub_df.index
    sub_df['profile_id'] = profile

    interpolated_profiles.append(sub_df)

# 5. Unir todos los perfiles interpolados
interpolated_df = pd.concat(interpolated_profiles).reset_index(drop=True)

# %%
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors

# Preparar coordenadas como segmentos
lon = Hysplit[i]['LON'].values
lat = Hysplit[i]['LAT'].values
z = Hysplit[i]['age_traj'].values

# Crear segmentos de línea
points = np.array([lon, lat]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# Crear LineCollection con color basado en z
norm = mcolors.Normalize(vmin=0, vmax=10)
lc = LineCollection(segments, cmap='tab10', norm=norm, transform=ccrs.PlateCarree())
lc.set_array(z[:-1])  # z debe tener una longitud de len(segments)
lc.set_linewidth(2)

# Agregar al mapa
ax.add_collection(lc)

# Barra de color
cbar3 = plt.colorbar(lc, ax=ax, orientation='horizontal', fraction=0.046, pad=0.12)
cbar3.set_label("Age of trajectory (Hours)", size=10)

#%%

time_int = '1min'

Traj_F26_int = interpolation_Hysplit(Traj_F26, time_int)
Traj_F28_int = interpolation_Hysplit(Traj_F28, time_int)
Traj_F29_int = interpolation_Hysplit(Traj_F29, time_int)
Traj_F30_int = interpolation_Hysplit(Traj_F30, time_int)
Traj_F32_int = interpolation_Hysplit(Traj_F32, time_int)
Traj_F33_int = interpolation_Hysplit(Traj_F33, time_int)
Traj_F34_int = interpolation_Hysplit(Traj_F34, time_int)
Traj_F35_int = interpolation_Hysplit(Traj_F35, time_int)
Traj_F36_int = interpolation_Hysplit(Traj_F36, time_int)


vols = [vol26, vol28, vol29, vol30, vol32, vol33, vol34, vol35, vol36]
Hysplit = [Traj_F26_int, Traj_F28_int, Traj_F29_int, Traj_F30_int, Traj_F32_int, Traj_F33_int, Traj_F34_int, Traj_F35_int, Traj_F36_int]
vols_plume = [F26_plume,F28_plume,F29_plume,F30_plume,F32_plume,F33_plume,F34_plume,F35_plume,F36_plume]

vols_name = ['F26','F28','F29','F30','F32','F33','F34','F35','F36']


count = 0
spatial_tolerance_km = 25

for df_hysplit, df_vol in zip(Hysplit, vols_plume):
    
    coincidencias = []
    #treshold_mass = df_vol['BC_µg'].quantile(0.90)


    for idx_vol, row_vol in df_vol.iterrows():
        lat_vol, lon_vol, Time, tmp_hrs = row_vol['LAT'], row_vol['LON'], row_vol['TIME'], row_vol['tmp_hrs']
        
        #print('Flight: ',lat_vol,'   ',lon_vol)

        for idx_hys, row_hys in df_hysplit.iterrows():
            lat_hys, lon_hys, age_hour = row_hys['LAT'], row_hys['LON'], row_hys['age_traj']
            
            #print('Hysplit: ',lat_hys,'   ',lon_hys,'   ',age_hour)
            
            
            distance = haversine(lat_vol, lon_vol, lat_hys, lon_hys)
            
            #print('distance in km: ', distance)
            
            
            if distance <= spatial_tolerance_km: # and BC >= treshold_mass:
                
                #print(distance)
                
                coincidencias.append({
                    'TIME':Time,
                    'LAT_plume': lat_vol,
                    'LON_plume': lon_vol,
                    'LAT_Hysplit':lat_hys,
                    'LON_Hysplit':lon_hys,
                    'Age': age_hour,
                    'DIST_KM': distance,
                    'tmp_hrs':tmp_hrs
                })
                

    if count == 0:
        F26 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 1:
        F28 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 2:
        F29 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 3:
        F30 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 4:
        F32 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 5:
        F33 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 6:
        F34 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 7:
        F35 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    if count == 8:
        F36 = pd.DataFrame(coincidencias)
        print(vols_name[count])

    count=count+1
    print('--------------------------------------------')