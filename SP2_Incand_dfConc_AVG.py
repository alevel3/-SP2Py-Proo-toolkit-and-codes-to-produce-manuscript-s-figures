#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 24 09:20:44 2023

@author: tinoruas modified by velazqueza
"""
import struct
import numpy as np
import datetime
import pandas as pd
import matplotlib.pyplot as plt
import math as m
from statistics import median
from glob import glob
# import SP2_fonctions_trt_data_brutes ->Sarah
# import fonctions_de_base -> Sarah
import SP2_functions_traitement_rawdata_AVG
#import SP2_function_stadistics_AVG
from pathlib import Path
import matplotlib.dates as mdates
from scipy.optimize import curve_fit
import datetime as dt
import os

#######  Integration of sizes ###
def line(x, a, b,c,a2,b2,c2,a3,b3,c3):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))+a3/(((2*3.14)**0.5)*np.log(c3))*np.exp(-(((np.log(x)-np.log(b3))**2)/(2*(np.log(c3)**2))))
def line1(x, a, b,c,a2,b2,c2):
    return a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))



####### Pic du midid - longterm data 2 years #####
## Example of Sarah ## 
# url_mois = '/sx/d0/data2/Data_Manip/hBC/observatoire/Base_Plateforme/2020/sp2/'
# url_int='/sx/home/velazqueza/ACROSS_AVG/SP2/Output/Concentration_files_lg/'
# list_ini=glob(url_mois[:-9]+'*/sp2/*/*.ini') ###on cherche les .ini correspondant à l'année en question
# foldernames=sorted(glob(url_mois+'2020*'))[67:]#


#### test tous fichiers du dossier : creation d'un .csv pour chaque jour ###
###########--------------------------------------------------------------------#############


###### ACROSS campaigne -There is a file per each flight made - #######

url_mois= '/cnrm/mnpca/Campagnes/ACROSS/Recup_ACQUI/sp2_across/'
url_int='/sx/home/velazqueza/ACROSS_AVG/SP2/Output/ACROSS_concentration_files_lg/'
list_dates = ['20220618','20220621','20220623','20220625','20220627','20220628','20220629','20220701','20220702','20220704','20220705']#'20220616',
#list_dates = ['20220623']
ini_file='*/*.ini'

#### To get all files ###
# list_ini=glob(url_mois+'*/*.ini')
# foldernames=sorted(glob(url_mois+'2022*'))


foldernames=[]
paths_ini = []


for file in list_dates:
    dummy = os.path.join(url_mois, file)
    #print(file)
    #print(dummy)
    foldernames.append(dummy)
    
    dummy_ini=glob(url_mois+file+ini_file)
    paths_ini.append(dummy_ini)

list_ini=np.concatenate(paths_ini)
list_ini=list_ini.tolist()
sorted(list_ini)


########### Loop of all files within foldernames ###########################

#print(foldernames)
for i in (foldernames[1:2]):
    print(i)
    date=i[-8:]#64:7266:74
    f_ini=max([x for x in list_ini if x[-18:-10]<=date]) ### on récupère les paramètres a (=10 si acquisition d'1/10 part) et True/false si acqu d'une min par min/ 1 par 10 min 
    ##### Here the loop stops if there is an ini file since those corresponded to calibration days in Pic du midi ###
    # if f_ini[-18:-10]==date:
    #     print("\n /!\ One .ini in folder "+str(date) + ' stop and go to next date \n')
    #     continue
    # with open(f_ini) as f:
    #     for t, l in enumerate(f):
    #         if t==91:
    #             a=int(l[11:-1])
    #         if t==90:
    #             minut=bool(int(l[-2:-1]))#[True if line[-2:-1]==]

    url_hk= i +'/'#+date+'085138.hk'

    url_all= i +'/'
    newpath = url_int+ date
    if not os.path.exists(newpath):
        print ('create folder')
        os.makedirs(newpath)
    filenames=sorted(glob(url_all+'[!result]*.sp2b'))[:]#traite some files to test
    # now loop through the files and remove empty ones
    filenames2=[]
    for each_file in filenames:
        if os.path.getsize(each_file) != 0:
#            print('fichier vide' +each_file)
            filenames2.append(each_file)
    filenames=filenames2
    del filenames2
    li=[]
    #      
    for i in (filenames):
        print (i)
        print(url_hk)
        stop
        ###True => allow the particle resampling (1/10) & False => doesn't allow the particle resampling (1/1)
        df_final=SP2_functions_traitement_rawdata_AVG.get_df_final_lg(i,url_hk,indiv=False) 
        li.append(df_final)
        
    try:
        df_total=pd.concat(li,axis=0,ignore_index=True)  ##rapide 
    except Exception :
        print('\n /!\ Empty .sp2b in '+ date+ ' stop and go to next date \n')
        continue
        
    
    df_total.sort_values(by = 'time', inplace = True)
    df_total.reset_index(drop = True,inplace=True)
    #df_total=df_total[3096:7333]
    df_total.reset_index(drop = True,inplace=True)
    
    
    ## Pic du midi => Here you remove days with pollution and filter the power of laser (<4.2V)     #############
    ### the function here used aply files created from Sarah (to see the power laser & Pollution days)
    #SP2_function_stadistics_AVG.traitement_pollution_precip(df_total,'mass') #rapides
    #SP2_function_stadistics_AVG.traitement_laser_sp2(df_total,'mass')  ########on met à nan les masses correspondat à une puissance laser <4.2 V
    #round(df_total,5).to_csv(newpath+'/'+date+'_cible.csv', sep = '\t',index=False)
    #df_total.reset_index(inplace=True)
    
    ######### Here you calculate the mass concentration      #############  prochain trés long
    ## **-NOTE that you need to select the time of cycle within the function:  -**##
    ##  -> True-> 1min of cycle / a=10 group of particles avg ##
    ## a=1 si 1 part/1, a=10 si acquisition d'1/10 part,True si acqu d'une min par min ##
    
    # if len(df_total)<50000:
    #### Sarah -> a=10 and she has cycles of every 10min (2020) and 1min(2021) ###
    ##df_resampled=SP2_functions_traitement_rawdata_AVG.calculate_concentrations_simple_acq(df_total,10) 
    
    ### ACROSS has a cycle of 1particle over 1sec ####
    df_resampled=SP2_functions_traitement_rawdata_AVG.calculate_concentrations_simple_acq(df_total,1)
    
    # else : 
    #     idx=0
    #     df_res=[]
    #     while idx+50000<len(df_total):       
    #         df_res.append(SP2_fonctions_trt_data_brutes.calculate_concentrations(df_total[idx:idx+50000].reset_index(),a,minut)) 
    #         idx+=50000
    #     df_res.append(SP2_fonctions_trt_data_brutes.calculate_concentrations(df_total[idx:len(df_total)],a,minut)) 
    # df_resampled=pd.concat(df_res,axis=0,ignore_index=True) 
    
    #####---------------------------------------------------------------------- #####
    ####--**** Until here you have created number & mass concentration ****--###
    
    ## a.Save the dataframe ## enregistrement concentrations massiques et en nb 
    
    
    df_resampled.to_csv(newpath+'/'+date+'result_conc.csv', sep = '\t',index=False)
    df_total.to_csv(newpath+'/'+date+'df_total.csv', sep = '\t',index=False)
    
    ## b.Plot the mass and number concentration ##
    
    fig = plt.figure(figsize=(10,4))#width (anchura) and height (altura)
    date_form = mdates.DateFormatter("%H:%M")  
    ax=plt.subplot(111)
    plt.suptitle('Données SP2 le '+df_resampled.time[0].strftime("%d/%m/%y"))# sans fonction de correctionPSL 150 nmSA à 90% avec correction
    ax.plot(df_resampled['time'],df_resampled['C_mass'],label='C_mass (moyenne/s)',color='blue')
    ax.xaxis.set_major_formatter(date_form)#dateformat
    ax1=plt.gca().twinx()
    ax1.plot(df_resampled['time'],df_resampled['C_nb'],label='C_nb /1s',color='red')
    ax1.xaxis.set_major_formatter(date_form)
    plt.xlabel('time')
    ax.set_ylabel(' Mass Concentration (µg/$m^3$)',color='blue',size=12)#$µg ^-3$
    ax1.set_ylabel(' Number Concentration (part/$cm^3$)',color='red',size=12)
    plt.legend()
    plt.grid(True)
    nom_trace= newpath+'/'+date+'Mass_Number_Concentration.png'        
    plt.savefig(nom_trace)#Exporte

    ###-------------------------------------------------------------------------###
    
  
    #####---------------------------------------------------------------------- #####
    #######-**Here you create the bins of size distribution (taken from Igor) **-###################creation des bornes du P2 conformément aux bornes de Igor
    a=1
    Bornes =[]
    #D0=58.286
    D0=90.3769#79.8249
    for i in range (0,200):
        Bornes.append(D0)
        D0=D0*10**0.00684#0.004044250.0044045
    #Bornes=fonctions_trt_data_brutes.creation_Bornes()
    
    df_total_range=SP2_functions_traitement_rawdata_AVG.data_frame_final(df_total,Bornes,a)#a=10 si une particule /10 enregistrée
    rho=1.800*10**(-6) ## in fg/nm3 #=1800 en kg/m3#microg/nm31.8*10**(-15)
    
    
    ########## Here you recaltculate the mass as a function of the size distribution #####on recalcule la masse pour tracer la distribution en masse
    V_tot=df_total['sample_V'].sum()#in cm3 en m3*10**-6#*10 
    df_total_range['mass']=(rho*m.pi*((df_total_range['D'])**3)*df_total_range['N'])/6 #in fg
    df_total_range['conc_mass']=(df_total_range['mass']/V_tot)/1000# in microg/m3
    df_total_range['conc_nbre']=df_total_range['N']/V_tot#*1000000 #en part/cm3
    
    df_total_range['dM']=df_total_range['conc_mass']/(np.log10(df_total_range['D']*10**0.00684/df_total_range['D']))#0.0044045
    df_total_range['dN']=df_total_range['conc_nbre']/(np.log10(df_total_range['D']*10**0.00684/df_total_range['D']))
    
    ##### 1.enregistrement granulos
    df_total_range.to_csv(newpath+'/'+date+'result_granulos_cible.csv', sep = '\t',index=False)#'Raw size distribution'
    
    ### 2. enregistrement concentrations massiques et en nb 
    #df_resampled.to_csv(newpath+'/'+date+'result_conc.csv', sep = '\t',index=False)
    
    
    
#     ########-**Here you create the fit of size to obtain the modes**- ##############
#               ######## fit granulos / fit en log ##############
    
#     sig=1.6
    
    
#     yM=df_total_range['dM']/df_total_range['dM'].sum()
#     yN=df_total_range['dN']/df_total_range['dN'].sum()
    
# #    poptN, pcovN = curve_fit(line, df_total_range['D'], yN,p0=[0.03,70,1.2,0,150,1.3,0,350,3],maxfev=10000)#, p0=[N2,N3,Dpg2]
#     poptM, pcovM = curve_fit(line, df_total_range['D'], yM,bounds=([0,90,1.2,0,150,1.3,0,350,1.6], [0.05,140,1.9,0.07,250,1.9,0.05, 500,3]),maxfev=100000)#, p0=[N2,N3,Dpg2],maxfev=10000
#     ## Note: function of size distribution a,b,c,a2,b2,c2,a3,b3,c3 => the letters are the boundaries of the fitting (lower and upper bounds) to find the modes
#     poptN, pcovN = curve_fit(line1, df_total_range['D'], yN,bounds=([0,70,0.2,0,100,0.5], [0.03,120,1.9,0.03,200,3]),maxfev=100000)#

    
    
# #    Mode 1 : 30 nm < d p,VED < 70 nm and 1.2 < σ g < 1.9; 
# #    Mode 2, 90 < d p,VED < 140 nm and 1.2 < σ g < 1.9; 
# #    Mode 3, 150 < d p,VED < 250 nm and 1.3 < σ g < 1.9; 
# #    Mode 4, 350 < d p,VED < 500 nm and 1.6 < σ g < 3.
# #    
    
#     x=np.arange(0,1000,1)
#     fN=line1(x, *poptN)
#     fM=line(x, *poptM)
#   #  fmodel=line1(x, *poptm)
    
#     ### 3. enregistrement concentrations massiques et en nb fittées normalisées
#     pd.DataFrame({'D':x,'dN/ntot':fN,'dM/Mtot':fM}).to_csv(newpath+'/'+date+'result_fit_granulos_cible.csv', sep = '\t',index=False)
    
#     ### 4. enregistrement parametres fit
#     R_mass=(np.nansum(fM[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])-np.nansum(yM.iloc[:-1]*[np.log10(df_total_range['D'][i+1])-np.log10(df_total_range['D'][i]) for i in range(len(df_total_range['D'])-1)]))/np.nansum(fM[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])

#     R_nb=(np.nansum(fN[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])-np.nansum(yN.iloc[:-1]*[np.log10(df_total_range['D'][i+1])-np.log10(df_total_range['D'][i]) for i in range(len(df_total_range['D'])-1)]))/np.nansum(fN[:-1]* [np.log10(x[i+1])-np.log10(x[i]) for i in range(len(x)-1)])  

#     df=pd.DataFrame({'poptM':poptM,'poptN':np.concatenate([poptN,[np.nan,np.nan,np.nan]])},index=['a', 'b','c','a2','b2','c2','a3','b3','c3'])
#     f = open(newpath+'/'+date+'params_fit_granulo.csv', 'a')
#     f.write('# function mass : a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))+a3/(((2*3.14)**0.5)*np.log(c3))*np.exp(-(((np.log(x)-np.log(b3))**2)/(2*(np.log(c3)**2))))')
#     f.write('\n'+'# function nb : a/(((2*3.14)**0.5)*np.log(c))*np.exp(-(((np.log(x)-np.log(b))**2)/(2*(np.log(c)**2))))+ a2/(((2*3.14)**0.5)*np.log(c2))*np.exp(-(((np.log(x)-np.log(b2))**2)/(2*(np.log(c2)**2))))')
#     f.write('\n'+'# fit from 0 to 1000nm ')
#     f.write('\n'+'# (C_m,reel=C_m,mes/(1-R_mass)) avec R_mass ='+str(round(R_mass,3)) )#retrieve the mass from the diameters (factor)
#     f.write('\n'+'# (C_n,reel=C_n,mes/(1-R_nb)) avec R_nb ='+str(round(R_nb,3)) )
#     f.write('\n')
#     f.close()
#     df.to_csv(newpath+'/'+date+'params_fit_granulo.csv',sep='\t',mode='a')
    
#     # df.to_csv(newpath+'/'+date+'params_fit_granulo.csv', sep = '\t',index=False)
    
#     ###représentation de tous les modes -> it helps to represent the modes
# #    f1M=poptM[0]/(((2*3.14)**0.5)*np.log(poptM[2]))*np.exp(-(((np.log(x)-np.log(poptM[1]))**2)/(2*(np.log(poptM[2])**2))))
# #    f2M=poptM[3]/(((2*3.14)**0.5)*np.log(poptM[5]))*np.exp(-(((np.log(x)-np.log(poptM[4]))**2)/(2*(np.log(poptM[5])**2))))
# #    f3M=poptM[6]/(((2*3.14)**0.5)*np.log(poptM[8]))*np.exp(-(((np.log(x)-np.log(poptM[7]))**2)/(2*(np.log(poptM[8])**2))))
# #    
# #    f1N=poptN[0]/(((2*3.14)**0.5)*np.log(poptN[2]))*np.exp(-(((np.log(x)-np.log(poptN[1]))**2)/(2*(np.log(poptN[2])**2))))
# #    f2N=poptN[3]/(((2*3.14)**0.5)*np.log(poptN[5]))*np.exp(-(((np.log(x)-np.log(poptN[4]))**2)/(2*(np.log(poptN[5])**2))))
    
# ##--------------------------------------------------------------------------------##
    
#     ##-*** Here you plot the figure of mass concentration and size distribution ***-##
#     fig = plt.figure(figsize=(12,20))
#     date_form = mdates.DateFormatter("%H:%M")  
#     ax=plt.subplot(311)
#     plt.suptitle('Données SP2 le '+df_resampled.time[0].strftime("%d/%m/%y"))# sans fonction de correctionPSL 150 nmSA à 90% avec correction
#     ax.plot(df_resampled['time'],df_resampled['C_mass'],label='C_mass (moyenne/min)',color='blue')
#     ax.xaxis.set_major_formatter(date_form)#dateformat
#     ax1=plt.gca().twinx()
#     ax1.plot(df_resampled['time'],df_resampled['C_nb'],label='C_nb /10s',color='red')
#     ax1.xaxis.set_major_formatter(date_form)#dateformat
    
#     # ax.scatter(df_resampled.set_index('time').resample('10T').mean().index,df_resampled.set_index('time').resample('10T').mean()['C_mass'],label='C_mass (moyenne/min)',color='blue')
#     # ax.xaxis.set_major_formatter(date_form)
#     # ax1=plt.gca().twinx()
#     # ax1.scatter(df_resampled.set_index('time').resample('10T').mean().index,df_resampled.set_index('time').resample('10T').mean()['C_nb'],label='C_nb /10s',color='red')
#     # ax1.xaxis.set_major_formatter(date_form)
#     plt.xlabel('time')
#     ax.set_ylabel(' Mass Concentration (microg/m3)',color='blue',size=14)
#     ax1.set_ylabel(' Number Concentration (part/cm3)',color='red',size=14)
#     plt.legend()
#     plt.grid(True)  
    
#     ax4=plt.subplot(312)
#     #
#     ax4.plot(df_total_range['D'],df_total_range['dM']/df_total_range['dM'].sum(),'-o',color='blue',label='Moyenne/jour' )#: '+'\n'+str([x for x in C_mass if str(x) != 'nan'])
#     ax4.plot(x,fM,'r-',label='fit log')
# #    ax4.plot(x,f1M,'b--',label='mode 1')
# #    ax4.plot(x,f2M,'b--',label='mode 2')
# #    ax4.plot(x,f3M,'b--',label='mode 3')
#     #
    
#     ax4.set_ylabel("dM/dlog(Dp)/Mtot (microg/m3)",size=14)#,color='blue'
#     ax4.set_xlim(xmin=20,xmax=700)
#     plt.xlabel("D (nm)",size=14)
#     plt.legend()
#     plt.xscale('log')
#     #plt.yscale('log')
#     plt.grid(True)
    
    
#     ax3=plt.subplot(313)
#     #
#     ax3.plot(df_total_range['D'],df_total_range['dN']/df_total_range['dN'].sum() ,'-o',color='red',label='Moyenne/jour' )#: '+'\n'+str([x for x in C_nb if str(x) != 'nan'])
#     ax3.plot(x,fN,'b-',label='fit log')
# #    ax3.plot(x,f1N,'r--',label='mode 1')
# #    ax3.plot(x,f2N,'r--',label='mode 2')
#     #
#     plt.legend()#,color='green'
#     plt.xscale('log')
#     #plt.yscale('log')
#     ax3.set_xlim(xmin=20,xmax=700)
#     ax3.set_ylim(ymin=np.min(df_total_range['dN']/df_total_range['dN'].sum()))
#     plt.xlabel("D (nm)",size=14)
#     ax3.set_ylabel("dN/dlog(Dp)/Ntot (part/cm3)",size=14)#,color='red'
#     plt.grid(True) 
#     #plt.show() 
    
    
#     #SQL.SaveQL(chemin,jour) 
    
#     #5. sauvegarde de la figure dans la bonne arborescence   
#     nom_trace= newpath+'/'+date+'dn_dlogD_new.png'        
#     plt.savefig(nom_trace)#Exporte. 
    
    
    del df_final, df_resampled,df_total#,df_total_range,fM,fN,x,yM,yN
    #break

