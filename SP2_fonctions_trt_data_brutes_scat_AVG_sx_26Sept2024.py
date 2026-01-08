#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 24 17:10:23 2022

@author: tinoruas
"""

import struct
import datetime as dt
import numpy as np
import pandas as pd
import math as m
from glob import glob
#import fonctions_de_base

def myround(x, base=5):
    return base * round(x/base)

def extraction_donnees_sp2b(url,indiv=False):
    data_out=[]
#    time_out=[]
#    event_out=[]
    time_stamp_tot=[]
    flag_=[]
    with open (url, 'rb') as file :
        while True :
            try :
                # pour lire le fichier on utilise le module 
                # struct (https://docs.python.org/3/library/struct.html)
                # c'est du big endian : > dans le format
                dims= struct.unpack('>ii', file.read(8))
                size = dims[0]*dims[1]
                datas = np.array(struct.unpack('>{}h'.format(size), file.read(2*size))).reshape(dims[0], dims[1])
                flag = struct.unpack('>H', file.read(2)) # Bits 0 to 3 => channels 0 to 3 saturated or not. 
                                                        # Bits 4 to 7 => which ofchannels 0 to 3 (if any) were the trigger channel for the event.
                                                        # Bits 8 to 11 => saturation for channels 4 to 7 
                                                        #Bits 12 to 15 =>if any of channels 4 to 7 were the trigger channel.
                time_stamp = struct.unpack('>f', file.read(4))
                reserverd1 = struct.unpack('>f', file.read(4))
                event_index = struct.unpack('>f', file.read(4))
                time_10000 = struct.unpack('>f', file.read(4))         
                time_remainder = struct.unpack('>f', file.read(4))
                delta_sec = dt.timedelta(seconds=time_10000[0]*10000 + time_remainder[0])
                date = dt.datetime.strptime("1904-01-01 00:00:00", "%Y-%m-%d %H:%M:%S") + delta_sec
                reserverd5 = struct.unpack('>f', file.read(4))
                reserverd6 = struct.unpack('>f', file.read(4))
                reserverd7 = struct.unpack('>d', file.read(8))
                reserverd8 = struct.unpack('>d', file.read(8))
                spare_no_elts_1 = struct.unpack('>i', file.read(4))
                spare = struct.unpack('>{}f'.format(spare_no_elts_1[0]), file.read(4*spare_no_elts_1[0]))
                data_out.append(datas) #dim1=data point of the particule, generally 100 and dim2=channels from 0 to 7
#                time_out.append(time_stamp)
    #            time_remainder_tot.append(time_remainder)
    
    #            time_10000_tot.append(time_10000)
    #            date_out.append(date)
#                event_out.append(event_index)
                time_stamp_tot.append(np.double(time_stamp[0]+event_index[0]/2500000))
                flag_.append(flag)
            except Exception as e:       
                print(e)
                break
        ind=[i for i in range(0, len(data_out)) if len(data_out[i])!=0]#[data_out[i][:,1] for i in range(0,len(data_out))]
        time_stamp_tot= [time_stamp_tot[x] for x in ind]
        data_out= [data_out[x] for x in ind]  
        flag_= [flag_[x] for x in ind] 
        
        if indiv==True :
            print('1 of Every=5')
            data_out= [data_out[x] for x in range(0,len(data_out),5)] ##pour l annee 2019 jusqu à mi juin on prend une part toute les 10
            ind= [ind[x] for x in range(0,len(ind),5)]
            time_stamp_tot= [time_stamp_tot[x] for x in range(0,len(time_stamp_tot),5)]
            flag_=[flag_[x] for x in range(0,len(flag_),5)]
        
        data_out=[data_out[e] for e in [i for i, e in enumerate(flag_) if (e[0] <2000)]]#&(e != (2073,)) &(e != (2079,))&(e != (2329,))]]#| (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]###############supprime les datas saturées
        time_stamp_tot=[time_stamp_tot[e] for e in [i for i, e in enumerate(flag_) if (e[0] <2000)]]#&(e != (2073,)) &(e != (2079,))&(e != (2329,))]]# | (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]
        flag_=[flag_[e] for e in [i for i, e in enumerate(flag_) if (e[0] <2000)]]#&(e != (2073,)) &(e != (2079,))&(e != (2329,))]]# |(e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,)) ]]
        
        # data_out=[data_out[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]###############supprime les datas saturées
        # time_stamp_tot=[time_stamp_tot[e] for e in [i for i, e in enumerate(flag_) if (e == (16,))]]# | (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]
        # flag_=[flag_[e] for e in [i for i, e in enumerate(flag_) if (e == (16,))]]# |(e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,)) ]]
        
        print('Extraction size of sp2 file: ',len(data_out))
        #print(data_out)
        
        del ind
        return data_out,sorted(time_stamp_tot),date,flag_

##def extraction_donnees_sp2b(url,indiv=False):##Scat
# def extraction_donnees_sp2b(url,indiv=False,filtre=False):##Inc
#     data_out=[]
# #    time_out=[]
# #    event_out=[]
#     time_stamp_tot=[]
#     flag_=[]
    
        
#     with open (url, 'rb') as file :
#         while True :
#             try :                
                           
#                 # pour lire le fichier on utilise le module 
#                 # struct (https://docs.python.org/3/library/struct.html)
#                 # c'est du big endian : > dans le format
#                 dims= struct.unpack('>ii', file.read(8))
#                 size = dims[0]*dims[1]
#                 datas = np.array(struct.unpack('>{}h'.format(size), file.read(2*size))).reshape(dims[0], dims[1])
#                 flag = struct.unpack('>H', file.read(2)) # Bits 0 to 3 => channels 0 to 3 saturated or not. 
#                                                         # Bits 4 to 7 => which ofchannels 0 to 3 (if any) were the trigger channel for the event.
#                                                         # Bits 8 to 11 => saturation for channels 4 to 7 
#                                                         #Bits 12 to 15 =>if any of channels 4 to 7 were the trigger channel.
#                 time_stamp = struct.unpack('>f', file.read(4))
#                 reserverd1 = struct.unpack('>f', file.read(4))
#                 event_index = struct.unpack('>f', file.read(4))
#                 time_10000 = struct.unpack('>f', file.read(4))         
#                 time_remainder = struct.unpack('>f', file.read(4))
#                 delta_sec = dt.timedelta(seconds=time_10000[0]*10000 + time_remainder[0])
#                 date = dt.datetime.strptime("1904-01-01 00:00:00", "%Y-%m-%d %H:%M:%S") + delta_sec
#                 reserverd5 = struct.unpack('>f', file.read(4))
#                 reserverd6 = struct.unpack('>f', file.read(4))
#                 reserverd7 = struct.unpack('>d', file.read(8))
#                 reserverd8 = struct.unpack('>d', file.read(8))
#                 spare_no_elts_1 = struct.unpack('>i', file.read(4))
#                 spare = struct.unpack('>{}f'.format(spare_no_elts_1[0]), file.read(4*spare_no_elts_1[0]))
#                 data_out.append(datas) #dim1=data point of the particule, generally 100 and dim2=channels from 0 to 7
# #                time_out.append(time_stamp)
#     #            time_remainder_tot.append(time_remainder)
    
#     #            time_10000_tot.append(time_10000)
#     #            date_out.append(date)
# #                event_out.append(event_index)
#                 time_stamp_tot.append(np.double(time_stamp[0]+event_index[0]/2500000))
#                 flag_.append(flag)
#             except Exception as e:       
#                 print(e)
#                 break
            
#         # ### Here you deal with empty files #######    
#         # ind=[i for i in range(0, len(data_out)) if len(data_out[i])!=0]#[data_out[i][:,1] for i in range(0,len(data_out))]
#         # time_stamp_tot= [time_stamp_tot[x] for x in ind]
#         # data_out= [data_out[x] for x in ind]  
#         # flag_= [flag_[x] for x in ind] 
        
#         # ##Sampling of particles: 1 particles/ x particles (group of particles - avg)
#         # if indiv==True :
#         #     data_out= [data_out[x] for x in range(0,len(data_out),10)] ##pour l annee 2019 jusqu à mi juin on prend une part toute les 10
#         #     ind= [ind[x] for x in range(0,len(ind),10)]
#         #     time_stamp_tot= [time_stamp_tot[x] for x in range(0,len(time_stamp_tot),10)]
#         #     flag_=[flag_[x] for x in range(0,len(flag_),10)]
        
#         # ## Flag of files (saturation of channels)??
        
#         # data_out=[data_out[e] for e in [i for i, e in enumerate(flag_) if (e[0] <2000)]]#&(e != (2073,)) &(e != (2079,))&(e != (2329,))]]#| (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]###############supprime les datas saturées
#         # time_stamp_tot=[time_stamp_tot[e] for e in [i for i, e in enumerate(flag_) if (e[0] <2000)]]#&(e != (2073,)) &(e != (2079,))&(e != (2329,))]]# | (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]
#         # flag_=[flag_[e] for e in [i for i, e in enumerate(flag_) if (e[0] <2000)]]#&(e != (2073,)) &(e != (2079,))&(e != (2329,))]]# |(e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,)) ]]
        
#         # # data_out=[data_out[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]###############supprime les datas saturées
#         # # time_stamp_tot=[time_stamp_tot[e] for e in [i for i, e in enumerate(flag_) if (e == (16,))]]# | (e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,))]]
#         # # flag_=[flag_[e] for e in [i for i, e in enumerate(flag_) if (e == (16,))]]# |(e==(17,)) | (e==(18,)) | (e==(19,)) | (e==(20,)) | (e==(21,))  | (e==(22,)) | (e==(23,)) ]]
        
#         ###--------------- Inc script ----------------------###
#         ### Here you deal with empty files #######
#         ind=[i for i in range(0, len(data_out)) if len(data_out[i])!=0]#[data_out[i][:,1] for i in range(0,len(data_out))]
#         time_stamp_tot= [time_stamp_tot[x] for x in ind]
#         data_out= [data_out[x] for x in ind]  
#         flag_= [flag_[x] for x in ind] 
        
#         ##Sampling of particles: 1 particles/ x particles (group of particles - avg)
#         if indiv==True :## 1/1 or 1/10 (particles reduce the time of data traitment)
#             data_out= [data_out[x] for x in range(0,len(data_out),10)] ###10=a that is the group of particles avg ##pour l annee 2019 jusqu à mi juin on prend une part toute les 10
#             ind= [ind[x] for x in range(0,len(ind),10)]
#             time_stamp_tot= [time_stamp_tot[x] for x in range(0,len(time_stamp_tot),10)]
#             flag_=[flag_[x] for x in range(0,len(flag_),10)]
            
#         ## Flag of files (saturation of channels)
#         if filtre==True:
#             data_out=[data_out[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(24,)) | (e==(32,)###############supprime les datas saturées
#             time_stamp_tot=[time_stamp_tot[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(24,)) | (e==(32,))
#             flag_=[flag_[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(24,)) | (e==(32,))
        
#         ##Remove measurements for previous days/avoid rep
#         time_stamp_tot=list(filter(lambda x: x<86400,time_stamp_tot)) 
#         data_out=data_out[:len(time_stamp_tot)]
#         flag_=flag_[:len(time_stamp_tot)]
        
#         del ind
#         return data_out,sorted(time_stamp_tot),date,flag_

####################################################scattering##################################
def extract_time_depedant_scat_inc_split(filenames,path,indiv=False):###path= '/cnrm/mnpca/Campagnes/hBC/observatoire/Base_Plateforme/2019/sp2/20190328',filenames=sorted(glob(path+'*.sp2b'))
    
    #print([filenames])
    
    data_scatt,data_inc,data_split,time_stamp,flows_tot,date,flag_=[],[],[],[],[],[],[]
    
    for i in ([filenames]): 
        url1=i
        url_hk=glob(path+'*.hk')#glob(path+path[-9:-1]+'*.hk')
        
        #print('ATENTION .hk file is:',len(url_hk))
        #print('url hk: ',url_hk[0])
        
        hk=[]
              
        #on extrait les flows du fichier hk
        if len(url_hk)==1:flow_data=pd.read_csv(url_hk[0],sep='\t',header=0,usecols=[0,2],na_values=99999,skiprows=lambda x : x%10)
    
        else: 
            print('ATENTION .hk file is:',len(url_hk))
            [hk.append(pd.read_csv(i,sep='\t',header=0,usecols=[0,2],na_values=99999)) for i in url_hk]
            
            #print('hk values:',hk[0])
            
            flow_data=pd.DataFrame(pd.concat(hk,axis=0))
            
        flow_data.reset_index(drop = True, inplace = True) 
        flow_data.drop(index = np.where((flow_data['Time (sec)']>86400) | (flow_data['Time (sec)']<0 ))[0], inplace = True)
        
        print('flow_data from hk files:',len(flow_data),' including a size of:',len(url_hk))
        #print('Time of hk from flow_data',flow_data['Time (sec)'][0:10])
        
        ###on extrait les donnees du fichier sp2b
        
        #print(url1)
        
        data_out,time_stamp_tot,date,flag=extraction_donnees_sp2b(url1,indiv)
        
        #print('Time of sp2 from sp2 file',time_stamp_tot[0:10])
        
        ####-------------------- It seems to be a filter that doesn't work (or works?) when you have two hk files---------###
        
        #print(time_stamp_tot[0:10])
        # print(flow_data['Time (sec)'].values[-1])
        
        # data_out=[j for i, j in enumerate(data_out) if i not in [np.where(time_stamp_tot> flow_data['Time (sec)'].values[-1])][0][0]]        
        # flag=[j for i, j in enumerate(flag) if i not in [np.where(time_stamp_tot> flow_data['Time (sec)'].values[-1])][0][0]]
        # time_stamp_tot=[j for i, j in enumerate(time_stamp_tot) if i not in [np.where(time_stamp_tot> flow_data['Time (sec)'].values[-1])][0][0]]
        
        ##on attribue un flow à chaque event
        #flows=SP2_fonctions_trt_data_brutes.create_flows_with_hk(time_stamp_tot,flow_data)
        
        ###-----ou avec digitize---###
        if not flow_data['Time (sec)'].is_monotonic_increasing:
            flow_data=flow_data.iloc[:flow_data['Time (sec)'].idxmax()+1]
        
        flows=flow_data['Sample Flow LFE (vccm)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)]
        
        # test_time=flow_data['Time (sec)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)]
        # print('Time of hk identified: ',test_time[0:10])
        
        flows.reset_index(drop=True, inplace=True)
        flows_tot.append(flows)
        
        print('flow total:',len(flows_tot[0]))
        
        # print('--- after the filter with the flow, the data_out size is: ',len(data_out),' ---------')
        # print('--- after the filter with the flow, the time_tot size is: ',len(time_stamp_tot),' ---------')
        # print('--- after the filter with the flow, the flows size is: ',len(flows),' ---------')
        # print('----Flows in common time from hk and sp2----:',len(flow_data['Sample Flow LFE (vccm)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)]))
        
        #print(flow_data['Sample Flow LFE (vccm)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)])
        #print('---- Times in common: ',flow_data['Time (sec)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)])
        #print(flows)
        ####----------------------------------------------------------------------------------------------------------###
        
        #####on regroupe dans une tab tous les évènements de chaque channel 
        
        # tab_scat_hg.append(data_out[i][:,0])
        # tab_inc_wb_hg.append(data_out[i][:,1])
        # tab_inc_nb_hg.append(data_out[i][:,2])
        # tab_split_hg.append(data_out[i][:,3])
        # tab_scat_lg.append(data_out[i][:,4])
        # tab_inc_wb_lg.append(data_out[i][:,5])
        # tab_inc_nb_lg.append(data_out[i][:,6])
        # tab_split_lg.append(data_out[i][:,7])        
        
        # # ### ------------- HG -------------------####
        tab_scat_lg=[data_out[i][:,0] for i in range(0,len(data_out))] # Now scat_hg => 0 / before scat_lg => 4
        tab_split_lg=[data_out[i][:,3] for i in range(0,len(data_out))] # Now split_hg => 3 / before split_lg => 7
        tab_inc_wb_lg=[data_out[i][:,1] for i in range(0,len(data_out))] # Now inc_wb_lg => 5 / before inc_wb_hg => 1
        
        ###--------------- LG ------------------####
        # tab_scat_lg=[data_out[i][:,4] for i in range(0,len(data_out))] # Now scat_hg => 0 / before scat_lg => 4
        # tab_split_lg=[data_out[i][:,7] for i in range(0,len(data_out))] # Now split_hg => 3 / before split_lg => 7
        # tab_inc_wb_lg=[data_out[i][:,5] for i in range(0,len(data_out))] # Now inc_wb_lg => 5 / before inc_wb_hg => 1
        
        data_split.append(tab_split_lg)
        flag_.append(flag)
        data_inc.append(tab_inc_wb_lg)
        data_scatt.append(tab_scat_lg)
        time_stamp.append(time_stamp_tot)
        
        print('Final size of data incandescence: ',len(data_inc[0]),'Final size of data scattering: ',len(data_scatt[0]))
        
        del tab_scat_lg
        del tab_inc_wb_lg
        del tab_split_lg
        del time_stamp_tot
        del flag
        
    return data_scatt,data_inc,data_split,time_stamp,flows_tot,date,flag_
        
  
def convert_peak_height_to_scat_eff(max_scat_3pts,homogene,gain='lg'):
    # CF=-36373
    # CF=-39450
    if gain=='hg':CF=-41638 #ACROSS both calib:-209920 #/# Pic du midi: -37500
    else : CF=-3742# --> for LG from Sarah Tinorua
    #
    
    if homogene==True:
        max_scat_3pts['scat_eff']=max_scat_3pts['Height_sca'].apply(lambda x:x/(-9.99*CF))  #in fg
    else:
        max_scat_3pts['scat_eff_core']=max_scat_3pts['Height_sca_core'].apply(lambda x:x/(-9.99*CF))  #in fg
        max_scat_3pts['scat_eff_whole']=max_scat_3pts['Height_sca_whole'].apply(lambda x:x/(-9.99*CF))  #in fg

def convert_peak_height_to_scat_eff_with_inc(max_scat_3pts):
    # CF=-36373
    # CF=-39450
    # CF=-37500
    CF=-3735# --> for LG from Sarah Tinorua
    max_scat_3pts['scat_eff_whole']=max_scat_3pts['Height_sca_whole'].apply(lambda x:x/(-9.99*CF))  #in fg

def convert_scat_eff_to_opt_diam(max_scat_3pts,path_table,homogene):
#    import miepython
#    diam=np.arange(0.02,1+0.01,0.0001)
#    l=1.064
#    size_param=(diam*np.pi)/l
#    qext, qsca, qback, g = miepython.mie(m,size_param)
#    df_miepy=pd.DataFrame({'D':diam*1000,'Scat_efficiency':qsca,'x':size_param})    
#    max_scat_3pts['D']=df_miepy['D'].iloc[np.digitize(max_scat_3pts['scat_eff'],df_miepy['Scat_efficiency'].values)].values
    ################avec les tables de igor################
    
    if homogene==True:
        tab_igor=pd.read_csv(path_table,sep=',',header=0)
        max_scat_3pts['D']=tab_igor['Dcore'].iloc[np.digitize(max_scat_3pts['scat_eff'].values,tab_igor['sig'].values)].values
    else:    
        tab_igor=pd.read_csv(path_table,sep=',',header=0)
#        dist=(tab_igor.iloc[:,1:].values-0.08)**2
        ###faux
#        max_scat_3pts['Dcore']= [float(tab_igor.Dcore[np.argwhere((tab_igor.iloc[:,1:].values-i)**2==np.nanmin((tab_igor.iloc[:,1:].values-i)**2))[0][0]]) for i in max_scat_3pts['scat_eff_core']]
#        max_scat_3pts['Dcoating']=[float(tab_igor.columns[1:][np.argwhere((tab_igor.iloc[:,1:].values-i)**2==np.nanmin((tab_igor.iloc[:,1:].values-i)**2))[0][1]]) for i in max_scat_3pts['scat_eff_whole']]
###vrai
        max_scat_3pts['Dcore']= [float(tab_igor.Dcore[np.argwhere((tab_igor.iloc[:,1].values-i)**2==np.nanmin((tab_igor.iloc[:,1].values-i)**2))[0][0]]) for i in max_scat_3pts['scat_eff_core']]
        max_scat_3pts['Dcoating']=[float(tab_igor.columns[int(np.where((pd.Series(tab_igor[tab_igor['Dcore']==j].values[0][1:])-i)**2==np.nanmin((pd.Series(tab_igor[tab_igor['Dcore']==j].values[0][1:])-i)**2))[0][0])+1]) for i,j in zip(max_scat_3pts['scat_eff_whole'],max_scat_3pts['Dcore'])]
#np.where((tab_igor[tab_igor['Dcore']==115].T-i)**2==np.nanmin(tab_igor[tab_igor['Dcore']==115].T-i)**2)


def convert_scat_eff_to_opt_diam_with_inc(max_scat_3pts,peaks_inc,path_table,homogene):
    if homogene==True:
        tab_igor=pd.read_csv(path_table,sep=',',header=0)
        max_scat_3pts['D_scat']=tab_igor['Dcore'].iloc[np.digitize(max_scat_3pts['scat_eff'].values,tab_igor['sig'].values)].values
    else:    
        tab_igor=pd.read_csv(path_table,sep=',',header=0)
#        dist=(tab_igor.iloc[:,1:].values-0.08)**2
        ###faux
#        max_scat_3pts['Dcore']= [float(tab_igor.Dcore[np.argwhere((tab_igor.iloc[:,1:].values-i)**2==np.nanmin((tab_igor.iloc[:,1:].values-i)**2))[0][0]]) for i in max_scat_3pts['scat_eff_core']]
#        max_scat_3pts['Dcoating']=[float(tab_igor.columns[1:][np.argwhere((tab_igor.iloc[:,1:].values-i)**2==np.nanmin((tab_igor.iloc[:,1:].values-i)**2))[0][1]]) for i in max_scat_3pts['scat_eff_whole']]
###vrai
        max_scat_3pts['Dcore_scatt']= [float(tab_igor.Dcore[np.argwhere((tab_igor.iloc[:,1].values-i)**2==np.nanmin((tab_igor.iloc[:,1].values-i)**2))[0][0]]) for i in max_scat_3pts['scat_eff_core']]

        max_scat_3pts['Dcore']=myround(peaks_inc['D'],5)
        max_scat_3pts['Dcoating']=[float(tab_igor.columns[int(np.where((pd.Series(tab_igor[tab_igor['Dcore']==j].values[0][1:])-i)**2==np.nanmin((pd.Series(tab_igor[tab_igor['Dcore']==j].values[0][1:])-i)**2))[0][0])+1]) for i,j in zip(max_scat_3pts['scat_eff_whole'],max_scat_3pts['Dcore'])]


def get_peaks_heigh_lg_scat(df_tab_scat_hg,time_sca):
    
    ################################lg
    idx_max_scat_lg=pd.Series(df_tab_scat_hg.idxmax(axis = 1))
    ind_lg=np.where((idx_max_scat_lg>90) |(idx_max_scat_lg<15 ))
    idx_max_scat_lg.dropna(inplace=True)
#    idx_max_scat_lg[idx_max_scat_lg>90]=np.nan
#    idx_max_scat_lg[idx_max_scat_lg<15]=np.nan
    idx_max_scat_lg.drop(index=ind_lg[0], inplace = True)
    time_sca_f=[time_sca[i] for i in idx_max_scat_lg.index] 

    max_scat_3pts_lg=np.array([])
    for i in idx_max_scat_lg.index:
#        try :
            max_scat_3pts_lg=np.append(max_scat_3pts_lg,np.nanmean([df_tab_scat_hg.iloc[i,int(idx_max_scat_lg[i])],df_tab_scat_hg.iloc[i,int(idx_max_scat_lg[i])-1],df_tab_scat_hg.iloc[i,int(idx_max_scat_lg[i])+1]]))
#        except Exception as e:       
#            print(e)
#            max_scat_3pts_lg=np.append(max_scat_3pts_lg,np.nan)
            
    max_scat_3pts_lg=pd.DataFrame({'Height_sca':max_scat_3pts_lg,'ind_sca':idx_max_scat_lg.index,'pos_sca':idx_max_scat_lg,'time':time_sca_f})
    return max_scat_3pts_lg         

def get_peaks_heigh_lg_for_scat(df_tab_inc_wb_lg,time_inc):
    
    ################################lg
    idx_max_inc_lg=pd.Series(df_tab_inc_wb_lg.idxmax(axis = 1))
    ind_lg=np.where((idx_max_inc_lg>70) |(idx_max_inc_lg<25 ))
    idx_max_inc_lg.dropna(inplace=True)
    idx_max_inc_lg.drop(index=ind_lg[0], inplace = True)
    time_inc_f=[time_inc[i] for i in idx_max_inc_lg.index] 
    
    max_inc_3pts_lg=np.array([])
    for i in idx_max_inc_lg.index:
    
        max_inc_3pts_lg=np.append(max_inc_3pts_lg,np.nanmean([df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])],df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])-1],df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])+1]]))
    
    max_inc_3pts_lg=pd.DataFrame({'Height_inc':max_inc_3pts_lg,'ind_inc':idx_max_inc_lg.index,'pos_inc':idx_max_inc_lg,'time':time_inc_f})
    return max_inc_3pts_lg         

def convert_peak_height_to_mass_lg_for_scat(max_inc_3pts_lg):
    
        ##########use calibration to convert peak height to mass
    ###################################################coefs of LOW GAIN broadband calibration 
    
    a=0.0956982 #coefs validés par Sarah Tinorua
    b=0.00285735
    c=6.67325E-8
    max_inc_3pts_lg['mass_inc']=max_inc_3pts_lg['Height_inc'].apply(lambda x:a+b*x+c*x**2)  #in fg
    
########################""tri pour LEO##########################
def tri_signaux_bc(df_tab_inc_wb_lg,tab_bc_coated,pos_max):
#    bc_inc_av_diff=tab_bc_coated.iloc[np.where([a<b for (a,b) in zip([df_tab_inc_wb_lg.loc[tab_bc_coated.drop(columns='t_split').loc[i].name].idxmax() for i in tab_bc_coated.index],[i[0] for i in pos_max])])]
#    bc_diff_av_inc=tab_bc_coated.iloc[np.where([a>b+2 for (a,b) in zip([df_tab_inc_wb_lg.loc[tab_bc_coated.drop(columns='t_split').loc[i].name].idxmax() for i in tab_bc_coated.index],[i[-1] for i in pos_max])])]
#    bc_desintegre=tab_bc_coated.iloc[np.where(np.array([a<b for (a,b) in zip([df_tab_inc_wb_lg.loc[tab_bc_coated.drop(columns='t_split').loc[i].name].idxmax() for i in tab_bc_coated.index],[i[-1] for i in pos_max])]) & np.array([a>b for (a,b) in zip([df_tab_inc_wb_lg.loc[tab_bc_coated.drop(columns='t_split').loc[i].name].idxmax() for i in tab_bc_coated.index],[i[0] for i in pos_max])]))]
#    bc_coate=tab_bc_coated[~tab_bc_coated.index.isin(np.concatenate([bc_inc_av_diff.index,bc_diff_av_inc.index,bc_desintegre.index]))]
#    return bc_inc_av_diff,bc_diff_av_inc,bc_desintegre,bc_coate
    ##############nvelle version 21/02/22
    bc_inc_av_diff=tab_bc_coated.iloc[np.where([a<b for (a,b) in zip([df_tab_inc_wb_lg.loc[tab_bc_coated.drop(columns='t_split').loc[i].name].idxmax() for i in tab_bc_coated.index],[i[0] for i in pos_max])])]
    bc_coate=tab_bc_coated[~tab_bc_coated.index.isin(bc_inc_av_diff.index)]
    return bc_inc_av_diff,bc_coate

def get_laser_profile(df_tab_scat_only,nb,pourcentage_leo)    :
    from scipy.optimize import curve_fit
    ##############on normalise les signaux avant de les fitter :normalises les particules-ne-contenant-pas-de-BC: en y par le max de leur pic, et en x par rapport au Tsplit/idxmax du PSD.
###ou on selectionne d'abord les signaus avec tsplit2centre =12 (valeur la + fréqente) et où les signaux de diffusion sont > à 6300
    df_scat_only_norm=df_tab_scat_only.iloc[0:-1:nb].copy()#.iloc[0:-1:10].copy()
    for i in range(0,len(df_scat_only_norm)):
        
    #    df_tab_scat_only.iloc[i]=df_tab_scat_only.iloc[i].shift(int(np.median(t_split_only)-t_split_only[i])) #normalise par tsplit ==> pas bon
        df_scat_only_norm.iloc[i]=df_scat_only_norm.iloc[i].shift(int(np.median(df_scat_only_norm.idxmax(axis=1))-df_scat_only_norm.iloc[i].idxmax())) #normalise par idxmax
    
    df_scat_only_norm=df_scat_only_norm.div(df_scat_only_norm.max(axis=1), axis = 0)
    
    ###moyenne des siganx normalisés:
    mean_scat_only=df_scat_only_norm.mean()
    
    ########on fitte la forme d'une particule purement diffusante pour obtenir le profil du laser avec t_centre =mu (split + notch position à recuperer) et sigma
    def gauss_laser(x,A, mu, sigma):
        return ((A/(sigma* np.sqrt(2*np.pi)))*np.exp(-((x-mu)**2)/(2*sigma**2)))#)
    
    
    x=np.linspace(0,99,100)*0.4
    popt,pcov=curve_fit(gauss_laser,x,mean_scat_only[0:100],p0=[1,8.6,1],maxfev=50000)#
    f=gauss_laser(x,*popt)    
    r_squared = 1 - (np.sum((mean_scat_only[0:100]- gauss_laser(x,*popt))**2) / np.sum((mean_scat_only[0:100]-np.mean(mean_scat_only[0:100]))**2))
    
    
    ####################################on calcule le temps où le profil du laser vaut 5% de sa valeur maximale
    t_alpha2center=round(popt[1]/0.4-np.where(abs(np.array(f[:40])-pourcentage_leo/100*max(f))==min(abs(np.array(f[:40])-pourcentage_leo/100*max(f))))[0][0])
    return df_scat_only_norm,f,popt,r_squared,t_alpha2center#popt,r_squared,t_alpha2center

def fit_leo(df_a_traiter,df_tab_inc_wb_lg,l_popt,l_t_alpha2center,t_split_only):#(df_bc,df_tab_inc_wb_lg,popt,t_alpha2center,t_split_only)
    params=[]
    fit=[]
    from scipy.optimize import curve_fit
    for i in range(0,len(df_a_traiter)):
#        print(df_a_traiter.iloc[i].name)
        # pour tab_bc_coate entier:id_bc=74#2: bc TRES PEU coate#69:inc avant diff # 94: bc pas trés coaté #137 : tres bon fit, un peu grand fit #140: bc desintegre #112 bc_desintegre
        exple_bc=df_a_traiter.iloc[i,:100]#.iloc[:100]
        tsplit=df_a_traiter.iloc[i,100]
        exple_bc.replace(np.nan,0,inplace=True)
        #mu=df_bc.iloc[id_bc,100]+12
        sigma=l_popt[2]#[i]
        x=np.linspace(0,99,100)*0.4
        def gauss_laser_fit(x,A):
            return ((A/(sigma* np.sqrt(2*np.pi)))*np.exp(-((x-(tsplit*0.4+(l_popt[1]-np.median(t_split_only)*0.4)))**2)/(2*sigma**2)))#[i]mu=tsplit*0.4+(popt[i][1]-np.median(t_split_only)*0.4)
        
        #### 1 fit de la partie avant t_alpha ( a recalculer à partir de t-split de exple_bc= whole particle BC + coating
        t_alpha=round(tsplit+l_popt[1]/0.4-np.median(t_split_only)-l_t_alpha2center)#[i][i]int(tab_bc_coated.iloc[id_bc,100]-t_alpha2split)
        popt2,pcov2=curve_fit(gauss_laser_fit,x[:t_alpha+1],exple_bc.values[:t_alpha+1],p0=[100000],maxfev=5000)#50000
#        f2=gauss_laser_fit(x,*popt2)
        
        r_squared2 = 1 - (np.sum(( exple_bc.values[:t_alpha+1]-np.array( gauss_laser_fit(x,*popt2))[:t_alpha+1])**2)/ np.sum((exple_bc.values[:t_alpha+1]-np.mean(exple_bc.values[:t_alpha+1]))**2))

        #### 2 fit de la partie après t_core= bar BC core: on choisit t_core justeavant t_split => 0.4 microsec avant
        try:
            t_core=int(df_tab_inc_wb_lg.loc[exple_bc.name].idxmax()-4) ###int(exple_bc[pos_max[id_bc][0]:pos_max[id_bc][1]].idxmin())
            t_inc=int(df_tab_inc_wb_lg.loc[exple_bc.name].idxmax())#t_core-1##int(tab_bc_coated.iloc[id_bc]['t_split'])t cpore juste avant l'incandescence
            popt3,pcov3=curve_fit(gauss_laser_fit,x[t_core:t_inc],exple_bc.values[t_core:t_inc],p0=[10000],maxfev=5000)#x[t_core:exple_bc[t_core+1:].idxmax()+1]#10000
#            f3=gauss_laser_fit(x,*popt3)
            
            r_squared3 = 1 - (np.sum((exple_bc.values[t_core:t_inc]-np.array( gauss_laser_fit(x,*popt3))[t_core:t_inc])**2)/ np.sum((exple_bc.values[t_core:t_inc]-np.mean(exple_bc.values[t_core:t_inc]))**2))
            params.append(pd.DataFrame({'A':[popt2[0]/(sigma* np.sqrt(2*np.pi)),popt3[0]/(sigma* np.sqrt(2*np.pi))],'r2':[r_squared2,r_squared3]},index=['whole','core']))
            fit.append(df_a_traiter.iloc[i].name)
        except AttributeError:                 
    #        print('LEO fit for core failed : possible reason : missed incandescence signal')
            params.append(pd.DataFrame({'A':[popt2[0]/(sigma* np.sqrt(2*np.pi))],'r2':[r_squared2]},index=[df_a_traiter.iloc[i].name]))
            fit.append(df_a_traiter.iloc[i].name)
        del exple_bc
    return params,fit

    
    
def modif_calib_factor_qsca(path,old_CF,new_CF,path_table,homogene):
    file=pd.read_csv(path,sep='\t', header =0)
    file.set_index(pd.to_datetime(file.iloc[:,0],format='%Y-%m-%d %H:%M:%S.%f'),inplace=True,drop=True)
    del file['Unnamed: 0']
    file ['scat_eff_core']=file['scat_eff_core']*(old_CF/new_CF)
    file ['scat_eff_whole']=file['scat_eff_whole']*(old_CF/new_CF)
    convert_scat_eff_to_opt_diam(file,path_table,homogene)
    file ['Dwhole']=file['Dcore']+2*file['Dcoating']
    file.to_csv(path,sep='\t')

#########################################################################fonctions pour vérifs de LEO ######################################################
def arrange_in_size_distrib_smps(df,a=10,p=10):###############avec a=10 si une minute/10, et p=10 si 1 part/10
        #on récupère les milieux de classe
    milieu_classe=pd.read_csv('/home/tinoruas/Documents/These_BC/HTDMA/traitement_htdma_thierry/Traitement_données/milieuclasse.txt', sep='\s+', header=None, usecols=[0],na_values=999999.000, engine='python') 
    
    #on calcule le log des milieux de classe
    log_mil = np.log(milieu_classe)
    
    #borne maximale
    
    #listes
    Bornes = [558.865]
    Log_Bor = [m.log(558.865)]
#    Bornes.append(558.865)
#    Log_Bor.append(m.log(558.865))
    
    i = 0
    while i < (len(log_mil)-1) :
        Logborne = Log_Bor[i]-log_mil.iloc[i] + log_mil.iloc[i+1]
        Log_Bor.append(Logborne)
        borne = m.exp(Logborne)
        X = round(borne,2)
        Bornes.append(X)
        i += 1
    
    Bornes.reverse()
    j=0
    PT = np.zeros(len(Bornes))
    while (j < len(Bornes)-1) :
        i=0
        #Z = PT[j]
        while i < (len(df['D'])) : 
    
                if df.loc[df.index[i],'D'] > Bornes[j] and df.loc[df.index[i],'D'] <= Bornes[j+1] :
                    PT[j] = PT[j] + 1
                    
                    i+=1
                else : 
                    i+=1    
        j += 1
        #calcul concentration en particules avec le debit du CPC et sa dillution: 120cm3/min soit 2cm3/s or on est à 10ms 1.6667 cm3/10ms
#    debit= 2
    deltat=(df.index[len(df['D'])-1]-df.index[0]).total_seconds()
    concentration = (PT*a*p)/(2*deltat)  ###########
#    somme=sum(concentration)
#    concentration=concentration/somme
#    df_final = pd.DataFrame({'D':Bornes, 'N': PT, 'C': concentration})
    return pd.DataFrame({'D':Bornes, 'N': PT, 'C': concentration}) 

def arrange_in_size_distrib(df,a=10,p=10):###############avec a=10 si une minute/10, et p=10 si 1 part/10
    df_=pd.DataFrame({'D':df['D'],'N':np.ones(len(df))})
#    Bornes=np.arange(0, 250.5, 0.5)
#    milieu_bornes=np.arange(10.25, 250, 0.5)
    
            #on récupère les milieux de classe
    milieu_classe=pd.read_csv('/home/tinoruas/Documents/These_BC/SP2/Scattering/milieu_classe002.csv', sep='\s+', header=None,na_values=999999.000, engine='python') 
    
    #on calcule le log des milieux de classe
    log_mil = np.log(milieu_classe)
    
    #listes
    Bornes = [556.865]
    Log_Bor = [m.log(556.865)]
#    Bornes.append(Dia_max)
#    Log_Bor.append(Log_max)
    
    i = 0
    while i < (len(log_mil)-1) :
        Logborne = Log_Bor[i]-log_mil.iloc[i] + log_mil.iloc[i+1]
        Log_Bor.append(Logborne)
        borne = m.exp(Logborne)
        X = round(borne,2)
        Bornes.append(X)
        i += 1
    
    Bornes.reverse()
    
    
#    debit= 2
    deltat=(df.index[len(df['D'])-1]-df.index[0]).total_seconds()
    PT=df_.groupby(pd.cut(df_["D"], Bornes)).sum()['N'].values
    PT=np.append(PT,0)
#    concentration = (PT*a*p)/(2*deltat)  ###########
#    somme=sum(concentration)
#    concentration=concentration/somme
    return pd.DataFrame({'D':Bornes, 'N': PT, 'C': (PT*a*p)/(2*deltat)})   

# def get_smps(filenames,p3,p97,sel,sel2):
#     url_header='/home/tinoruas/Documents/These_BC/smps/header_smps.csv'
#     my_list = open(url_header).read().splitlines()
#     del my_list[3:8]
#     del my_list[106:132]
#     del my_list[-1]
#     del my_list[3]
#     df_all=[]
#     for i in filenames:
        
#         df=pd.read_csv(i, sep = '\t',usecols= my_list,header=18,na_values=99999.999,engine='python',error_bad_lines=False,warn_bad_lines=True)
#     #    df.columns=[x.strip(' ') for x in df.columns]
#     #    df=df[my_list]
#         try :
#             idx_to_delete=[row for row in df['Sample #'].index if not df['Sample #'].iloc[row].isdigit()]
#             df.drop(index=idx_to_delete,inplace=True)
#         except :
#             pass
#         df['time']=df['Date']+' '+df['Start Time']
#         df['time']=pd.to_datetime(df['time'],format='%m/%d/%y %H:%M:%S')
#         del(df['Date'],df['Start Time'])
#         df.loc[df.isnull().any(axis=1), :] = np.nan
#         df.set_index('time',inplace=True,drop=True)
#         df_all.append(df)
#     df=pd.concat(df_all,axis=0)#,ignore_index=True    
#     del df['Sample #']
#     df=df[(df.index>sel) & (df.index<sel2)]
#     fonctions_de_base.traitement_pollution_precip(df, my_list[3:])
#     del df['time']
#     df['tot_conc']=df.iloc[:,-1]
#     del (df[df.columns[-2]])
#     del (df[df.columns[0]])
    
#     df=df.astype(np.float64)
#     df[df['tot_conc']>40000]=np.nan#
#     df=df.sort_index(axis = 0)
#     Zlog=df.drop(columns=['tot_conc'])
#     a=Zlog.T#.apply(lambda x:x.transpose())
#     a.index=[float(x) for x in a.index]
#     #### #calcul de dN/dlog
    
#     #Zlog=Zlog.div(0.01563648)
#     a[a<0.1]=np.nan
#     ########ou
#     #Zlog=Zlog.reset_index()
#     # log
#     for i in range (0, len(a)-1):
#         print(a.iloc[i,:])
    
#         a.iloc[i,:]=a.iloc[i,:].div(np.log10(a.index[i+1]/a.index[i]))
#     a_all=pd.concat([a.mean(axis=1),a.median(axis=1),a.quantile(p3,axis=1),a.quantile(p97,axis=1)],axis=1)
#     a_all.columns =['mean','median','p'+str(p3),'p'+str(p97)]
#     return a_all
######################################################################### fin fonctions pour vérifs de LEO ######################################################
