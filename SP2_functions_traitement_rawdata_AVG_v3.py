#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 25 11:38:23 2023

@author: tinoruas modified by velazqueza
"""
import struct
import datetime as dt
import numpy as np
import pandas as pd
import math as m

def nansumwrapper(a, **kwargs):
    if all(np.isnan(a)):
        return np.nan
    else:
        return np.nansum(a, **kwargs)    
    
def extraction_donnees_sp2b(url,indiv=False,filtre=False):
    data_out=[]
#    time_out=[]
#    event_out=[]
    time_stamp_tot=[]
    flag_=[]
    date_01011904 = dt.datetime.strptime("1904-01-01 00:00:00", "%Y-%m-%d %H:%M:%S")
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
                date = date_01011904 + delta_sec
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
########---- Here you deal with empty files ----########
        ind=[i for i in range(0, len(data_out)) if len(data_out[i])!=0]#[data_out[i][:,1] for i in range(0,len(data_out))]
        time_stamp_tot= [time_stamp_tot[x] for x in ind]
        data_out= [data_out[x] for x in ind]  
        flag_= [flag_[x] for x in ind] 
        
########-Here you set the parameter 'a': 1 every 'a' particles (group of particles - avg) ###################
        if indiv==True :## 1/1 or 1/10 (particles reduce the time of data traitment)
            ###10=a that is the group of particles avg!##
            parameter_a_ini = 5 #check the ini file 
            data_out= [data_out[x] for x in range(0,len(data_out),parameter_a_ini)] 
            ind= [ind[x] for x in range(0,len(ind),parameter_a_ini)]
            time_stamp_tot= [time_stamp_tot[x] for x in range(0,len(time_stamp_tot),parameter_a_ini)]
            flag_=[flag_[x] for x in range(0,len(flag_),parameter_a_ini)]
            
            ##----Pic du midi, Sarah script--- ###
            # data_out= [data_out[x] for x in range(0,len(data_out),10)] ##pour l annee 2019 jusqu à mi juin on prend une part toute les 10
            # ind= [ind[x] for x in range(0,len(ind),10)]
            # time_stamp_tot= [time_stamp_tot[x] for x in range(0,len(time_stamp_tot),10)]
            # flag_=[flag_[x] for x in range(0,len(flag_),10)]
            
            
        if filtre==True:## Flag of files (saturation of channels)
            data_out=[data_out[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(24,)) | (e==(32,)###############supprime les datas saturées
            time_stamp_tot=[time_stamp_tot[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(24,)) | (e==(32,))
            flag_=[flag_[e] for e in [i for i, e in enumerate(flag_) if (e == (16,)) ]]#| (e==(24,)) | (e==(32,))
        time_stamp_tot=list(filter(lambda x: x<86400,time_stamp_tot)) ##Remove measurements for previous days/avoid rep
        data_out=data_out[:len(time_stamp_tot)]
        flag_=flag_[:len(time_stamp_tot)]
        return data_out,sorted(time_stamp_tot),date,flag_

def create_flows_with_hk(time_stamp,flow_data)   :##on attribue un flow à chaque event

    flows=[]
    ind=np.where((abs(flow_data['Time (sec)']-time_stamp[0]))<=0.5)
    ind_end=np.where((abs(flow_data['Time (sec)']-time_stamp[-1]))<=0.5)
    flow_data=flow_data[ind[0][0]:ind_end[-1][0]-1] #+1
    flow_data.reset_index(drop=True, inplace=True)
    
    j=0
    k=0
    for j in range(0,len(flow_data)):
        for i in range(k,len(time_stamp)-1):    
            if(abs(flow_data.loc[j,'Time (sec)']-time_stamp[i])<=0.5):
                flows.append(flow_data.loc[j,'Sample Flow LFE (vccm)'])
                k+=1
                
    return flows   

def get_peaks_heigh_hg_and_lg(df_tab_inc_wb_hg,df_tab_inc_wb_lg):
    ######################hg
    #max_inc=pd.Series(df_tab_inc_wb_hg.max(axis = 1))
    idx_max_inc=pd.Series(df_tab_inc_wb_hg.idxmax(axis = 1))
    ind=np.where((idx_max_inc>70) |(idx_max_inc<25 ))
    idx_max_inc.dropna(inplace=True)
    idx_max_inc.drop(index=ind[0], inplace = True)
    
    max_inc_3pts=np.array([])
    for i in idx_max_inc.index:
    
        max_inc_3pts=np.append(max_inc_3pts,np.nanmean([df_tab_inc_wb_hg.iloc[i,int(idx_max_inc[i])],df_tab_inc_wb_hg.iloc[i,int(idx_max_inc[i])-1],df_tab_inc_wb_hg.iloc[i,int(idx_max_inc[i])+1]]))
       
    max_inc_3pts=pd.DataFrame({'Height':max_inc_3pts,'ind':idx_max_inc.index})
    
    
    ################################lg
    idx_max_inc_lg=pd.Series(df_tab_inc_wb_lg.idxmax(axis = 1))
    ind_lg=np.where((idx_max_inc_lg>70) |(idx_max_inc_lg<25 ))
    idx_max_inc_lg.dropna(inplace=True)
    idx_max_inc_lg.drop(index=ind_lg[0], inplace = True)
    
    max_inc_3pts_lg=np.array([])
    for i in idx_max_inc_lg.index:
    
        max_inc_3pts_lg=np.append(max_inc_3pts_lg,np.nanmean([df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])],df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])-1],df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])+1]]))
    
    max_inc_3pts_lg=pd.DataFrame({'Height':max_inc_3pts_lg,'ind':idx_max_inc_lg.index})
    
    
    ##on restreint le domaine de diamètres de chacuns des gain avant de les rassembler cad qu'on affine le calcul de la masse correspondante sur les petits diamètres 
    max_inc_3pts=max_inc_3pts.iloc[np.where(max_inc_3pts['Height']<=29942.4916)[0],:] 
    max_inc_3pts=max_inc_3pts.iloc[np.where(max_inc_3pts['Height']>461)[0],:] 
    max_inc_3pts_lg=max_inc_3pts_lg.iloc[np.where(max_inc_3pts_lg['Height']>=2935.8801824401885)[0],:] #2819.0672
    return max_inc_3pts,max_inc_3pts_lg   

def get_peaks_heigh_lg(df_tab_inc_wb_lg):
    
    ################################lg
    idx_max_inc_lg=pd.Series(df_tab_inc_wb_lg.idxmax(axis = 1))
    ind_lg=np.where((idx_max_inc_lg>70) |(idx_max_inc_lg<25 ))
    idx_max_inc_lg.dropna(inplace=True)
    idx_max_inc_lg.drop(index=ind_lg[0], inplace = True)
    
    max_inc_3pts_lg=np.array([])
    for i in idx_max_inc_lg.index:
    
        max_inc_3pts_lg=np.append(max_inc_3pts_lg,np.nanmean([df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])],df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])-1],df_tab_inc_wb_lg.iloc[i,int(idx_max_inc_lg[i])+1]]))
    
    max_inc_3pts_lg=pd.DataFrame({'Height':max_inc_3pts_lg,'ind':idx_max_inc_lg.index})
    return max_inc_3pts_lg         



def convert_peak_height_to_mass(max_inc_3pts,max_inc_3pts_lg):
    
        ##########use calibration to convert peak height to mass
    ###################################################coefs of LOW GAIN broadband calibration 
    #### Pic du midi #####
    # a=0.0956982 #coefs validés
    # b=0.00285735
    # c=6.67325E-8
    ######## ACROSS calibration  ######
    a=-0.00777401
    b=0.00285735
    c=6.7682207034E-8
    
    
    ###################################################coefs of HIGH GAIN broadband calibration 
    ###################################################/!\/!\/!\/!\ entre 70 et 300 nm compris /!\/!\/!\
    ### Pic du midi #####
    a_hg=0.337559 #coefs validés
    b_hg=0.000192321
    c_hg=3.30555E-9
    
#    ####rajouté
#    ind_hg=np.where(max_inc_3pts['Height']<29942.4916)
#    time_ind_hg=max_inc_3pts['time'][ind_hg]
#    max_inc_3pts=max_inc_3pts[ind_hg]
#    max_inc_3pts_lg=max_inc_3pts_lg[max_inc_3pts_lg['time']!=time_ind_hg]       
    ####end rajouté
    max_inc_3pts['mass']=max_inc_3pts['Height'].apply(lambda x:a_hg+b_hg*x+c_hg*x**2)  #in fg
    max_inc_3pts_lg['mass']=max_inc_3pts_lg['Height'].apply(lambda x:a+b*x+c*x**2)  #in fg
    
def convert_peak_height_to_mass_lg(max_inc_3pts_lg):
    
        ##########use calibration to convert peak height to mass
    ###################################################coefs of LOW GAIN broadband calibration 
    #### Pic du midi #####
    # a=0.0956982 #coefs validés
    # b=0.00285735
    # c=6.67325E-8
    
    ######## ACROSS calibration 22/06/30 ######
    a=-0.00777401
    b=0.00285735
    c=6.7682207034E-8
    
    
    max_inc_3pts_lg['mass']=max_inc_3pts_lg['Height'].apply(lambda x:a+b*x+c*x**2)  #in fg
    

###-----------------put in diameter classes-----------------------#####
def data_frame_final(df_inc, Bornes,a):
    j=0
    PT = np.zeros(len(Bornes))
    while (j < len(Bornes)-1) :
        i=0
        #Z = PT[j]
        while i < (len(df_inc['D'])) : 
    
                if df_inc.loc[df_inc.index[i],'D'] > Bornes[j] and df_inc.loc[df_inc.index[i],'D'] <= Bornes[j+1] :
                    
                    PT[j] = PT[j] + 1
                    i+=1
                else : 
                    i+=1    
        j += 1
    counts=PT*a ###prise en compte du facteur 1/10
#    somme=sum(counts)
#    counts=counts/somme 
    df_final = pd.DataFrame({'D':Bornes, 'N': counts})
    return df_final 

def data_frame_final_AVG_v1(df_inc, Bornes):
    #a = np.zeros(len(Bornes))
    #PT = np.zeros(len(Bornes))
    PT_a_diff = np.zeros(len(Bornes))
    PT_a_1 = np.zeros(len(Bornes))
    a1 = np.zeros(len(Bornes))
    adiff = np.zeros(len(Bornes))
    print('Starting the classification of Diameter (Dp)...')

    for j in range(len(Bornes)):
        count_total = 0
        #a_ini = 1  # Initialize a_ini to 1 by default
        a1[j] = 1

        for i in range(len(df_inc['D'])):
            #print(i)
            if Bornes[j] < df_inc.loc[df_inc.index[i], 'D'] <= Bornes[j + 1]:
                print('--Size found in range---')
                
                #PT[j] += 1
                #PT_a_1[j] += 1
                
                count_total += 1
                
            
                if df_inc.loc[df_inc.index[i], 'a_ini'] != 1:
                    # print('a_ini !=1 you need to get the value in a_ini')
                    #print('Time in i=', df_inc.loc[df_inc.index[i], 'TIME'])
                    
                    adiff[j] = df_inc.loc[df_inc.index[i], 'a_ini']
                    PT_a_diff[j] += 1
                    
                else:
                    #a1[j] = 1
                    PT_a_1[j] += 1
                    
            # else:
            #     #print('No size found')
            #     if df_inc.loc[df_inc.index[i], 'a_ini'] != 1:
            #         # print('a_ini !=1 you need to get the value in a_ini')
            #         a_ini = df_inc.loc[df_inc.index[i], 'a_ini']

        #a[j] = a_ini

        print('Size Bornes_j =', j, 'and Dp is:', Bornes[j])
        #print('Value of "a" is:', a_ini)

    # print('Size of "a" is:', len(a))
    #counts = PT * a  # Taking into account the factor 1/10
    counts_adiff = PT_a_diff * adiff
    counts_a1 = PT_a_1 * a1
    counts = counts_adiff + counts_a1

    #df_final = pd.DataFrame({'D': Bornes, 'N1': counts_a1,'a1':a1,'Ndiff': counts_adiff,'adiff':adiff})
    df_final = pd.DataFrame({'D': Bornes, 'N': counts})
    print('--The End--')
    return df_final


#################################################traitement par paquets de a particules, cela restera toujours 10, false si acquisition d'une minute par 10 minutes, true si acquisition de toutes les minutes
def calculate_concentrations(df_total,a,true):#True->1min of cycle / a=10 group of particles avg
    df_total['mass']=df_total['mass']*a  ##in fg
#    a=60
#    nb=int(( df_total['time'].iloc[-1]-df_total['time'].iloc[0])//a)
#    masses=[]
#    debits=[]
#    C_mass=[]
#    C_nb=[]
#    time=[]
#    ind=0
#    for i in range (0,nb):
##        ind=np.where(round(df_total['time'],1)==round(df_total.loc[0,'time'],1)+a*(i))
##        ind2=np.where(round(df_total['time'],1)==round(df_total.loc[0,'time'],1)+a*(i+1))
##        masses.append(df_total.loc[ind[0][0]:ind2[0][0],'mass'].sum())
##        debits.append(np.median(df_total.loc[ind[0][0]:ind2[0][0],'flow']))
##        C_mass.append((masses[i]/((debits[i]/60)*a))/1000) ###en microg/m3
##        C_nb.append(((ind2[0][0]-ind[0][0])*10)/((debits[i]/60)*a))
#           
#        ind=np.where((round(df_total['time'],1)<round(df_total.loc[0,'time'],1)+a*(i+1)) &(round(df_total['time'],1)>=round(df_total.loc[0,'time'],1)+a*(i)))
#        mass=df_total.loc[ind[0],'mass'].sum()
#        masses.append(mass)
#        deb=np.median(df_total.loc[ind[0],'flow'])
#        debits.append(deb)
#        C_mass.append((mass/((deb/60)*a))/1000) ###en microg/m3
#        C_nb.append((len(ind[0])*10)/((deb/60)*a))
#        time.append(np.nanmean(df_total.loc[ind[0],'time']))

#        ind=np.where(round(df_total['time'],1)==round(df_total.loc[0,'time'],1)+10*2)
#    return masses,debits,C_mass,C_nb,time
###############test
    if true!=True :
        vect_cycle=[]
        cycle=0
        for i in range (0,len(df_total)-1):
            df_total.loc[i,'delta_t']=(df_total.loc[i+1,'time']-df_total.loc[i,'time'])#/10
            df_total.loc[i,'sample_V']=df_total.loc[i,'flow']/60*df_total.loc[i,'delta_t'].total_seconds()
        
        
        
####################### Here you select the time of cycle measurement per particle ##ajouter si 1/10 minutes <- Sarah#####
            if df_total.loc[i,'delta_t']>np.timedelta64(8*60, 's'):
                cycle+=1
            vect_cycle.append(cycle)
        vect_cycle.append(0)
        df_total['cycle']=np.roll(vect_cycle,1)
#        df_total.cycle[i]=0 for i in range(0,len df_total) if df_total.cycle[i]>120
        df_total.sample_V.drop(index = np.where(df_total.sample_V>=120)[0], inplace = True)
        print("datas sommées supprimées")
            ##########################ajouter si 1/10 minutes
        #df_total['delta_t'][df_total['delta_t']<0]=np.nan    
        #df_total['sample_V']=df_total['flow']/60*[df_total['delta_t']
        #df_total['sample_V_flow_cstt']=median(flows_eff)/60*df_total['delta_t']
#        df_total['conc_mass']=(df_total['mass']/df_total['sample_V'])/1000
#        del df_total['ind']
        df_total=df_total[df_total['sample_V']>0]
        df_sampled=df_total.drop(columns=['Height', 'delta_t','sample_V','D'])#
        df_sampled['N']=np.ones(len(df_sampled))*a
    #    df_sampled=df_sampled.set_index('time')
        # df_sampled.time=pd.to_timedelta(df_sampled.time)/np.timedelta64(1, 's')
        df_resample = df_sampled.groupby(['cycle']).agg({'mass': nansumwrapper, 'flow': np.median, 'N':nansumwrapper,'time':np.mean})#str(a)+'s'
        df_resample.time=[dt.datetime.combine(df_total.time[0].date(),pd.to_datetime(i,unit='s').time()) for i in df_resample.time]
        df_resample['C_mass']=(df_resample['mass']/((df_resample['flow']/60)*60))/1000 ##in microg /m3
        
        df_resample['C_nb']=(df_resample['N'])/((df_resample['flow']/60)*60) ##in part/cm3
    else:

        for i in range (0,len(df_total)-1):
            df_total.loc[i,'delta_t']=(df_total.loc[i+1,'time']-df_total.loc[i,'time'])#/10
            df_total.loc[i,'sample_V']=df_total.loc[i,'flow']/60*df_total.loc[i,'delta_t'].total_seconds()
        df_total['cycle']=np.arange(0,len(df_total),1) 
        df_total['conc_mass']=(df_total['mass']/df_total['sample_V'])/1000
        del df_total['ind']
        df_sampled=df_total.drop(columns=['Height', 'delta_t','sample_V','conc_mass','D'])
        df_sampled['N']=np.ones(len(df_sampled))*a#
       
    #    df_sampled=df_sampled.set_index('time')
        # df_sampled.time=pd.to_timedelta(df_sampled.time)/np.timedelta64(1, 's')
        df_resample = df_sampled.groupby(['cycle']).agg({'mass': nansumwrapper, 'flow': np.median, 'N':nansumwrapper,'time':np.mean})#str(a)+'s'
        df_resample.time=[dt.datetime.combine(df_total.time[0].date(),pd.to_datetime(i,unit='s').time()) for i in df_resample.time]
        df_resample['C_mass']=(df_resample['mass']/((df_resample['flow']/60)*60))/1000  ##in microg /m3
        df_resample['C_nb']=(df_resample['N'])/((df_resample['flow']/60)*60)
        
#    df_sampled['flow']=df_sampled['flow'].resample('T').median()
#    df_sampled['N']=df_sampled['N'].resample('T').sum()
#    debits=df_total['mass'].resample('T').mean()
#    C_mass=df_total['mass'].resample('T').mean()
#    C_nb=[]
#    time=df_total['mass'].resample('T').mean()
        
    return df_resample#masses#,debits,C_mass,C_nb,time

##---pour echantillonnage 1 part /a, 1 minute /1----###
 
#def calculate_concentrations_simple_acq(df_total,a):
def calculate_concentrations_simple_acq(df_total):
    
    #df_total['mass']=df_total['mass']*a  ##in fg
    df_total['mass']=df_total['mass']*df_total['a_ini']
    
#    for i in range (0,len(df_total)-1):
#        df_total.loc[i,'delta_t']=(df_total.loc[i+1,'time']-df_total.loc[i,'time'])#/10
#        df_total.loc[i,'sample_V']=df_total.loc[i,'flow']/60*df_total.loc[i,'delta_t'].total_seconds()
    
    df_total['delta_t']=df_total['time'].diff()
    df_total['sample_V']=df_total['flow']/60*df_total['delta_t'].dt.total_seconds()
    
    #df_total['N']=np.ones(len(df_total))*a    
    df_total['N']=np.ones(len(df_total))*df_total['a_ini']
    
    df_resample=df_total.set_index(df_total['time'],drop=True).drop(columns=['Height','delta_t','D','ind']).resample('S').agg({'flow':np.median,'mass':nansumwrapper,'sample_V':nansumwrapper,'N':nansumwrapper,'time':np.mean})##before resample.(T) to have it in minutes
    df_resample['C_mass']=(df_resample['mass']/df_resample['sample_V'])/1000
    df_resample['C_nb']=(df_resample['N']/df_resample['sample_V'])
    return df_resample#masses#,debits,C_mass,C_nb,time

###premières 10sec
#ind1=np.where(round(df_total['time'],1)==round(df_total.loc[0,'time'],1)+10)
##df_total['cumul_tps']=df_total['delta_t'].cumsum()
#mass1=df_total.loc[0:ind1[0][0],'mass'].sum()
#debit1=np.median(df_total.loc[0:ind1[0][0],'flow'])
#concentration1=(mass1/((debit1/60)*10))/1000 ###en microg/m3
#conc_nbre1=(ind1[0][0]*10)/((debit1/60)*10)
##debit1=np.median(df_total['flow'])
#
###deuxiemes 10sec
#ind2=np.where(round(df_total['time'],1)==round(df_total.loc[ind1[0][0],'time'],1)+10)
##df_total['cumul_tps']=df_total['delta_t'].cumsum()
#mass2=df_total.loc[ind1[0][0]:ind2[0][0],'mass'].sum()
#debit2=np.median(df_total.loc[ind1[0][0]:ind2[0][0],'flow'])
#concentration2=(mass2/((debit2/60)*10))/1000 ###en microg/m3
#conc_nbre2=((ind2[0][0]-ind1[0][0])*10)/((debit2/60)*10)
#
#
###deuxièmes 10 sec +fin
#mass3=df_total.loc[ind1[0][0]:,'mass'].sum()
#debit3=np.median(df_total.loc[ind1[0][0]:,'flow'])
#concentration3=(mass3/((debit3/60)*(df_total['time'].iloc[-1]-df_total.loc[ind1[0][0],'time'])))/1000 ###en microg/m3
    
def get_df_final(url1,url_hk,a=0):#avec a le nombre de part total tel que n(mes)=1/a
    ###on extrait les flows du fichier hk
    flow_data=pd.read_csv(url_hk,sep='\t',header=0,usecols=[0,2,13],na_values=99999)

#    if len(flow_data):
#        flow_data.drop(flow_data.tail(1).index,inplace=True)
#    flow_data.drop(index = np.where(flow_data['Time (sec)']>=86400)[0], inplace = True)
    flow_data.drop(index = np.where((flow_data['Time (sec)']>=86400) | (flow_data['Time (sec)']<0 ))[0], inplace = True)
    ###on extrait les donnees du fichier sp2b
    data_out,time_stamp_tot,date,flag=extraction_donnees_sp2b(url1)
    time_stamp_tot=list(filter(lambda x: x<flow_data.iat[-1,0],time_stamp_tot))
    data_out=data_out[:len(time_stamp_tot)]
    flag=flag[:len(time_stamp_tot)]

    ##on attribue un flow à chaque event
    #flows=SP2_fonctions_trt_data_brutes.create_flows_with_hk(time_stamp_tot,flow_data)
    ###ou avec digitize
    flows=flow_data['Sample Flow LFE (vccm)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)]            
    flows.reset_index(drop=True, inplace=True)
    
    #####on regroupe dans une tab tous les évènements de chaque channel 
    
    tab_inc_wb_hg=[data_out[i][:,1] for i in range(0,len(data_out))] # channel 1
    #tab_inc_nb_hg=[data_out[i][:,2] for i in range(0,len(data_out))] # channel 2
    tab_inc_wb_lg=[data_out[i][:,5] for i in range(0,len(data_out))] # channel 5
    #tab_inc_nb_lg=[data_out[i][:,6] for i in range(0,len(data_out))] # channel 6
    
    
    ######on transforme les tab en dataframe
    df_tab_inc_wb_hg=pd.DataFrame(tab_inc_wb_hg)#[0:2011]
    #df_tab_inc_nb_hg=pd.DataFrame(tab_inc_nb_hg)
    df_tab_inc_wb_lg=pd.DataFrame(tab_inc_wb_lg)#[0:2011]
    #df_tab_inc_nb_lg=pd.DataFrame(tab_inc_nb_lg)
    
    
    ###############enlève les signaux saturés
    
    
    df_tab_inc_wb_hg.drop(index = np.where(df_tab_inc_wb_hg>=32500)[0], inplace = True)
    df_tab_inc_wb_hg.reset_index(drop = True, inplace = True)
    
    df_tab_inc_wb_lg.drop(index = np.where(df_tab_inc_wb_lg>=32500)[0], inplace = True)
    df_tab_inc_wb_lg.reset_index(drop = True, inplace = True)
    
    ############## calculate baseline et met à nan les valeurs négatives############  
    
    threshold=30
    df_tab_inc_wb_hg=df_tab_inc_wb_hg.sub(df_tab_inc_wb_hg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
    df_tab_inc_wb_hg[df_tab_inc_wb_hg<-1]=np.nan
    #df_tab_inc_nb_hg=df_tab_inc_nb_hg.sub(df_tab_inc_nb_hg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
    #df_tab_split_hg=df_tab_split_hg.sub(df_tab_split_hg.iloc[:,0:24].mean(axis = 1), axis = 0)
    
    df_tab_inc_wb_lg=df_tab_inc_wb_lg.sub(df_tab_inc_wb_lg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
    df_tab_inc_wb_lg[df_tab_inc_wb_lg<-1]=np.nan
    
    
    ##############traitement des pics d' incandescence max
    #####et enlève les signaux négligeables, cad dont le max est <400  ou 40
    df_tab_inc_wb_hg[df_tab_inc_wb_hg.max(axis = 1)<30]=np.nan#400
    df_tab_inc_wb_lg[df_tab_inc_wb_lg.max(axis = 1)<8]=np.nan#40
    
    ##############detect peaks
    
    max_inc_3pts,max_inc_3pts_lg=get_peaks_heigh_hg_and_lg(df_tab_inc_wb_hg,df_tab_inc_wb_lg)
    
    ##########use calibration to convert peak height to mass
    convert_peak_height_to_mass(max_inc_3pts,max_inc_3pts_lg)
    
    ######Creer une colonne de flows et de temps correspondant à chaque event
    
    max_inc_3pts['flow']=[flows[i] for i in max_inc_3pts['ind']]
    max_inc_3pts['time']=[time_stamp_tot[i] for i in max_inc_3pts['ind']]
    max_inc_3pts['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in max_inc_3pts['time']]
    max_inc_3pts.reset_index(drop = True,inplace=True)
    
    max_inc_3pts_lg['flow']=[flows[i] for i in max_inc_3pts_lg['ind']]
    max_inc_3pts_lg['time']=[time_stamp_tot[i] for i in max_inc_3pts_lg['ind']]
    max_inc_3pts_lg['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in max_inc_3pts_lg['time']]
    max_inc_3pts_lg.reset_index(drop = True,inplace=True)
    
    ##cf code 111
    
    ##########use density of 1800KG/M3 to convert mass to diameter
    df_total=pd.concat([max_inc_3pts_lg,max_inc_3pts],ignore_index=True)
    df_total.sort_values(by = 'time', inplace = True)
    df_total.reset_index(drop = True,inplace=True)
    rho=1.8*10**(-6) ## in fg/nm3
    df_total['D']=df_total['mass'].apply(lambda x:((6*x)/(m.pi*rho))**(1./3.))
      ####prise en compte du facteur 1 particule sur 10 dans l'acquisition
#    del df_total['ind']
    
#    #################################################traitement par event
#    for i in range (0,len(df_total)-1):
#        df_total.loc[i,'delta_t']=(df_total.loc[i+1,'time']-df_total.loc[i,'time'])#/10
#    df_total['delta_t'][df_total['delta_t']<0]=np.nan    
#    df_total['sample_V']=df_total['flow']/60*df_total['delta_t']
#    #df_total['sample_V_flow_cstt']=median(flows_eff)/60*df_total['delta_t']
#    df_total['conc_mass']=(df_total['mass']/df_total['sample_V'])/1000
#    
    
    return df_total

###---Avec a le nombre de part total tel que n(mesure)=1/a----##
def get_df_final_lg(url1,url_hk,a=0,indiv=False):
    from glob import glob 
    ###on extrait les flows du fichier hk
    file_hk=sorted(glob(url_hk+'*.hk'))
    hk=[]
#    for i in file_hk:
    if len(file_hk)>1:
        [hk.append(pd.read_csv(i,sep='\t',header=0,usecols=[0,2,13],na_values=99999)) for i in file_hk]
        flow_data=pd.DataFrame(pd.concat(hk,axis=0))
    else : flow_data=pd.read_csv(file_hk[0],sep='\t',header=0,usecols=[0,2,13],na_values=99999)
    
    flow_data.drop(index = np.where((flow_data['Time (sec)']>=86400) | (flow_data['Time (sec)']<0 ))[0], inplace = True)
    
    ###on extrait les donnees du fichier sp2b
    data_out,time_stamp_tot,date,flag=extraction_donnees_sp2b(url1,indiv)
    
    data_out=[j for i, j in enumerate(data_out) if i not in [np.where(time_stamp_tot> flow_data['Time (sec)'].values[-1])][0][0]]
    flag=[j for i, j in enumerate(flag) if i not in [np.where(time_stamp_tot> flow_data['Time (sec)'].values[-1])][0][0]]
    time_stamp_tot=[j for i, j in enumerate(time_stamp_tot) if i not in [np.where(time_stamp_tot> flow_data['Time (sec)'].values[-1])][0][0]]
    if not flow_data['Time (sec)'].is_monotonic_increasing:
        flow_data=flow_data.iloc[:flow_data['Time (sec)'].idxmax()+1]

    ##on attribue un flow à chaque event
    
    flows=flow_data['Sample Flow LFE (vccm)'].iloc[np.digitize(time_stamp_tot,flow_data['Time (sec)'].values)]       
     
    flows.reset_index(drop=True, inplace=True)
    
    #####on regroupe dans une tab tous les évènements de chaque channel 
    
#    tab_inc_wb_hg=[data_out[i][:,1] for i in range(0,len(data_out))] # channel 1
    tab_inc_wb_lg=[data_out[i][:,5] for i in range(0,len(data_out))] # channel 5
    
    ######on transforme les tab en dataframe
#    df_tab_inc_wb_hg=pd.DataFrame(tab_inc_wb_hg)#[0:2011]
    df_tab_inc_wb_lg=pd.DataFrame(tab_inc_wb_lg)#[0:2011]

    
    ###############enlève les signaux saturés
    
    
#    df_tab_inc_wb_hg.drop(index = np.where(df_tab_inc_wb_hg>=32500)[0], inplace = True)
#    df_tab_inc_wb_hg.reset_index(drop = True, inplace = True)
    
    df_tab_inc_wb_lg.drop(index = np.where(df_tab_inc_wb_lg>=32500)[0], inplace = True)
    df_tab_inc_wb_lg.reset_index(drop = True, inplace = True)
    
    ############## calculate baseline et met à nan les valeurs négatives############  
    
    threshold=30
#    df_tab_inc_wb_hg=df_tab_inc_wb_hg.sub(df_tab_inc_wb_hg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
#    df_tab_inc_wb_hg[df_tab_inc_wb_hg<-1]=np.nan
    
    df_tab_inc_wb_lg=df_tab_inc_wb_lg.sub(df_tab_inc_wb_lg.iloc[:,0:(threshold-1)].mean(axis = 1), axis = 0)
    df_tab_inc_wb_lg[df_tab_inc_wb_lg<-1]=np.nan
    
    
    ##############traitement des pics d' incandescence max
    #####et enlève les signaux négligeables, cad dont le max est <400  ou 40
#    df_tab_inc_wb_hg[df_tab_inc_wb_hg.max(axis = 1)<30]=np.nan#400
    df_tab_inc_wb_lg[df_tab_inc_wb_lg.max(axis = 1)<8]=np.nan#40
    
    ##############detect peaks
    
    max_inc_3pts_lg=get_peaks_heigh_lg(df_tab_inc_wb_lg)
    
    ##########use calibration to convert peak height to mass
    convert_peak_height_to_mass_lg(max_inc_3pts_lg)
    
    ######Creer une colonne de flows et de temps correspondant à chaque event
    
#    max_inc_3pts['flow']=[flows[i] for i in max_inc_3pts['ind']]
#    max_inc_3pts['time']=[time_stamp_tot[i] for i in max_inc_3pts['ind']]
#    max_inc_3pts['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in max_inc_3pts['time']]
#    max_inc_3pts.reset_index(drop = True,inplace=True)
    
    max_inc_3pts_lg['flow']=[flows[i] for i in max_inc_3pts_lg['ind']]
    max_inc_3pts_lg['time']=[time_stamp_tot[i] for i in max_inc_3pts_lg['ind']]
    max_inc_3pts_lg['time']=[dt.datetime.combine(date.date(),pd.to_datetime(i,unit='s' ).time())for i in max_inc_3pts_lg['time']]
    max_inc_3pts_lg.reset_index(drop = True,inplace=True)
    
    ##cf code 111
    
    ##########use density of 1800KG/M3 to convert mass to diameter
#    df_total=pd.concat([max_inc_3pts_lg,max_inc_3pts],ignore_index=True)
#    df_total.sort_values(by = 'time', inplace = True)
#    df_total.reset_index(drop = True,inplace=True)
    df_total=max_inc_3pts_lg
    rho=1.8*10**(-6) ## in fg/nm3
    #### check ###
    #df_total.drop(df_total['mass']<=0,inplace=True)
    df_total = df_total[df_total['mass'] >= 0]
    df_total['D']=df_total['mass'].apply(lambda x:((6*x)/(m.pi*rho))**(1./3.))
      ####prise en compte du facteur 1 particule sur 10 dans l'acquisition
#    del df_total['ind']
    
#    #################################################traitement par event
#    for i in range (0,len(df_total)-1):
#        df_total.loc[i,'delta_t']=(df_total.loc[i+1,'time']-df_total.loc[i,'time'])#/10
#    df_total['delta_t'][df_total['delta_t']<0]=np.nan    
#    df_total['sample_V']=df_total['flow']/60*df_total['delta_t']
#    #df_total['sample_V_flow_cstt']=median(flows_eff)/60*df_total['delta_t']
#    df_total['conc_mass']=(df_total['mass']/df_total['sample_V'])/1000
#    
    
    return df_total



# def data_frame_final(df_inc, Bornes):#,a):
#     a_ini=[]
#     a = np.zeros(len(Bornes))
#     j=0
#     PT = np.zeros(len(Bornes))
#     print('Starting the clasification of Diameter (Dp)...')
    
#     while (j < len(Bornes)-1) :
#         i=0
#         #Z = PT[j]
#         #print('i=',i)-> #First element
#         #print(df_inc.loc[df_inc.index[i],'D'])
        
#         while i < (len(df_inc['D'])) : 
    
#                 if df_inc.loc[df_inc.index[i],'D'] > Bornes[j] and df_inc.loc[df_inc.index[i],'D'] <= Bornes[j+1] :
#                     PT[j] = PT[j] + 1
#                     #print('PT=',PT[j])
#                     i+=1
#                     print('i=',i)## <-- Size of df_total
#                     print(df_inc.loc[df_inc.index[i-1],'D'])
#                     #print(df_inc.loc[df_inc.index[i-1],'a_ini'])
                    
#                     if df_inc.loc[df_inc.index[i-1],'a_ini'] !=1:
#                         #print('a != 1')
#                         a_ini = df_inc.loc[df_inc.index[i-1],'a_ini']
#                         print('a_ini is !=',a_ini)
#                     else:
#                         #print('a = 1')
#                         a_ini = 1
#                         print('a_ini is =',a_ini)
                    
#                 else : 
#                     i+=1    
#                     print('i=',i)
#                     #print('j=',j)
#                     print(df_inc.loc[df_inc.index[i-1],'D'])
#                     #print(df_inc.loc[df_inc.index[i-1],'a_ini'])
                    
#                     if df_inc.loc[df_inc.index[i-1],'a_ini'] !=1:
#                         #print('a != 1')
#                         a_ini = df_inc.loc[df_inc.index[i-1],'a_ini']
#                         print('a_ini is !=',a_ini)
#                     else:
#                         #print('a = 1')
#                         a_ini = 1
#                         print('a_ini is =',a_ini)
                    
                
#         j += 1
#         #print('outside second while')
#         print('Size bornes_j=',j,'and Dp is:',Bornes[j])## <-- Size of Bornes (Dp beween: 90 - 275 nm)
#         print('Value of "a" is:',a_ini)
#         a[j] = a_ini
        
        
#     print('Size of "a" is: ',len(a))
#     counts=PT*a ###prise en compte du facteur 1/10
    
#     #print('i=',i)
#     #print('j=',j)
#     print('--The End--')#j=200 -> last size & i=size of df_inc
# #    somme=sum(counts)
# #    counts=counts/somme 
#     df_final = pd.DataFrame({'D':Bornes, 'N': counts})
#     return df_final 
# def data_frame_final_AVG_v1(df_inc, Bornes):
#     a = np.zeros(len(Bornes))
#     PT = np.zeros(len(Bornes))
#     print('Starting the classification of Diameter (Dp)...')

#     for j in range(len(Bornes)):
#         count_total = 0
#         a_ini = 1  # Initialize a_ini to 1 by default

#         for i in range(len(df_inc['D'])):
#             #print(i)
#             if Bornes[j] < df_inc.loc[df_inc.index[i], 'D'] <= Bornes[j + 1]:
#                 print('--Size found in range---')
#                 PT[j] += 1
#                 count_total += 1
                
            
#                 if df_inc.loc[df_inc.index[i], 'a_ini'] != 1:
#                     # print('a_ini !=1 you need to get the value in a_ini')
#                     #print('Time in i=', df_inc.loc[df_inc.index[i], 'TIME'])
#                     a_ini = df_inc.loc[df_inc.index[i], 'a_ini']
#             # else:
#             #     #print('No size found')
#             #     if df_inc.loc[df_inc.index[i], 'a_ini'] != 1:
#             #         # print('a_ini !=1 you need to get the value in a_ini')
#             #         a_ini = df_inc.loc[df_inc.index[i], 'a_ini']

#         a[j] = a_ini

#         print('Size Bornes_j =', j, 'and Dp is:', Bornes[j])
#         #print('Value of "a" is:', a_ini)

#     # print('Size of "a" is:', len(a))
#     counts = PT * a  # Taking into account the factor 1/10

#     df_final = pd.DataFrame({'D': Bornes, 'N': counts,'a':a})
#     print('--The End--')
#     return df_final