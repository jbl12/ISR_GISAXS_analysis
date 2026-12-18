# -*- coding: utf-8 -*-
"""
Last modified date 09/2024

@author: Benli


Can be used to do:
load ion flux vs t from the given numpy array
the numpy array was generated through an Arduino DAQ which collects current vs t from a Keithley 485 picoammeter
filter the signal to denoise

v0: 
preliminary implementation of the functions
"""


import numpy as np
import matplotlib.pyplot as plt
# from tqdm import tqdm
from scipy import optimize #for curve fitting
import scipy as sp
from scipy.optimize import least_squares
from scipy.signal import lfilter #for IIR filter
# from scipy.signal import savgol_filter #for Savitzky-Golay filter
from scipy.signal import savgol_filter as sg1 #for Savitzky-Golay filter
import pandas as pd

def load_and_plot_current_vs_t(fp_DAQ, label_name_post, subtitle = True):
    """
    simple code to load the npy from picoammeter and plot the raw data
    """
    
    post_picoamp_data = np.load(fp_DAQ + label_name_post + '.npy')
    print(post_picoamp_data)
    
    # ##Plot raw
    fig = plt.figure(figsize=(14,2))
    ax = fig.add_subplot(111)
    ax.plot(post_picoamp_data, label=label_name_post)

    plt.legend(loc='upper left')
    
    if subtitle:
        plt.title('raw data')
    
    plt.show()
    return(post_picoamp_data)

def taking_out_bad_frames(fp_DAQ, label_name_post, post_picoamp_data, bit, volts, threshold_high = 8000, subtitle = True, save = False):
    """
    A high threshold value will be assigned, any data point has the value greater than the high threshold will be taken out from the dataset
    raw digital data will be converted to the corresponding physical unit, based on thr Arduino's ADC resolution
    # Define ADC resolution and picoammeter range:
    bit = 1023 ## for 10-bit ADC resolution (Arduino UNO R3)
    bit = 16383 ## for 14-bit ADC resolution (Arduino UNO R4 maximum res.)
    volts = 5 ## analog conversion factor [unit: volts] stands for microAmp for the 0 to 2 microAmp range
    volts = 50 ## analog conversion factor [unit: volts] stands for microAmp for the 0 to 20 microAmp range
    """    
    
    # ##Picking out the bad frames
    df = pd.DataFrame(post_picoamp_data)

    for frame_id in range(df.size):
        if df.at[frame_id,0] > threshold_high:
            df = df.drop(frame_id)
            
    post_analog = df / bit * volts # in the unit of Volts
    
    fp = fp_DAQ + label_name_post + '_outliers_removed.png'
   
    # ##Plot analog
    fig = plt.figure(figsize=(14,2))
    ax = fig.add_subplot(111)
    ax.plot(post_analog, label=label_name_post)

    # plt.legend(loc='upper left')
    plt.legend(loc='best')

    ax.set_ylabel(r'Ion Current [$\mu$A]')
    ax.set_xlabel(r'Time [s]')
    
    if subtitle:
        plt.title('outliers removed')

    if save:
        plt.savefig(fp,bbox_inches='tight',transparent=True)

    plt.show()
    
    return(post_analog)

def SGfilter_DAQ(fp_DAQ, label_name_post, post_analog, window_length = 20, polyorder = 1, subtitle = True, save_plot = False, save_data = False):
    """
    Applying Savitzky-Golay filter to the data
    window_length and polyorder are for the SG filter
    """     
    
    columns = list(post_analog.columns)
    post_analog_filtered_savgol = sg1(post_analog[columns[0]], 20, 1)

    fp = fp_DAQ + label_name_post + '_savgol.png'
    
    # ##Plot analog
    fig = plt.figure(figsize=(14,2))
    ax = fig.add_subplot(111)
    ax.plot(post_analog_filtered_savgol, label=label_name_post)

    # plt.legend(loc='upper left')
    plt.legend(loc='best')

    ax.set_ylabel(r'Ion Current [$\mu$A]')
    ax.set_xlabel(r'Time [s]')

    if subtitle:
        plt.title('Savitzky-Golay filtered')

    if save_plot:
        plt.savefig(fp,bbox_inches='tight',transparent=True)

    plt.show()
    
    # ##Save savgol filtered data
    if save_data:
        np.save(fp_DAQ + label_name_post + '_savgol_filtered', post_analog_filtered_savgol)
    return(post_analog_filtered_savgol)