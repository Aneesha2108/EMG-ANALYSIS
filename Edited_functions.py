
"""
This script contains all the functions for processing, filtering, and producing the EMG and stimulation traces.

The file "spinal_motor_evoked_potentials_processing" will import the four functions in this file.

If you need to change how something is calculated or filtered you will edit the code in this file.


"""


# Importing the required libraries
import tdt
import numpy as np
import scipy.signal as scs
import pandas as pd




# This function extracts all of the EMG channels, stimulation channel, sampling rates for 
# the EMGs and stimulation channel (should be the same), and time stamps for both recordings (should also be the same)
def extract_emg_and_stim_data(block_path, emg_channels):
    
    # Reading in the TDT data
    data = tdt.read_block(block_path, channel=emg_channels)

    # Length of EMG and stimulation recordings
    sample_num_emg = len(data.streams.rawD.data[0])
    sample_num_stim = len(data.streams.Stim.data) 

    if sample_num_emg != sample_num_stim:
        print("Warning: EMG and stim sample counts differ")

    # Extracting the needed EMG channels
    emg_data = data.streams.rawD.data # Contains all the EMG channels in use
    emg_sampling_rate = data.streams.rawD.fs
    emg_time_stamps = np.arange(sample_num_emg) / emg_sampling_rate # Creating time stamps, not currently being used but good to grab just in case
    
    # Extracting the single stimulation channel
    stim_data = data.streams.Stim.data # Contains the single stimulation channel in use
    stim_sampling_rate = data.streams.Stim.fs
    stim_time_stamps = np.arange(sample_num_stim) / stim_sampling_rate # Creating time stamps, used only for a quick plot check

    return emg_data, stim_data, emg_time_stamps, stim_time_stamps, emg_sampling_rate, stim_sampling_rate


# This function extracts all the stimulation pulses in the stimulation channel.
# This function will return all stimulation pulses in order that they appear
# Also returns a dictionary where the stimulation pulses are assigned to their corresponding stimulation label
def stim_onset_times(stim_data, sample_rate, thres, time_betw_pts, stim_labels):
    
    dist = time_betw_pts*sample_rate # The minimal interval that must exist between stimulation pulses

    # When are using biphasic pulses with the cathode (negative) phase leading.
    # Therefore, to find stimulation onset we need to find these negative peaks that first appear

    neg_peaks, _ = scs.find_peaks((stim_data*-1), prominence=thres, distance=dist) # All peaks in the order in which they appear
    
    stims_onset = {} # Creating empty dictionary to populate with stimulation amplitude pulses and their indexes
    
    if len(neg_peaks) % len(stim_labels) != 0:
        print("Warning: incomplete stimulation cycle detected.")

    for i in range(len(stim_labels)):    
        stims_onset[stim_labels[i]] = neg_peaks[i::len(stim_labels)] # Populating the stim dictionary with stimulation amplitude labels and their respective pulses
        
    return stims_onset, neg_peaks




# This function first performs bipolar subtraction for each muscle
# Each muscle is then bandpass filtered using a 4th order Butterworth 30-1000 Hz filter
def bipolar_subtraction_bandpass_filter(emgs, bi_ms, tri_ms, w_ext_ms, w_flex_ms,
                                        sample_rate):
    
    # creating the bandpass filter
    HP_freq = 30/(sample_rate/2) # high pass frequency
    LP_freq = 1000/(sample_rate/2) # lower pass frequency
    b, a = scs.butter(4, [HP_freq, LP_freq], btype='bandpass') #coefs for the filter

    muscles = {} # Creating empty dictionary to populate with filtered muscles

    # Bipolar subtraction and creation of single channel for each raw EMG (rEMG)
    rEMG_biceps = emgs[bi_ms[1]] - emgs[bi_ms[0]]
    rEMG_triceps = emgs[tri_ms[1]] - emgs[tri_ms[0]]
    rEMG_we = emgs[w_ext_ms[1]] - emgs[w_ext_ms[0]]
    rEMG_wf = emgs[w_flex_ms[1]] - emgs[w_flex_ms[0]]
    

    # Bandpass filtering each muscle
    fiEMG_wf = scs.filtfilt(b, a, rEMG_wf)
    fiEMG_we = scs.filtfilt(b, a, rEMG_we)
    fiEMG_biceps = scs.filtfilt(b, a, rEMG_biceps)
    fiEMG_triceps = scs.filtfilt(b, a, rEMG_triceps)

    # Creating a key-value pair for the muscles dictionary
    muscles['Biceps'] = fiEMG_biceps
    muscles ['Triceps'] = fiEMG_triceps
    muscles['Flexors'] = fiEMG_wf
    muscles['Extensor'] = fiEMG_we 


    return muscles # Returning the filtered muscles


