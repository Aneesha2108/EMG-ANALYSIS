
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

    # Extracting the needed EMG channels
    emg_data = data.streams.rawD.data # Contains all the EMG channels in use
    emg_sampling_rate = data.streams.rawD.fs
    emg_time_stamps = np.linspace(1,sample_num_emg, sample_num_emg) / emg_sampling_rate # Creating time stamps, not currently being used but good to grab just in case
    
    # Extracting the single stimulation channel
    stim_data = data.streams.Stim.data # Contains the single stimulation channel in use
    stim_sampling_rate = data.streams.Stim.fs
    stim_time_stamps = np.linspace(1, sample_num_stim, sample_num_stim) / stim_sampling_rate # Creating time stamps, used only for a quick plot check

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
    muscles['biceps'] = fiEMG_biceps
    muscles ['triceps'] = fiEMG_triceps
    muscles['wrist extensors'] = fiEMG_we
    muscles['wrist flexors'] = fiEMG_wf


    return muscles # Returning the filtered muscles




# This function creates evoked EMG traces, for a single muscle, that are 60 ms in length
# 25 ms before stimulation onset to 35 ms after stimulation onset
# The same processing is done for each stimulation trace
# The output are two dictionaries, one EMG and one stim, where the evoked traces are the values and the stimulation amplitude labels are the keys 
def evoked_traces(stim_onset_times, sample_rate, emgs, stim_labels, stim_data):
    
    emg_traces = {} # Creating empty dictionary to populate with muscle traces
    
    stim_traces = {} # Creating empty dictionary to populate with stimulation traces
    
    start_index = int(0.025 * sample_rate) # starting 25 ms before stimuation onset
    stop_index = int(0.035 * sample_rate)   # ending 35 ms after stimulation onset
    
    
    for label in range(len(stim_labels)): # Looping through all user defined stimulation amplitude labels
        
        emg_trace_values = [] # Temporarily holding the EMG traces for a given stimulation amplitude pulse
        
        stim_trace_values = [] # Temporarily holding the stimulation traces for a given stimulation amplitude pulse
        
        
        stim_indexes = stim_onset_times[stim_labels[label]] # Getting all the indexes for a given stimulation amplitude pulse 
        
        for i in range(len(stim_indexes)): # Looping through all stimulation indexes for a given stimulation amplitude pulse
            
            start_of_trace = stim_indexes[i] - start_index
            end_of_trace = stim_indexes[i] + stop_index

            single_emg_trace = (emgs[start_of_trace:end_of_trace])
            
            single_stim_trace = (stim_data[start_of_trace:end_of_trace])
            
            emg_trace_values.append(single_emg_trace)
            
            stim_trace_values.append(single_stim_trace)
            
        emg_traces[stim_labels[label]] = emg_trace_values
        
        stim_traces[stim_labels[label]] = stim_trace_values
        
    return emg_traces, stim_traces