import os
from sklearn import metrics
import tdt
import pandas as pd
import numpy as np
import scipy.signal as scs
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# This imports the written functions from script #1
from Edited_functions import *



# 1. This function prepares the data for analysis by calling the functions to extract the EMG and stimulation data, 
# identify the stimulation pulse onsets, and return all relevant information for downstream analysis. 
# It also includes error handling to catch any issues with data loading or processing.

def prepare_data(block_path, emg_channels, amp_labels, muscle_map, threshold, distance):
    try:
        # Pull raw data from drive onto laptop's RAM
        all_emg, stim_data, _, _, emg_fs, stim_fs = extract_emg_and_stim_data(block_path, emg_channels) # The underscores are for outputs we aren't using right now
        
        # This applies the bipolar subtraction and bandpass filter to the raw EMG data 
        # and organizes it into a dictionary by muscle group. The keys of the dictionary 
        # are the muscle group names and the values are the processed EMG data for those muscle groups.
        muscle_dict = bipolar_subtraction_bandpass_filter(
            all_emg, 
            muscle_map['Biceps'], 
            muscle_map['Triceps'], 
            muscle_map['Extensor'], 
            muscle_map['Flexor'], 
            emg_fs
        )

        # Convert dict back to array for downstream analysis

        processed_emg = np.array(list(muscle_dict.values()))
        # Identify pulse indexes for the stimulation pulses
        stims_dict, onsets_index = stim_onset_times(stim_data, stim_fs, threshold, distance, amp_labels)

        return processed_emg, stim_data, stims_dict, onsets_index, emg_fs, stim_fs
    
    except Exception as e: 
        print(f"Connection failed: {e}")
        return None, None, None, None, None, None



# 1. Function to create a DataFrame for all trials, channels, and time points
def create_trial_df(processed_emg, sample_rate, stims_dict, muscle_names):
    
    pairs = []  # will hold (onset_index, amplitude_label)

    for amp, onset_list in stims_dict.items():
        for onset in onset_list:
            pairs.append((onset, amp))
    pairs.sort(key=lambda x: x[0]) # sort by onset index (time)

    onsets_ordered, amp_labels_ordered = zip(*pairs)
    
    # Define trial window in samples
    pre = int(.025 * sample_rate) # 25ms before
    post = int(.035 * sample_rate) # 35ms after
    trial_data = []

    for trial, (onset_times, amp_label) in enumerate(pairs):
        start = onset_times - pre ;  end = onset_times + post
        snippet = processed_emg[:, start:end]
        time = np.linspace(-25,35, snippet.shape[1])
    
        # Create a DataFrame for this trial, with columns for trial, channel, time, and EMG value
        for i, muscle in enumerate(muscle_names):
            trial_df = pd.DataFrame({
                'trial': trial + 1, # Trial number starts at 1
                'muscle': muscle, # muscle
                'time_ms': time, # Time relative to stim
                'emg_value': snippet[i,:], # EMG values for this channel and trial
                'amplitude': amp_label # Amplitude label for this trial
            })
            trial_data.append(trial_df)
    # Concatenate all trial DataFrames into one
    all_trials_df = pd.concat(trial_data, ignore_index=True)
    return all_trials_df

    """
    
    all_labels = [] 
    for amp in amp_labels:
        # This creates a list of amplitude labels that matches the number of onsets for each amplitude condition. 
        # For example, if there are 10 onsets for '125ua', it will add '125ua' to the all_labels list 10 times
        all_labels.extend([amp] * len(stims_dict[amp])) 

    # Define trial window in samples
    pre = int(.025 * sample_rate) # 25ms before
    post = int(.035 * sample_rate) # 35ms after
    trial_data = []
    
    # Loop through each onset and extract the corresponding EMG segment
    for trial_indx, onset_indx in enumerate(onsets_index):
        start = onset_indx - pre
        end = onset_indx + post
        
        # Check for out-of-bounds indices
        if start < 0 or end > all_emg.shape[1]:
            continue
    
        # Extract the 2D segment [all channels, time window]
        snippet = all_emg[:, start:end]
        time_ms = np.linspace(-25, 35, snippet.shape[1])

        # Get the current amplitude label for this trial
        current_amp = all_labels[trial_indx]
   
        # Create a DataFrame for this trial, with columns for trial, channel, time, and EMG value
        for muscle, emg in enumerate(processed_emg):
            trial_df = pd.DataFrame({
                'trial': trial_indx + 1, # Trial number
                'muscle': muscle, # EMG channel number
                'time_ms': time_ms, # Time relative to stim
                'emg_value': emg, # EMG values for this channel and trial
                'amplitude': current_am # Amplitude label for this trial
            })
            trial_data.append(trial_df)
     
    # Concatenate all trial DataFrames into one
    all_trials_df = pd.concat(trial_data, ignore_index=True)
    return all_trials_df
"""


# 2. Function to calculate latency of EMG signal for each channel
def get_latency(snippet): # snippet is 
    # Mean of pre-stimulus period
    baseline = snippet[snippet['time_ms'] < 0]['emg_value'] 
    # Threshold for latency detection (e.g., 3 standard deviations above baseline)
    threshold = baseline.mean() + 3 * baseline.std()

    # Search from 1.5 ms to 15 ms to skip stimulation artifact
    post_stim = snippet[(snippet['time_ms'] >= 1.5) & (snippet['time_ms'] <= 15)]
    # Find the first time point where EMG exceeds threshold
    latency_point = post_stim[post_stim['emg_value'].abs() > threshold]
    
    # check if we found a latency point, if not return NaN
    if latency_point.empty:
       return np.nan 
    
    # this returns the time in ms of the first point where the EMG exceeds the threshold, which is the latency of the response
    return latency_point['time_ms'].iloc[0]
 
    
    
# 3. Function to calculate the the AUC of the EMG response for each channel
def get_auc(snippet):
    # Define the time window for AUC calculation (1.5 ms to 15 ms)
    window = snippet[(snippet['time_ms'] >= 1.5) & (snippet['time_ms'] <= 15)]
    # Check if we actually have data in the window
    if window.empty:
        return np.nan
    # Calculate AUC using the trapezoidal rule
    return np.trapz(window['emg_value'].abs(), window['time_ms'])

# 4. Function to calculate the Root Mean Square (RMS) of the EMG response for each channel
def get_rms(snippet):
    # Define the time window for RMS calculation (1.5 ms to 15 ms)
    window = snippet[(snippet['time_ms'] >= 1.5) & (snippet['time_ms'] <= 15)]
    # check if we actually have data in the window
    if window.empty:
        return np.nan
    # Calculate RMS as the square root of the mean of the squared EMG values in the window
    return np.sqrt(np.mean(window['emg_value'] ** 2))

# 5. Function to calculate the peak-to-peak amplitude of the EMG response for each channel
def get_peak_to_peak(snippet):
    # Define the time window for peak-to-peak calculation (1.5 ms to 15 ms)
    window = snippet[(snippet['time_ms'] >= 1.5) & (snippet['time_ms'] <= 15)]
    # check if we actually have data in the window
    if window.empty:
        return np.nan
    # Calculate peak-to-peak as the difference between the maximum and minimum EMG values in the window
    return window['emg_value'].max() - window['emg_value'].min()

# 6. Function to process trial based DF to produce a summary table of 
# mean and standard error for each metric by amplitude and muscle

def get_summary_metrics(df):

    # Isolate each trial for each muscle and amplitude. 
    group = df.groupby(['amplitude', 'muscle', 'trial'])

    # Calculate metrics for each trial 
    metrics_df = group.apply(lambda x: pd.Series({
        'latency_ms': get_latency(x),
        'AUC': get_auc(x),
        'RMS': get_rms(x),
        'peak_to_peak': get_peak_to_peak(x)
    }), include_groups=False).reset_index() # This resets the index so that 'amplitude', 'channel', and 'trial' are columns in the new DataFrame  

    # Find max mean RMS/AUC for each muscle and normalize to that
    # 1. Calculate the mean per muscle/amp combination
    mean_metrics = metrics_df.groupby(['muscle', 'amplitude'])[['RMS','AUC']].mean()

    # 2. Extract the absolute maximum mean value for each muscle
    max_rms_lookup = mean_metrics.groupby('muscle')['RMS'].max()
    max_auc_lookup = mean_metrics.groupby('muscle')['AUC'].max()

    # 3. Use .map() to normalize every trial by its specific muscle's max-mean
    metrics_df['RMS_norm'] = metrics_df['RMS'] / metrics_df['muscle'].map(max_rms_lookup).replace(0, np.nan)
    metrics_df['AUC_norm'] = metrics_df['AUC'] / metrics_df['muscle'].map(max_auc_lookup).replace(0, np.nan)

    # Group the metrics by amplitude and muscle, then calculate the mean and standard error for each metric
    summary_df = metrics_df.groupby(['amplitude', 'muscle']).agg({
        'latency_ms': ['mean', 'sem'],
        'AUC_norm': ['mean', 'sem'],
        'RMS_norm': ['mean', 'sem'],
        'peak_to_peak': ['mean', 'sem']
    }).reset_index()

    # This removes 'ua', converts to integer, and sorts the table
    summary_df['amp_numeric'] = summary_df['amplitude'].str.replace('ua', '').astype(int)
    summary_df = summary_df.sort_values(['muscle', 'amp_numeric']).reset_index(drop=True)

    return summary_df


# 7. Function to plot the summary metrics by amplitude for each muscle, and saves the plots to a specified folder
def plot_summary(df, animal_id, folder_path):
    
    save_path = Path(folder_path) / animal_id
    save_path.mkdir(parents=True, exist_ok=True)

    metrics = ['AUC_norm', 'RMS_norm']
    # Define a consistent color palette for the 4 muscles
    muscle_palette = sns.color_palette("tab10", n_colors=4)
    muscles = df['muscle'].unique()

    # Create a separate plot for each metric
    for metric in metrics:
        plt.figure(figsize=(12, 6))
        
        sns.lineplot(data=df, x='amp_numeric', y=(metric, 'mean'),
                      hue='muscle', marker='o', palette=muscle_palette, err_style=None)

        # Add error bars for standard error of the mean
        for i, muscle in enumerate(muscles):
            muscle_data = df[df['muscle'] == muscle]
            current_color = muscle_palette[i % len(muscle_palette)]

            plt.errorbar(muscle_data['amp_numeric'], muscle_data[(metric, 'mean')], 
                         yerr=muscle_data[(metric, 'sem')], fmt='none',color=current_color, capsize=5, elinewidth=1, alpha=0.7)
        
        plt.title(f'{metric} by Amplitude for Animal {animal_id}')
        plt.xlabel('Stimulation Amplitude (ua)')
        plt.ylabel(metric.replace('_', ' ').title())
        plt.legend(title='Muscle')
        plt.grid(True, alpha=0.3)
        """
        # Save the plot to the specified folder
        file_name = f'{animal_id}_{metric}.png'
        plt.savefig(save_path / file_name, dpi=300, bbox_inches='tight') 
        """
        plt.show()
        plt.close()
    print(f"Plots saved to {save_path}")

