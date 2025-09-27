#!/usr/bin/env python3
"""
Synchronous Data Recorder for Muse 2 and BITalino

This script connects to LSL streams from Muse 2 and a BITalino device,
synchronizes them to a common clock, and saves the data to a CSV file.
"""
import os
import csv
import time
import numpy as np
from pylsl import resolve_byprop, StreamInlet
from scipy.interpolate import interp1d
from scipy.signal import resample

# --- Configuration ---
# Stream names/types to connect to.
# !! IMPORTANT: Change 'BITalino' to the actual stream name when you know it.
MUSE_STREAMS = {'EEG': 256, 'PPG': 64, 'ACC': 52, 'GYRO': 52}
BITALINO_STREAM_NAME = 'BITalino' # <-- CHANGE THIS
BITALINO_SAMPLE_RATE = 1000

# The master clock will be the Muse EEG stream
MASTER_STREAM = 'EEG'
MASTER_SAMPLE_RATE = MUSE_STREAMS[MASTER_STREAM]

# Recording settings
RECORD_DURATION_S = 60  # Set to a specific duration, or None to run until Ctrl+C
OUTPUT_DIR = "recorded_data"
FILENAME_TEMPLATE = "recording_{timestamp}.csv"

def connect_to_streams():
    """Connect to all required LSL streams."""
    inlets = {}
    print("--- Looking for LSL streams ---")

    # Connect to Muse streams
    for name, rate in MUSE_STREAMS.items():
        print(f"Resolving {name} stream...")
        streams = resolve_byprop('type', name, timeout=2)
        if streams:
            inlets[name] = StreamInlet(streams[0])
            print(f"✅ Connected to {name} stream.")
        else:
            print(f"⚠️  {name} stream not found. Continuing without it.")

    # Connect to BITalino stream
    print(f"Resolving {BITALINO_STREAM_NAME} stream...")
    bitalino_streams = resolve_byprop('name', BITALINO_STREAM_NAME, timeout=5)
    if bitalino_streams:
        inlets[BITALINO_STREAM_NAME] = StreamInlet(bitalino_streams[0])
        print(f"✅ Connected to {BITALINO_STREAM_NAME} stream.")
    else:
        print(f"❌ Could not find {BITALINO_STREAM_NAME} stream. Please check the name.")
        # We will proceed for now, but the output file will lack this data.
        # return None # Uncomment this to make BITalino mandatory
    
    return inlets

def create_output_file():
    """Create the output CSV file and write the header."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    filename = FILENAME_TEMPLATE.format(timestamp=int(time.time()))
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Define the header based on expected channels
    header = ['timestamp']
    header += [f'EEG_{i+1}' for i in range(5)] # 5 EEG channels
    header += [f'PPG_{i+1}' for i in range(3)] # 3 PPG channels
    header += [f'ACC_{i+1}' for i in range(3)] # 3 ACC channels
    header += [f'GYRO_{i+1}' for i in range(3)] # 3 GYRO channels
    # Assuming 1 channel for BITalino EEG noise reference
    header += [f'{BITALINO_STREAM_NAME}_1'] 

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
    
    print(f"✅ Recording to: {filepath}")
    return filepath

def main():
    inlets = connect_to_streams()
    if not inlets:
        return

    output_filepath = create_output_file()

    # Buffers for incoming data
    data_buffers = {name: {'timestamps': [], 'samples': []} for name in list(MUSE_STREAMS.keys()) + [BITALINO_STREAM_NAME]}

    print("\n--- Starting data collection ---")
    print(f"Recording for {RECORD_DURATION_S} seconds. Press Ctrl+C to stop early.")
    
    start_time = time.time()
    last_processed_timestamp = start_time

    try:
        with open(output_filepath, 'a', newline='') as f:
            writer = csv.writer(f)

            while True:
                # Check for exit conditions
                elapsed_time = time.time() - start_time
                if RECORD_DURATION_S and elapsed_time >= RECORD_DURATION_S:
                    break

                # Pull data from all available streams
                for name, inlet in inlets.items():
                    samples, timestamps = inlet.pull_chunk()
                    if timestamps:
                        data_buffers[name]['timestamps'].extend(timestamps)
                        data_buffers[name]['samples'].extend(samples)
                
                # We process data in 1-second intervals to keep memory usage low
                if time.time() - last_processed_timestamp < 1.0:
                    time.sleep(0.01)
                    continue
                
                print(f"\rRecording... {int(elapsed_time)}s / {RECORD_DURATION_S or '∞'}s", end="")

                # Ensure we have master clock data to process
                if not data_buffers[MASTER_STREAM]['timestamps']:
                    last_processed_timestamp = time.time()
                    continue
                
                # --- Synchronization and Resampling ---
                master_ts = np.array(data_buffers[MASTER_STREAM]['timestamps'])
                master_samples = np.array(data_buffers[MASTER_STREAM]['samples'])
                
                # Process up to the latest full second of master data
                process_until_ts = master_ts[-1]
                
                # Create the new, uniform timestamps for this interval
                uniform_ts = np.arange(master_ts[0], process_until_ts, 1.0/MASTER_SAMPLE_RATE)
                
                if not len(uniform_ts):
                    continue

                all_resampled_data = {'timestamp': uniform_ts}

                # Resample all other streams to the master clock
                for name, inlet in inlets.items():
                    if name == MASTER_STREAM:
                        # Use interpolation for the master stream to fit the uniform grid
                        interp_func = interp1d(master_ts, master_samples, axis=0, bounds_error=False, fill_value='extrapolate')
                        all_resampled_data[name] = interp_func(uniform_ts)
                    elif data_buffers[name]['timestamps']:
                        ts = np.array(data_buffers[name]['timestamps'])
                        samples = np.array(data_buffers[name]['samples'])
                        
                        if MUSE_STREAMS.get(name): # It's a Muse stream to be upsampled
                            interp_func = interp1d(ts, samples, axis=0, bounds_error=False, fill_value='extrapolate')
                            all_resampled_data[name] = interp_func(uniform_ts)
                        elif name == BITALINO_STREAM_NAME: # It's BITalino data to be downsampled
                            # Resample to match the number of uniform timestamps
                            num_samples_out = len(uniform_ts)
                            resampled, _ = resample(samples, num=num_samples_out, t=ts)
                            all_resampled_data[name] = resampled

                # --- Write to CSV ---
                num_rows = len(uniform_ts)
                for i in range(num_rows):
                    row = [uniform_ts[i]]
                    # This order must match the header
                    for name in ['EEG', 'PPG', 'ACC', 'GYRO', BITALINO_STREAM_NAME]:
                        if name in all_resampled_data and i < len(all_resampled_data[name]):
                            # Ensure data is a list/1D array before extending
                            sample_data = all_resampled_data[name][i]
                            if hasattr(sample_data, '__iter__'):
                                row.extend(sample_data)
                            else:
                                row.append(sample_data)
                        else:
                            # Fill with NaNs if data is missing for a stream
                            num_chans = 5 if name=='EEG' else 3 if name in ['PPG','ACC','GYRO'] else 1
                            row.extend([np.nan] * num_chans)
                    writer.writerow(row)
                
                # --- Clear processed data from buffers ---
                for name in data_buffers:
                    ts_arr = np.array(data_buffers[name]['timestamps'])
                    keep_indices = ts_arr > process_until_ts
                    data_buffers[name]['timestamps'] = np.array(data_buffers[name]['timestamps'])[keep_indices].tolist()
                    data_buffers[name]['samples'] = np.array(data_buffers[name]['samples'])[keep_indices].tolist()
                
                last_processed_timestamp = time.time()


    except KeyboardInterrupt:
        print("\n--- Recording stopped by user ---")
    finally:
        for inlet in inlets.values():
            inlet.close_stream()
        print("Streams closed. Recording saved.")

if __name__ == "__main__":
    main()
