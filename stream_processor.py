#!/usr/bin/env python3
"""
Muse2 LSL Stream Processor

This script connects to Muse2 LSL streams, synchronizes them, extracts features,
and saves the data in a format suitable for machine learning with TensorFlow.
"""

import time
import numpy as np
from pylsl import resolve_byprop, StreamInlet
from scipy.signal import welch
from scipy.interpolate import interp1d
import os

# --- Configuration ---
STREAM_TYPES = ['EEG', 'PPG', 'ACC', 'GYRO']
SAMPLE_RATE_TARGET = 256  # Target sample rate (matches EEG)
WINDOW_SIZE_S = 5  # Size of the processing window in seconds
WINDOW_STRIDE_S = 1 # Seconds to slide the window forward
EPOCH_SAMPLES = int(WINDOW_SIZE_S * SAMPLE_RATE_TARGET)
OUTPUT_DIR = "tensorflow_data"
FILENAME_TEMPLATE = "muse_data_{timestamp}.npz"

# EEG band definitions
EEG_BANDS = {
    'Delta': (1, 4),
    'Theta': (4, 8),
    'Alpha': (8, 12),
    'Beta': (12, 30),
    'Gamma': (30, 100)
}

def connect_to_streams():
    """Connect to all required LSL streams."""
    inlets = {}
    print("Looking for LSL streams...")
    for stream_type in STREAM_TYPES:
        print(f"Resolving {stream_type} stream...")
        streams = resolve_byprop('type', stream_type, timeout=5)
        if streams:
            inlets[stream_type] = StreamInlet(streams[0])
            print(f"✅ Connected to {stream_type} stream.")
        else:
            print(f"❌ Could not find {stream_type} stream. Exiting.")
            return None
    return inlets

def get_band_power(eeg_data, fs):
    """Calculate band power for EEG data."""
    nperseg = min(len(eeg_data), 256)
    freqs, psd = welch(eeg_data, fs, nperseg=nperseg)
    
    band_powers = {}
    for band, (low, high) in EEG_BANDS.items():
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        band_powers[band] = np.mean(psd[idx_band])
        
    return band_powers

def process_and_save_window(data_buffer, last_timestamp):
    """Process a window of data and save it."""
    print(f"\nProcessing window ending at {last_timestamp:.2f}...")

    # Reference timestamps from EEG
    eeg_ts = np.array(data_buffer['EEG']['timestamps'])
    eeg_samples = np.array(data_buffer['EEG']['samples'])

    # Create interpolation functions for other streams
    interpolators = {}
    for stream_type in ['PPG', 'ACC', 'GYRO']:
        if data_buffer[stream_type]['samples']:
            ts = np.array(data_buffer[stream_type]['timestamps'])
            samples = np.array(data_buffer[stream_type]['samples'])
            # Use 'slinear' for linear, 'nearest' for no interpolation, etc.
            interpolators[stream_type] = interp1d(
                ts, samples, axis=0, kind='slinear', 
                bounds_error=False, fill_value='extrapolate'
            )

    # Upsample other streams to EEG's timestamps
    upsampled_data = {}
    for stream_type, interp_func in interpolators.items():
        upsampled_data[stream_type] = interp_func(eeg_ts)

    # --- Feature Extraction ---
    # EEG Band Powers (for each channel)
    eeg_band_powers = []
    for i in range(eeg_samples.shape[1]):
        channel_powers = get_band_power(eeg_samples[:, i], SAMPLE_RATE_TARGET)
        eeg_band_powers.append(channel_powers)

    # For now, we will save the raw upsampled data for other streams.
    # You can add more feature extraction here (e.g., PPG heart rate).

    # --- Saving Data ---
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    output_filename = FILENAME_TEMPLATE.format(timestamp=int(time.time()))
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    # Prepare data for saving
    save_dict = {
        'eeg_raw': eeg_samples,
        'eeg_band_powers': eeg_band_powers,
        'ppg_upsampled': upsampled_data.get('PPG'),
        'acc_upsampled': upsampled_data.get('ACC'),
        'gyro_upsampled': upsampled_data.get('GYRO'),
        'timestamps': eeg_ts
    }
    
    np.savez(output_path, **save_dict)
    print(f"✅ Window saved to {output_path}")

def main():
    """Main data collection and processing loop."""
    inlets = connect_to_streams()
    if not inlets:
        return

    # Data buffer to hold samples for a window
    data_buffer = {st: {'samples': [], 'timestamps': []} for st in STREAM_TYPES}
    
    last_save_time = time.time()

    try:
        print("\n--- Starting data collection ---")
        while True:
            # Pull data from all streams
            for stream_type, inlet in inlets.items():
                samples, timestamps = inlet.pull_chunk()
                if timestamps:
                    data_buffer[stream_type]['samples'].extend(samples)
                    data_buffer[stream_type]['timestamps'].extend(timestamps)

            # Check if we have enough data to process a window
            current_time = time.time()
            if current_time - last_save_time >= WINDOW_STRIDE_S:
                
                # We need enough EEG data to form a window
                if len(data_buffer['EEG']['timestamps']) >= EPOCH_SAMPLES:
                    
                    # Trim buffer to the window size
                    for st in STREAM_TYPES:
                        # Find the samples that fall within the EEG window time range
                        eeg_start_time = data_buffer['EEG']['timestamps'][-EPOCH_SAMPLES]
                        eeg_end_time = data_buffer['EEG']['timestamps'][-1]

                        ts_np = np.array(data_buffer[st]['timestamps'])
                        samples_np = np.array(data_buffer[st]['samples'])
                        
                        indices = np.where((ts_np >= eeg_start_time) & (ts_np <= eeg_end_time))
                        
                        windowed_buffer = {
                            'timestamps': ts_np[indices].tolist(),
                            'samples': samples_np[indices].tolist()
                        }
                    
                    process_and_save_window(data_buffer, data_buffer['EEG']['timestamps'][-1])

                    # --- Slide the window ---
                    # Clear buffer up to the stride point
                    for st in STREAM_TYPES:
                        stride_samples = int(WINDOW_STRIDE_S * inlet.info().nominal_srate())
                        if len(data_buffer[st]['samples']) > stride_samples:
                             del data_buffer[st]['samples'][:-stride_samples]
                             del data_buffer[st]['timestamps'][:-stride_samples]


                    last_save_time = current_time

            time.sleep(0.01) # Small sleep to prevent busy-waiting

    except KeyboardInterrupt:
        print("\n--- Data collection stopped by user ---")
    finally:
        for inlet in inlets.values():
            inlet.close_stream()
        print("Streams closed.")

if __name__ == "__main__":
    main()
