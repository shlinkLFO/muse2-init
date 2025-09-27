#!/usr/bin/env python3
"""
Least Mean Squares (LMS) Adaptive Filter Implementation
"""
import numpy as np

def lms_filter(signal, reference_noise, filter_order=32, learning_rate=0.01):
    """
    Apply a Least Mean Squares (LMS) adaptive filter.

    This function attempts to remove the reference noise from the signal.
    It's designed for single-channel (1D) signals.

    Args:
        signal (np.ndarray): The primary input signal (e.g., a single EEG channel)
                             which contains the desired signal + noise.
                             Shape: (n_samples,)
        reference_noise (np.ndarray): The noise reference signal (e.g., from BITalino).
                                      This should be correlated with the noise in the primary signal.
                                      Shape: (n_samples,)
        filter_order (int): The number of taps (coefficients) in the adaptive filter.
                            This determines the memory of the filter. A longer filter
                            can model more complex noise relationships but may be slower
                            to converge.
        learning_rate (float): The step size (mu) for updating the filter weights.
                               A smaller value leads to more stable but slower convergence.
                               A larger value can lead to faster convergence but risks
                               instability. Should be chosen carefully.

    Returns:
        np.ndarray: The filtered signal (error signal), which is the estimate of the clean signal.
        np.ndarray: The final weights of the adaptive filter.
    """
    # Ensure inputs are numpy arrays
    signal = np.asarray(signal)
    reference_noise = np.asarray(reference_noise)

    if signal.ndim != 1 or reference_noise.ndim != 1:
        raise ValueError("Inputs 'signal' and 'reference_noise' must be 1D arrays.")
    
    if len(signal) != len(reference_noise):
        raise ValueError("Input signals must have the same length.")

    n_samples = len(signal)
    
    # Initialize filter weights to zeros
    weights = np.zeros(filter_order)
    
    # Buffer for the reference noise input
    noise_buffer = np.zeros(filter_order)
    
    # Array to store the clean output signal
    clean_signal = np.zeros(n_samples)

    # --- Main LMS loop ---
    for i in range(n_samples):
        # Update the noise buffer with the most recent sample
        # This creates a "sliding window" of the noise signal
        noise_buffer = np.roll(noise_buffer, 1)
        noise_buffer[0] = reference_noise[i]
        
        # 1. Predict the noise in the primary signal
        # This is the dot product of the filter weights and the noise buffer
        predicted_noise = np.dot(weights, noise_buffer)
        
        # 2. Calculate the error signal (the "clean" output)
        # This is the primary signal minus the predicted noise
        error = signal[i] - predicted_noise
        clean_signal[i] = error
        
        # 3. Update the filter weights
        # The core of the LMS algorithm. The weights are adjusted
        # in the direction that minimizes the error.
        weights += 2 * learning_rate * error * noise_buffer

    return clean_signal, weights
