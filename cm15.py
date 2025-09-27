import muselsl
import time

# Use the direct MAC address like the original working version
MUSE_MAC = "00:55:DA:B6:23:2B"

print("--- Starting Muse LSL stream (direct MAC, bleak backend) ---")
print(f"Connecting to Muse at {MUSE_MAC} using bleak backend...")

try:
    # Stream EEG, PPG, accelerometer, and gyroscope using direct MAC address
    muselsl.stream(
        MUSE_MAC,
        ppg_enabled=True,
        acc_enabled=True,
        gyro_enabled=True,
        backend='bleak'
    )

    print("\n--- STREAMING ---")
    print("All data streams (EEG, PPG, ACC, GYRO) should now be active.")
    print("Run diag.py in a separate terminal to verify.")
    print("Press Ctrl+C to stop.")
    
    # Keep the script running while data is being streamed in the background.
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStream stopped by user.")
except Exception as e:
    print(f"\nERROR: {e}")
finally:
    print("Script finished.")