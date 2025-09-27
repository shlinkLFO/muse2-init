#!/usr/bin/env python3
"""
Muse2 LSL Stream Diagnostics Tool
This script helps diagnose issues with Muse2 LSL streaming setup
"""

import time
import sys
from pylsl import resolve_streams, resolve_byprop, StreamInlet
import numpy as np

def check_lsl_streams():
    """Check what LSL streams are available on the network"""
    print("=" * 60)
    print("STEP 1: Checking for LSL streams on network...")
    print("=" * 60)
    
    # Check all streams
    streams = resolve_streams(wait_time=5.0)
    
    if not streams:
        print("❌ NO LSL STREAMS FOUND!")
        print("\nPossible issues:")
        print("1. Muse streaming software not running")
        print("2. Muse not connected to streaming software")
        print("3. Firewall blocking LSL traffic")
        print("4. Wrong network interface")
        return False
    
    print(f"✅ Found {len(streams)} LSL stream(s):")
    
    for i, stream in enumerate(streams):
        print(f"\n--- Stream {i+1} ---")
        print(f"Name: {stream.name()}")
        print(f"Type: {stream.type()}")
        print(f"Channel Count: {stream.channel_count()}")
        print(f"Sampling Rate: {stream.nominal_srate()} Hz")
        print(f"Format: {stream.channel_format()}")
        print(f"Source ID: {stream.source_id()}")
        print(f"Hostname: {stream.hostname()}")
        
    return True

def test_stream_data():
    """Test if streams are actually sending data"""
    print("\n" + "=" * 60)
    print("STEP 2: Testing data flow from each stream...")
    print("=" * 60)
    
    expected_streams = ['EEG', 'PPG', 'ACC', 'GYRO']
    working_streams = []
    
    for stream_type in expected_streams:
        print(f"\n🔍 Testing {stream_type} stream...")
        
        try:
            # Try to find the stream
            found = resolve_byprop('type', stream_type, timeout=2)
            
            if not found:
                print(f"❌ {stream_type} stream not found")
                continue
                
            # Create inlet
            inlet = StreamInlet(found[0], max_chunklen=1)
            srate = inlet.info().nominal_srate()
            print(f"✅ Connected to {stream_type} stream ({srate} Hz)")
            
            # Test data reception
            print(f"⏳ Testing data reception for 5 seconds...")
            
            sample_count = 0
            start_time = time.time()
            test_duration = 5.0
            
            while time.time() - start_time < test_duration:
                samples, timestamps = inlet.pull_chunk(timeout=0.1, max_samples=32)
                if samples:
                    sample_count += len(samples)
                    
                # Print progress every second
                elapsed = time.time() - start_time
                if int(elapsed) != int(elapsed - 0.1):  # Rough every-second check
                    expected_samples = int(elapsed * srate)
                    print(f"   {elapsed:.1f}s: {sample_count} samples (expected ~{expected_samples})")
            
            if sample_count > 0:
                expected_total = int(test_duration * srate)
                efficiency = (sample_count / expected_total) * 100
                print(f"✅ {stream_type}: {sample_count} samples received ({efficiency:.1f}% of expected)")
                working_streams.append(stream_type)
                
                # Show sample data
                if samples:  # Show last chunk received
                    print(f"   Sample data shape: {np.array(samples).shape}")
                    print(f"   Last sample: {samples[-1][:3]}...")  # First 3 values
            else:
                print(f"❌ {stream_type}: NO DATA RECEIVED")
                
        except Exception as e:
            print(f"❌ Error testing {stream_type}: {e}")
            
        finally:
            try:
                inlet.close_stream()
            except:
                pass
    
    return working_streams

def check_muse_connection():
    """Check if Muse device is properly connected"""
    print("\n" + "=" * 60)
    print("STEP 3: Muse Connection Checklist")
    print("=" * 60)
    
    print("Please verify the following:")
    print("1. 🔋 Muse2 device is charged and powered on")
    print("2. 📶 Muse2 is paired with your computer via Bluetooth")
    print("3. 💻 Muse streaming software is running (Muse Direct, Lab Recorder, etc.)")
    print("4. ▶️  Data streaming is started in the streaming software")
    print("5. 🔗 LSL output is enabled in the streaming software")
    
def diagnose_common_issues():
    """Provide diagnostics for common issues"""
    print("\n" + "=" * 60)
    print("COMMON ISSUES & SOLUTIONS")
    print("=" * 60)
    
    print("\n🔧 If NO streams found:")
    print("   • Check if Muse Direct or LabRecorder is running")
    print("   • Verify Muse2 is connected in the streaming software")
    print("   • Try restarting the streaming software")
    print("   • Check Windows/Linux firewall settings for LSL")
    
    print("\n🔧 If streams found but NO DATA:")
    print("   • Click 'Start' or 'Stream' in your streaming software")
    print("   • Check Muse2 battery level")
    print("   • Ensure Muse2 sensors are making contact (for EEG)")
    print("   • Try disconnecting and reconnecting Muse2")
    
    print("\n🔧 If intermittent data:")
    print("   • Check Bluetooth connection stability")
    print("   • Move closer to computer to improve signal")
    print("   • Close other Bluetooth devices")
    print("   • Restart Muse2 device")

def main():
    print("🧠 MUSE2 LSL STREAMING DIAGNOSTICS")
    print("This tool will help identify why your Muse2 isn't streaming data")
    print("\nMake sure your Muse2 is connected and streaming software is running!")
    
    print("\nStarting diagnostics automatically...")
    
    # Step 1: Check for streams
    streams_found = check_lsl_streams()
    
    if streams_found:
        # Step 2: Test data flow
        working_streams = test_stream_data()
        
        print(f"\n📊 SUMMARY:")
        print(f"Streams found: {streams_found}")
        print(f"Working streams: {len(working_streams)}")
        
        if working_streams:
            print(f"✅ Working: {', '.join(working_streams)}")
        else:
            print("❌ No streams are sending data!")
    
    # Step 3: Connection checklist
    check_muse_connection()
    
    # Step 4: Common issues
    diagnose_common_issues()
    
    print("\n" + "=" * 60)
    print("💡 NEXT STEPS:")
    if not streams_found:
        print("1. Fix stream discovery issues first")
        print("2. Check your Muse streaming software setup")
    else:
        print("1. Ensure data streaming is started in your software")  
        print("2. Check Muse2 physical connection and battery")
        print("3. Run this diagnostic again to verify fixes")
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDiagnostics interrupted by user.")
    except Exception as e:
        print(f"\nError running diagnostics: {e}")
