#!/usr/bin/env python3

import platform
import os
import time

def test_beep():
    """Test beep sounds on different platforms."""
    system = platform.system()
    print(f"Detected operating system: {system}")
    
    try:
        # For Windows
        if system == 'Windows':
            print("Testing Windows beep...")
            import winsound
            for freq in [500, 1000, 1500]:
                print(f"Playing {freq}Hz tone")
                winsound.Beep(freq, 300)
                time.sleep(0.5)
        
        # For Linux
        elif system == 'Linux':
            print("Testing Linux beep...")
            print("Make sure 'sox' is installed (sudo apt-get install sox)")
            for freq in [500, 1000, 1500]:
                print(f"Playing {freq}Hz tone")
                os.system(f'play -nq -t alsa synth 0.3 sine {freq}')
                time.sleep(0.5)
        
        # For macOS
        elif system == 'Darwin':
            print("Testing macOS beep...")
            print("Playing system sound")
            os.system('afplay /System/Library/Sounds/Ping.aiff')
            time.sleep(0.5)
            os.system('afplay /System/Library/Sounds/Morse.aiff')
            time.sleep(0.5)
        
        print("Sound test completed successfully!")
        
    except Exception as e:
        print(f"Error testing sound: {e}")
        print("\nPossible solutions:")
        if system == 'Windows':
            print("- Windows: No additional packages needed, should work by default")
        elif system == 'Linux':
            print("- Linux: Install sox with 'sudo apt-get install sox'")
        elif system == 'Darwin':
            print("- macOS: Should work by default with system sounds")

if __name__ == "__main__":
    test_beep()
