import cv2
import os
import numpy as np
import time
import argparse
from datetime import datetime
# import winsound  # For Windows systems
import platform

class ActionDataCollector:
    def __init__(self, output_dir="dataset", fps=30, duration=2, preview_scale=2.0, subject_name="person1"):
        """
        Initialize the action data collector.
        
        Args:
            output_dir: Directory to save recorded videos
            fps: Frames per second for recording (default: 30)
            duration: Duration of each video in seconds (default: 2)
            preview_scale: Scale factor for preview window (default: 2.0)
            subject_name: Name of the person being recorded (default: person1)
        """
        self.output_dir = output_dir
        self.fps = fps
        self.duration = duration
        self.frame_count = fps * duration
        self.preview_scale = preview_scale
        self.action_classes = []
        self.subject_name = subject_name
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def _play_beep(self, frequency=1000, duration=200):
        """Play a beep sound."""
        system = platform.system()
        try:
            if system == 'Windows':
                winsound.Beep(frequency, duration)
            elif system == 'Linux':
                # For Linux systems
                os.system(f'play -nq -t alsa synth {duration/1000} sine {frequency}')
            elif system == 'Darwin':  # macOS
                os.system(f'afplay /System/Library/Sounds/Ping.aiff')
        except:
            print("Could not play beep sound - missing dependencies")

    def setup_action_classes(self, action_classes, shortcuts):
        """Set up action classes with their keyboard shortcuts."""
        self.action_classes = action_classes
        self.shortcuts = shortcuts
        self.shortcut_to_class = dict(zip(shortcuts, action_classes))
        
        # Create directories for each action class
        for action_class in action_classes:
            class_dir = os.path.join(self.output_dir, action_class)
            if not os.path.exists(class_dir):
                os.makedirs(class_dir)
                print(f"Created directory for action class: {action_class}")
    
    def start_collection(self):
        """Start the data collection process."""
        if not self.action_classes:
            print("Please set up action classes before starting collection")
            return
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"Camera set to {actual_fps} FPS (requested {self.fps})")
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        recording = False
        countdown_active = False
        preview_mode = False
        current_class = None
        frames = []
        countdown = 0
        
        print("\n--- Action Recognition Data Collector ---")
        print("Press 'ESC' to quit")
        print("Press 'r' to start recording (with 3-second countdown)")
        print("Use shortcut keys to select action class:")
        
        for i, (action_class, shortcut) in enumerate(zip(self.action_classes, self.shortcuts)):
            print(f"  '{shortcut}': {action_class}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            display_frame = frame.copy()
            
            # Display status information
            if preview_mode:
                status_text = "PREVIEW MODE - Press 's' to save or 'd' to discard"
                cv2.putText(display_frame, status_text, (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            else:
                status_text = f"Status: {'Countdown' if countdown_active else 'Recording' if recording else 'Standby'}"
                color = (0, 165, 255) if countdown_active else (0, 0, 255) if recording else (0, 255, 0)
                cv2.putText(display_frame, status_text, (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            if current_class:
                cv2.putText(display_frame, f"Class: {current_class}", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Handle countdown
            if countdown_active and countdown > 0:
                countdown -= 1
                seconds_left = countdown // self.fps + 1
                cv2.putText(display_frame, f"{seconds_left}", (frame_width//2 - 20, frame_height//2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 165, 255), 5)
                
                if countdown == 0:
                    countdown_active = False
                    recording = True
                    frames = []
                    print(f"Recording {current_class} action...")
                    # Play start recording beep
                    self._play_beep(frequency=1500, duration=300)
            
            # Handle recording
            if recording and not preview_mode:
                frames.append(frame)
                # Add red recording circle
                cv2.circle(display_frame, (display_frame.shape[1] - 30, 30), 15, (0, 0, 255), -1)
                
                # Display remaining frames
                remaining = self.frame_count - len(frames)
                cv2.putText(display_frame, f"Remaining: {remaining} frames", (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                if len(frames) >= self.frame_count:
                    recording = False
                    preview_mode = True
                    current_frame_idx = 0
                    print("Recording complete. Preview mode - press 's' to save, 'd' to discard.")
                    # Play end recording beep - different tone
                    self._play_beep(frequency=800, duration=300)
            
            # Handle preview mode
            if preview_mode:
                # Show the recorded video in a loop
                if frames:
                    current_frame_idx = (current_frame_idx + 1) % len(frames)
                    display_frame = frames[current_frame_idx].copy()
                    cv2.putText(display_frame, "PREVIEW - 's' to save, 'd' to discard", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.putText(display_frame, f"Class: {current_class}", (10, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Resize for preview
            display_width = int(frame_width * self.preview_scale)
            display_height = int(frame_height * self.preview_scale)
            display_frame = cv2.resize(display_frame, (display_width, display_height))
            
            cv2.imshow("Action Data Collector", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # Handle key presses
            if key == 27:  # ESC key
                break
            elif key == ord('r') and not recording and not preview_mode and current_class:
                countdown = 3 * self.fps  # 3 second countdown
                countdown_active = True
                print(f"Countdown started for {current_class}...")
            elif key == ord('s') and preview_mode:
                self._save_video(frames, current_class, self.subject_name)
                preview_mode = False
                frames = []
                # Play beep to confirm save
                self._play_beep(frequency=1200, duration=200)
            elif key == ord('d') and preview_mode:
                print("Discarded recording.")
                preview_mode = False
                frames = []
                # Play beep to confirm discard (different tone)
                self._play_beep(frequency=500, duration=200)
            elif chr(key) in self.shortcut_to_class and not recording and not preview_mode:
                current_class = self.shortcut_to_class[chr(key)]
                print(f"Selected class: {current_class}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def _save_video(self, frames, action_class, subject_name):
        """Save the recorded frames as a video file."""
        if not frames:
            return
        
        video_path = os.path.join(self.output_dir, action_class, f"subject_{subject_name}_{action_class}.avi")
        
        # Check if file already exists and create a numbered version if needed
        base_path = video_path
        counter = 1
        while os.path.exists(video_path):
            video_path = base_path.replace('.avi', f'_{counter}.avi')
            counter += 1
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Using .avi format
        height, width = frames[0].shape[:2]
        out = cv2.VideoWriter(video_path, fourcc, self.fps, (width, height))
        
        # Write frames to video
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"Saved video: {video_path}")

# Example usage
if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Collect action recognition data')
    parser.add_argument('--name', type=str, default="person1", help='Name of the subject being recorded')
    args = parser.parse_args()
    
    # Define action classes and their keyboard shortcuts
    action_classes = [
        "drink_water", "brush_teeth", "pick_up", "reading", "writing", 
        "cheer_up", "jump_up", "phone_call", "taking_a_selfie", "salute"
    ]
    
    shortcuts = ['d', 'b', 'p', 'r', 'w', 'c', 'j', 'm', 't', 's']
    
    # Create data collector
    collector = ActionDataCollector(fps=30, duration=3, subject_name=args.name)
    
    # Set up action classes with shortcuts
    collector.setup_action_classes(action_classes, shortcuts)
    
    # Start collection
    collector.start_collection()