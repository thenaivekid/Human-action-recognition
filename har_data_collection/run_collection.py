#!/usr/bin/env python3

import argparse
import os
import cv2
import numpy as np
from action_data_collector import ActionDataCollector

def auto_extract_clips(video_path, action_class, subject_name, fps=30, duration=3, output_dir="dataset", ignore_seconds=3):
    """
    Automatically extract fixed-duration clips from a video file, ignoring specified seconds at beginning and end.
    
    Args:
        video_path: Path to the input video file
        action_class: Action class for the clips (shortcut or full name)
        subject_name: Name of the subject in the video
        fps: Frames per second for output videos
        duration: Duration of each clip in seconds
        output_dir: Directory to save extracted clips
        ignore_seconds: Number of seconds to ignore at beginning and end of video
    """
    # Define action classes and their shortcuts
    action_classes = [
        "drink_water", "brush_teeth", "pick_up", "reading", "writing", 
        "cheer_up", "jump_up", "phone_call", "taking_a_selfie", "salute"
    ]
    
    shortcuts = ['d', 'b', 'p', 'r', 'w', 'c', 'j', 'm', 't', 's']
    shortcut_to_class = dict(zip(shortcuts, action_classes))
    
    # Determine the action class name
    if action_class in shortcuts:
        action_class = shortcut_to_class[action_class]
    elif action_class not in action_classes:
        print(f"Unknown action class: {action_class}")
        print("Available actions:", ", ".join(action_classes))
        print("Or use shortcuts:", ", ".join(shortcuts))
        return
    
    # Create output directories
    action_dir = os.path.join(output_dir, action_class)
    if not os.path.exists(action_dir):
        os.makedirs(action_dir)
    
    # Open video file
    print(f"Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    # Get video properties
    input_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_duration = total_frames / input_fps
    
    print(f"\nVideo properties:")
    print(f"Resolution: {frame_width}x{frame_height}")
    print(f"FPS: {input_fps}")
    print(f"Total frames: {total_frames}")
    print(f"Duration: {video_duration:.2f} seconds")
    print(f"Processing as action class: {action_class}")
    print(f"Ignoring first {ignore_seconds} seconds and last {ignore_seconds} seconds")
    
    # Calculate frames to ignore at beginning and end
    ignore_frames = int(ignore_seconds * input_fps)
    
    # Calculate usable frames
    usable_start_frame = ignore_frames
    usable_end_frame = total_frames - ignore_frames
    usable_frames = usable_end_frame - usable_start_frame
    
    if usable_frames <= 0:
        print(f"Error: Video is too short to ignore {ignore_seconds} seconds at beginning and end")
        return
    
    print(f"Usable frames: {usable_frames} (from frame {usable_start_frame} to {usable_end_frame})")
    
    # Determine frames per clip
    frames_per_clip = int(duration * fps)
    
    # Calculate number of clips from usable frames
    num_clips = usable_frames // frames_per_clip
    print(f"Extracting {num_clips} clips of {duration} seconds each")
    
    # Find the next available clip number to start with
    base_filename = f"subject_{subject_name}_{action_class}"
    clip_counter = 0
    
    # Get the highest existing clip number
    for filename in os.listdir(action_dir):
        if filename.startswith(base_filename) and filename.endswith(".avi"):
            try:
                # Extract the number from filename (e.g., "subject_john_jump_up_5.avi" -> 5)
                parts = filename.replace(".avi", "").split("_")
                if len(parts) >= 4 and parts[-1].isdigit():
                    num = int(parts[-1])
                    clip_counter = max(clip_counter, num + 1)
            except (ValueError, IndexError):
                continue
    
    print(f"Starting with clip number {clip_counter}")
    
    saved_clips = 0
    for i in range(num_clips):
        frames = []
        start_frame = usable_start_frame + (i * frames_per_clip)
        
        # Ensure we don't go beyond usable frames
        if start_frame + frames_per_clip > usable_end_frame:
            break
        
        # Seek to the start position
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Extract frames for this clip
        for j in range(frames_per_clip):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        
        # Save the clip if we have enough frames
        if len(frames) == frames_per_clip:
            output_path = os.path.join(action_dir, f"{base_filename}_{clip_counter}.avi")
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Using .avi format
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
            
            # Write frames to video
            for frame in frames:
                out.write(frame)
            
            out.release()
            print(f"Saved clip {clip_counter}: {output_path}")
            
            clip_counter += 1
            saved_clips += 1
        else:
            print(f"Skipping clip {i+1} due to insufficient frames")
    
    # Close the video file
    cap.release()
    print(f"Finished extracting {saved_clips} clips")

def main():
    """Main function to run either live collection or auto-extract from video."""
    parser = argparse.ArgumentParser(description='HAR Data Collection Tool')
    
    # General arguments
    parser.add_argument('--name', type=str, default="person1", help='Name of the subject')
    parser.add_argument('--duration', type=int, default=3, help='Duration of each video in seconds')
    parser.add_argument('--fps', type=int, default=30, help='FPS for recording/output')
    parser.add_argument('--video_path', type=str, help='Path to video file for auto-extraction')
    parser.add_argument('--action', type=str, help='Action class shortcut for auto-extraction')
    parser.add_argument('--ignore_seconds', type=int, default=0, help='Seconds to ignore at beginning and end of video')
    
    args = parser.parse_args()
    
    # Auto-extraction mode
    if args.video_path and args.action:
        if not os.path.exists(args.video_path):
            print(f"Error: Video file not found at {args.video_path}")
            return
        
        print(f"Auto-extracting clips from: {args.video_path}")
        auto_extract_clips(
            video_path=args.video_path,
            action_class=args.action,
            subject_name=args.name,
            fps=args.fps,
            duration=args.duration,
            ignore_seconds=args.ignore_seconds
        )
    # Default live collection mode
    elif not args.video_path:
        print("Starting live data collection from webcam...")
        print("Press SPACE to start/stop recording after selecting an action class")
        
        # Define action classes and their keyboard shortcuts
        action_classes = [
            "drink_water", "brush_teeth", "pick_up", "reading", "writing", 
            "cheer_up", "jump_up", "phone_call", "taking_a_selfie", "salute"
        ]
        shortcuts = ['d', 'b', 'p', 'r', 'w', 'c', 'j', 'm', 't', 's']
        
        # Create data collector
        collector = ActionDataCollector(
            fps=args.fps,
            duration=args.duration,
            subject_name=args.name
        )
        
        # Set up action classes with shortcuts
        collector.setup_action_classes(action_classes, shortcuts)
        
        # Start collection
        collector.start_collection()
    else:
        print("Error: When providing --video_path, you must also specify --action")
        print("Example: python run_collection.py --name ashok --video_path video.mp4 --action r --ignore_seconds 3")
        parser.print_help()

if __name__ == "__main__":
    main()