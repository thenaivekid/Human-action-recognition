import cv2
import time
import numpy as np
import torch
import csv
import os
from datetime import datetime
from collections import deque
from safetensors.torch import load_file
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification

# Import utility functions from utils.py
from backend.utils import sample_frame_indices

def main():
    # Initialize class labels and model
    class_labels = [
        "drink water", "brush teeth", "pick up", "reading", "writing", 
        "cheer up", "jump up", "phone call", "taking a selfie", "salute"
    ]
    label2id = {label: i for i, label in enumerate(class_labels)}
    id2label = {i: label for label, i in label2id.items()}

    # Load model and image processor
    model_ckpt = "MCG-NJU/videomae-base-finetuned-kinetics"
    image_processor = VideoMAEImageProcessor.from_pretrained(model_ckpt)
    model = VideoMAEForVideoClassification.from_pretrained(
        model_ckpt,
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    
    # Load the fine-tuned checkpoint
    ckpt = "/home/thenaivekid/har/backend/checkpoint/model.safetensors"
    try:
        state_dict = load_file(ckpt)
        model.load_state_dict(state_dict)
        print("Model checkpoint loaded successfully")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    # Initialize video capture
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open video capture")
        return
    
    # Initialize variables
    counter = 0
    last_update_time = time.time()
    last_inference_time = time.time()
    inference_interval = 2.0  # Run inference every 2 seconds
    
    # Set up frame buffer for inference
    num_frames_to_sample = 16
    frame_buffer = deque(maxlen=30)  # Store 30 frames (1 second at 30fps)
    current_action = "Initializing..."
    
    # Initialize probabilities list for all classes
    probabilities = [0.0] * len(class_labels)
    
    # Define slider dimensions and positions - reduced sizes
    slider_height = 12
    slider_gap = 6
    slider_left_margin = 10
    slider_width = 120
    text_offset = 100  # Space for class label text (reduced)
    probability_offset = 40  # Space for percentage display (reduced)
    
    # Define colors for the sliders
    color_high = (0, 255, 0)  # Green for high probability
    color_mid = (0, 255, 255)  # Yellow for medium
    color_low = (0, 0, 255)   # Red for low
    
    # Set up CSV file for logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"action_probabilities_{timestamp}.csv"
    
    # Create CSV file with headers
    with open(csv_filename, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write headers: timestamp and all class labels
        headers = ['timestamp'] + class_labels
        csv_writer.writerow(headers)
    
    print(f"Created CSV log file: {csv_filename}")
    
    while True:
        # Read frame from video
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to grab frame")
            break
        
        # Add frame to buffer - convert to RGB since models expect RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_buffer.append(rgb_frame)
        
        # Get current time
        current_time = time.time()
        
        # Update counter every second
        if current_time - last_update_time >= 1.0:
            counter += 1
            last_update_time = current_time
        
        # Run inference periodically if we have enough frames
        if current_time - last_inference_time >= inference_interval and len(frame_buffer) >= num_frames_to_sample:
            last_inference_time = current_time
            
            try:
                # Sample frames from the buffer
                frames_array = list(frame_buffer)
                total_frames = len(frames_array)
                
                # Get indices of frames to sample using util function
                indices = sample_frame_indices(
                    clip_len=num_frames_to_sample,
                    frame_sample_rate=1,
                    seg_len=total_frames
                )
                
                # Extract the sampled frames and stack them into a numpy array
                video = np.stack([frames_array[i] for i in indices])
                
                # Process frames with the image processor
                inputs = image_processor(list(video), return_tensors="pt")
                inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
                
                # Perform inference
                with torch.no_grad():
                    outputs = model(**inputs)
                
                # Get softmax probabilities
                logits = outputs.logits.cpu().numpy()[0]
                probs = torch.nn.functional.softmax(torch.tensor(logits), dim=0).numpy()
                probabilities = probs.tolist()
                
                # Get predicted class
                predicted_class_idx = outputs.logits.argmax(dim=1).item()
                current_action = id2label[predicted_class_idx]
                print(f"Predicted action: {current_action}")
                
                # Write results to CSV
                with open(csv_filename, 'a', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    # Format probabilities as percentages with 2 decimal places
                    formatted_probs = [f"{prob*100:.2f}" for prob in probabilities]
                    # Get current timestamp
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    # Write row: timestamp + all probabilities
                    csv_writer.writerow([timestamp] + formatted_probs)
                
            except Exception as e:
                print(f"Inference error: {e}")

        # Display the predicted action at the top (smaller font)
        cv2.rectangle(frame, (10, 10), (250, 35), (0, 0, 0), -1)  # Black background (smaller)
        cv2.putText(frame, f"Top Action: {current_action}", (15, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # Smaller text
        
        # Draw sliders for all classes
        slider_y = 45  # Starting y position for first slider (moved up)
        
        for i, label in enumerate(class_labels):
            # Calculate probability percentage
            prob_percent = probabilities[i] * 100
            
            # Calculate slider fill width based on probability
            fill_width = int(slider_width * probabilities[i])
            
            # Determine color based on probability
            if prob_percent > 60:
                color = color_high
            elif prob_percent > 30:
                color = color_mid
            else:
                color = color_low
                
            # Draw class label (smaller font)
            cv2.putText(frame, label, (slider_left_margin, slider_y + 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            
            # Draw empty slider background
            cv2.rectangle(frame, 
                         (slider_left_margin + text_offset, slider_y), 
                         (slider_left_margin + text_offset + slider_width, slider_y + slider_height), 
                         (100, 100, 100), -1)
            
            # Draw filled portion of slider
            cv2.rectangle(frame, 
                         (slider_left_margin + text_offset, slider_y), 
                         (slider_left_margin + text_offset + fill_width, slider_y + slider_height), 
                         color, -1)
            
            # Draw slider border
            cv2.rectangle(frame, 
                         (slider_left_margin + text_offset, slider_y), 
                         (slider_left_margin + text_offset + slider_width, slider_y + slider_height), 
                         (200, 200, 200), 1)
            
            # Display probability percentage (smaller font)
            cv2.putText(frame, f"{prob_percent:.1f}%", 
                        (slider_left_margin + text_offset + slider_width + 5, slider_y + 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Increment Y position for next slider
            slider_y += slider_height + slider_gap
        
        # # Add CSV logging indicator
        # cv2.putText(frame, f"Logging to: {os.path.basename(csv_filename)}", 
        #             (10, frame.shape[0] - 10), 
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        frame = cv2.resize(frame, None, fx=2, fy=2)  # Increase the size by 1.5x
        
        # Display the frame (no resize to keep original size)
        cv2.imshow('Live Video Action Recognition', frame)
        
        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print(f"Session complete. Probabilities logged to {csv_filename}")

if __name__ == "__main__":
    main()