# Action Recognition Data Collection Tool

This tool helps you collect video data for human action recognition tasks. It captures short, standardized videos (3 seconds at 30 FPS) of various human actions using your webcam.

## Features

- Records 3-second videos at 30 FPS
- Organizes recordings by action class in separate directories
- Provides a 3-second countdown before recording
- Allows preview of recorded videos before saving
- Customizable subject name in filenames
- Simple keyboard shortcuts for selecting action classes

## Installation

1. Ensure you have Python 3.6+ installed
2. Install required packages:
   ```
   pip install opencv-python numpy
   sudo apt-get install sox (not necessary for windowns, only for linux)
   # import winsound  # For Windows systems uncomment this line in action_data_collector.py

   ```

## Usage

### Quick Start

1. Run the script:
   ```
   python action_data_collector.py
   ```

2. The tool will set up directories for each action class inside a "dataset" folder
3. Use keyboard shortcuts to select an action class
4. Press 'r' to start the 3-second countdown and recording
5. After recording, preview the video and decide to save ('s') or discard ('d')
6. Press 'ESC' to exit the program

### Keyboard Controls

- **ESC**: Quit the application
- **r**: Start recording (with 3-second countdown)
- **s**: Save the video (in preview mode)
- **d**: Discard the video (in preview mode)
- Action class shortcuts:
  - **d**: drink_water
  - **b**: brush_teeth
  - **p**: pick_up
  - **r**: reading
  - **w**: writing
  - **c**: cheer_up
  - **j**: jump_up
  - **m**: phone_call
  - **t**: taking_a_selfie
  - **s**: salute

### Customization

You can modify the following parameters in the code:

```python
# Create data collector with custom parameters
collector = ActionDataCollector(
    output_dir="dataset",       # Directory to store recordings
    fps=30,                     # Frames per second
    duration=2,                 # Duration in seconds
    preview_scale=1.0,          # Display scale factor (e.g., 0.5 for half size)
    subject_name="person1"      # Name of the person performing actions
)
```

## File Naming Convention

Videos are saved with the filename format:
```
subject_{subject_name}_{action_class}.avi
```

If a file with the same name already exists, a number suffix is added:
```
subject_{subject_name}_{action_class}_1.avi
```

## Directory Structure

```
dataset/
├── drink_water/
│   └── subject_person1_drink_water.avi
├── brush_teeth/
│   └── subject_person1_brush_teeth.avi
├── pick_up/
│   └── subject_person1_pick_up.avi
└── ...
```

## Troubleshooting

- **Camera not opening**: Check if another application is using your webcam
- **Low frame rate**: Try reducing the `fps` parameter if your camera doesn't support 30 FPS
- **Video not saving**: Ensure you have write permissions for the output directory

## Extending the Tool

To add more action classes, modify the `action_classes` and `shortcuts` lists:

```python
action_classes = [
    "drink_water", "brush_teeth", "pick_up", "reading", "writing", 
    "cheer_up", "jump_up", "phone_call", "taking_a_selfie", "salute",
    "new_action"  # Add new actions here
]

shortcuts = ['d', 'b', 'p', 'r', 'w', 'c', 'j', 'm', 't', 's', 'n']  # Add new shortcuts
```

To change the subject name, modify the `subject_name` parameter:

```python
collector = ActionDataCollector(subject_name="john_doe")
```