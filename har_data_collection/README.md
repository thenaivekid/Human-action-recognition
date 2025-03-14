# Action Recognition Data Collection Tool

<!-- A lightweight tool for collecting webcam video data for human action recognition tasks. Records standardized 3-second clips at 30 FPS. -->

<!-- ## Features

- 3-second video capture at 30 FPS
- Organized directory structure by action class
- Countdown timer before recording
- Preview functionality for recorded videos
- Customizable subject names
- Keyboard shortcuts for quick action selection -->

## Installation

```bash
# Install dependencies
pip install opencv-python numpy

# For Linux only
sudo apt-get install sox

# For Windows only
import winsound  # For Windows systems uncomment this line(7) in action_data_collector.py

```

## Usage

### Live Collection
```bash
python run_collection.py --name your_name
```

### Process Existing Video
- if you give --ignore_seconds 3 at the end of cmd,it will automatically ignore first and last 3 sec of the video.
```bash
python run_collection.py --name your_name --video_path /path/to/video.mp4 --action action_shortcut
```

## Keyboard Controls

- `ESC`: Exit program
- Action shortcuts: Select action class
- `Space`: Start recording (with countdown)
- `s`: Save clip (in preview mode)
- `d`: Discard clip (in preview mode)

## Action Classes and Shortcuts

- `d`: drink_water
- `b`: brush_teeth
- `p`: pick_up
- `r`: reading
- `w`: writing
- `c`: cheer_up
- `j`: jump_up
- `m`: phone_call
- `t`: taking_a_selfie
- `s`: salute

## Custom dataset variation criteria
- shoot from mobile
- shoot from laptop
- person near from camera
- person far from camera
- indoor
- outdoor
- well lit
- bad lighting
- dim light
- front view
- side view left
- side view right
- action in different speed
- Posture Variations: Sitting, standing, crouching, leaning
- different clothes
- Different types of water bottle, brushes, pen, books, cell phones, items pick up
- whole body visible
- only part of the body visible

For each action.
Take a video for each action in each combination of above mentioned criteria. Then change one parameter and repeat.

## File Structure

```
dataset/
├── drink_water/
│   └── subject_person1_drink_water.avi
├── brush_teeth/
└── ...
```

