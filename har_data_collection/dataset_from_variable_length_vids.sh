#!/bin/bash

# Directory containing the videos
VIDEO_DIR="/home/thenaivekid/Videos/Camera"

# Create an array of action classes in the same order as your videos
ACTION_CLASSES=(
    # "drink_water"
    # "drink_water"
    # "drink_water"
    # "brush_teeth"
    # "pick_up"
    # "reading"
    # "writing"
    # "cheer_up"
    # "jump_up"
    # "salute"
    # "phone_call"
    # "phone_call"
    # "taking_a_selfie"
    # "taking_a_selfie"
    # "reading"
    # "writing"
    # "reading"
    # "writing"
    # "brush_teeth"
    # "drink_water"
    # "drink_water"
    "phone_call"
    "taking_a_selfie"
    "taking_a_selfie"
    "drink_water"
    "drink_water"
    "brush_teeth"
    "pick_up"
    "reading"
    "writing"
    "cheer_up"
    "jump_up"
    "phone_call"
    "taking_a_selfie"
    "salute"
)

# Get the shortcut for a given action class
get_shortcut() {
    case "$1" in
        "drink_water") echo "d" ;;
        "brush_teeth") echo "b" ;;
        "pick_up") echo "p" ;;
        "reading") echo "r" ;;
        "writing") echo "w" ;;
        "cheer_up") echo "c" ;;
        "jump_up") echo "j" ;;
        "phone_call") echo "m" ;;
        "taking_a_selfie") echo "t" ;;
        "salute") echo "s" ;;
        *) echo "Unknown action: $1" >&2; exit 1 ;;
    esac
}


# Get all mov video files in the directory
# video_files=($(find "$VIDEO_DIR" -type f -name "*.MOV" | sort))

# Get all webm video files in the directory
readarray -t video_files < <(find "$VIDEO_DIR" -type f -name "*.webm" | sort)



# Check if we have enough action classes for all videos
if [ ${#video_files[@]} -gt ${#ACTION_CLASSES[@]} ]; then
    echo "Error: Not enough action classes for all videos!"
    echo "Videos found: ${#video_files[@]}"
    echo "Action classes provided: ${#ACTION_CLASSES[@]}"
    exit 1
fi

# Process each video with its corresponding action class
for i in "${!video_files[@]}"; do
    if [ $i -ge ${#ACTION_CLASSES[@]} ]; then
        echo "Ran out of action classes, stopping."
        break
    fi
    
    video="${video_files[$i]}"
    action="${ACTION_CLASSES[$i]}"
    shortcut=$(get_shortcut "$action")
    
    echo "-----------------------------------------------"
    echo "Processing video ($((i+1))/${#video_files[@]}): $(basename "$video")"
    echo "Action class: $action (shortcut: $shortcut)"
    
    # Run the Python script with the appropriate parameters
    python run_collection.py --name ashok --video_path "$video" --action "$shortcut" --ignore_seconds 1
    
    # Optional: add a small delay between processing videos
    sleep 1
done

echo "-----------------------------------------------"
echo "All videos processed!"