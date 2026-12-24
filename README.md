# OpenCV-Based-Multi-Feature-Vision-system
An all-in-one Computer Vision toolkit using OpenCV, MediaPipe, and YOLOv8 featuring real-time object detection, hand gesture recognition, gesture-controlled system volume, and a virtual drawing application with an interactive GUI.

## Requirements
- Windows (volume control uses pycaw, which is Windows-only)
- Python 3.12 (64-bit)
- A webcam

## Setup
In PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Virtual environments break when their folder is moved or renamed. If that happens, delete the old one with `Remove-Item -Recurse -Force .venv` and run the setup again.

`yolov8n.pt` is not in the repository. Ultralytics downloads it the first time you run Object Detection.

## Usage
Only one mode runs at a time. The mode buttons are disabled until the current mode stops.

- **Hand Gesture Detection:** curl your fingers and point your thumb clearly up or down to change the volume by 5% about every 0.35 seconds. Any other hand position does nothing.
- **Object Detection:** shows a labelled box around each detected object and a count per type.
- **Drawing Application:** raise your index finger to draw and curl it to stop. Point at the top bar to choose a colour, the eraser, All (clear everything), Undo or Redo. Each hover triggers a button once; move off it briefly to use it again. Undo and Redo work on whole strokes. Approach buttons from below so you don't cross All by accident.

## Stopping
- Click **Stop Detection**, or press `q` with the camera window focused, to stop the current mode.
- Close the main window to quit. This also stops the current mode and releases the webcam.

To use a different webcam, change `CAMERA_INDEX` at the top of `main.py`.
