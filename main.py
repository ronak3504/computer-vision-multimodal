import math
import threading
import time
import tkinter as tk
from contextlib import contextmanager
from pathlib import Path
from tkinter import messagebox

import comtypes
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageTk
from pycaw.pycaw import AudioUtilities
from ultralytics import YOLO

# Settings
CAMERA_INDEX = 0  # Change this if you have more than one webcam
FRAME_WIDTH, FRAME_HEIGHT = 640, 480
VOLUME_STEP = 0.05
VOLUME_COOLDOWN = 0.35  # Seconds between volume changes
PALETTE_DEBOUNCE = 0.3  # Seconds off a palette button before it can trigger again

BASE_DIR = Path(__file__).resolve().parent
BACKGROUND_IMAGE_PATH = BASE_DIR / "our project bgm.jpg"
MODEL_PATH = BASE_DIR / "yolov8n.pt"

# Global variables
stop_event = threading.Event()  # Set to ask the running mode to stop
brush_thickness = 5
eraser_thickness = 50
brush_color = (255, 0, 0)  # Default brush color is blue (OpenCV uses BGR)
eraser_mode = False  # Flag to indicate whether eraser is active
canvas_history = []  # Finished and current strokes; each stroke is a list of line segments
undo_stack = []  # Undone strokes, available for redo
canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Open the webcam, and always release it and close the OpenCV windows afterwards.
# Each mode does all of its OpenCV window work inside its own worker thread.
@contextmanager
def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        yield cap
    finally:
        cap.release()
        cv2.destroyAllWindows()

def read_frame(cap):
    ret, frame = cap.read()
    if not ret or frame is None:
        raise RuntimeError("Could not read from the camera. It may be unplugged or in use by another app.")
    return frame

# Show a frame; returns False when the user presses 'q'
def show_frame(window_name, frame):
    cv2.imshow(window_name, frame)
    return cv2.waitKey(1) & 0xFF != ord('q')

# Function to control system volume (COM must be initialized in the calling thread)
def set_volume(change):
    try:
        volume = AudioUtilities.GetSpeakers().EndpointVolume
        current_volume = volume.GetMasterVolumeLevelScalar()
        volume.SetMasterVolumeLevelScalar(max(0.0, min(1.0, current_volume + change)), None)
        return
    except Exception as exc:
        error = f"Could not change the system volume: {exc}"
    # Raised outside the except block so no COM object outlives CoUninitialize()
    raise RuntimeError(error)

# Return "up", "down" or None (neutral). A thumbs up/down needs the other four
# fingers curled and the thumb tip clearly above/below the rest of the hand.
def get_thumb_gesture(hand_landmarks, frame):
    height, width = frame.shape[:2]
    points = [(lm.x * width, lm.y * height) for lm in hand_landmarks.landmark]
    wrist = points[mp_hands.HandLandmark.WRIST]

    # Finger landmarks run MCP, PIP, DIP, TIP; a curled tip is nearer the wrist than its PIP
    for pip in (6, 10, 14, 18):
        if math.dist(points[pip + 2], wrist) > math.dist(points[pip], wrist):
            return None

    thumb_y = points[mp_hands.HandLandmark.THUMB_TIP][1]
    other_y = [wrist[1]] + [y for _, y in points[5:]]
    margin = 0.2 * math.dist(wrist, points[mp_hands.HandLandmark.MIDDLE_FINGER_MCP])
    if thumb_y < min(other_y) - margin:
        return "up"
    if thumb_y > max(other_y) + margin:
        return "down"
    return None

# Function to run hand gesture detection using Mediapipe
def run_hand_gesture_detection():
    comtypes.CoInitialize()
    try:
        last_change = 0.0
        with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                            min_tracking_confidence=0.7) as hands, open_camera() as cap:
            while not stop_event.is_set():
                img = read_frame(cap)
                result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

                for hand_landmarks in result.multi_hand_landmarks or []:
                    gesture = get_thumb_gesture(hand_landmarks, img)
                    mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    if gesture is None:
                        continue

                    text, color, change = (("Thumbs Up", (0, 255, 0), VOLUME_STEP) if gesture == "up"
                                           else ("Thumbs Down", (0, 0, 255), -VOLUME_STEP))
                    cv2.putText(img, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
                    if time.monotonic() - last_change >= VOLUME_COOLDOWN:
                        set_volume(change)
                        last_change = time.monotonic()

                if not show_frame('Hand Gesture Detection', img):
                    break
    finally:
        comtypes.CoUninitialize()

# Function to run object detection
def run_object_detection():
    model = YOLO(str(MODEL_PATH))
    classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
                  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                  "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
                  "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
                  "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
                  "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
                  "teddy bear", "hair drier", "toothbrush"]

    with open_camera() as cap:
        while not stop_event.is_set():
            img = read_frame(cap)
            results = model(img, stream=True)
            object_counts = {class_name: 0 for class_name in classNames}

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = (int(value) for value in box.xyxy[0])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

                    class_name = classNames[int(box.cls[0])]
                    display_name = "Person" if class_name == "person" else class_name
                    cv2.putText(img, display_name, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    object_counts[class_name] += 1

            # Display object counts on screen
            y_offset = 20
            for class_name, count in object_counts.items():
                if count > 0:
                    text = f"{class_name}: {count}"
                    cv2.putText(img, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    y_offset += 20

            if not show_frame('Webcam', img):
                break

# Function to detect whether the hand is in "drawing mode" (index finger extended)
def is_drawing_mode(hand_landmarks):
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    index_pip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    return index_tip.y < index_pip.y

# Function to redraw the canvas after undo/redo
def redraw_canvas():
    canvas[:] = (0, 0, 0)  # Clear the canvas
    for line in canvas_history:
        for pt1, pt2, color, thickness in line:
            cv2.line(canvas, pt1, pt2, color, thickness)

# Return the name of the palette button at (x, y), or None
def get_palette_button(x, y):
    if 20 < y < 70:
        for i, name in enumerate(("red", "green", "blue", "yellow", "eraser", "clear", "undo", "redo")):
            if 20 + 60 * i < x < 70 + 60 * i:
                return name
    return None

# Perform the action of a palette button
def press_palette_button(button):
    global brush_color, eraser_mode
    colors = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0), "yellow": (0, 255, 255)}
    if button in colors:
        brush_color = colors[button]
        eraser_mode = False
    elif button == "eraser":
        eraser_mode = True
    elif button == "clear":
        canvas[:] = (0, 0, 0)
        canvas_history.clear()
        undo_stack.clear()
    elif button == "undo" and canvas_history:
        undo_stack.append(canvas_history.pop())  # Move the last stroke to the undo stack
        redraw_canvas()
    elif button == "redo" and undo_stack:
        canvas_history.append(undo_stack.pop())  # Restore the last undone stroke
        redraw_canvas()

# Draw color palette on the screen
def draw_color_palette(frame):
    cv2.rectangle(frame, (20, 20), (70, 70), (0, 0, 255), -1)  # Red
    cv2.rectangle(frame, (80, 20), (130, 70), (0, 255, 0), -1)  # Green
    cv2.rectangle(frame, (140, 20), (190, 70), (255, 0, 0), -1)  # Blue
    cv2.rectangle(frame, (200, 20), (250, 70), (0, 255, 255), -1)  # Yellow
    cv2.rectangle(frame, (260, 20), (310, 70), (255, 255, 255), -1)  # Eraser (white)
    cv2.rectangle(frame, (320, 20), (370, 70), (128, 128, 128), -1)  # Erase All (Gray)
    cv2.putText(frame, 'All', (325, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(frame, (380, 20), (430, 70), (0, 0, 0), -1)  # Undo (Black)
    cv2.putText(frame, 'Undo', (385, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.rectangle(frame, (440, 20), (490, 70), (0, 0, 0), -1)  # Redo (Black)
    cv2.putText(frame, 'Redo', (445, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

# Function to run drawing application
def run_drawing_application():
    prev_x, prev_y = None, None  # Last point of the current stroke
    stroke = None  # Segments of the current stroke
    last_button, last_button_time = None, 0.0

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                        min_tracking_confidence=0.5) as hands, open_camera() as cap:
        while not stop_event.is_set():
            # Match the canvas size in case the webcam ignores the requested resolution
            frame = cv2.resize(read_frame(cap), (FRAME_WIDTH, FRAME_HEIGHT))
            frame = cv2.flip(frame, 1)
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw_color_palette(frame)

            point = None  # Fingertip position while drawing on the canvas
            for hand_landmarks in results.multi_hand_landmarks or []:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                if not is_drawing_mode(hand_landmarks):
                    continue

                index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                x_tip = int(index_finger_tip.x * FRAME_WIDTH)
                y_tip = int(index_finger_tip.y * FRAME_HEIGHT)
                if y_tip >= 100:
                    point = (x_tip, y_tip)
                    continue

                # Trigger once per hover, not on every frame
                button = get_palette_button(x_tip, y_tip)
                if button:
                    now = time.monotonic()
                    if button != last_button or now - last_button_time > PALETTE_DEBOUNCE:
                        press_palette_button(button)
                    last_button, last_button_time = button, now

            if point is None:
                # Finger lifted, over the palette, or not visible: end the stroke
                prev_x, prev_y = None, None
                stroke = None
            else:
                if prev_x is not None:
                    if stroke is None:
                        stroke = []
                        canvas_history.append(stroke)
                        undo_stack.clear()
                    color, thickness = (((0, 0, 0), eraser_thickness) if eraser_mode
                                        else (brush_color, brush_thickness))
                    cv2.line(canvas, (prev_x, prev_y), point, color, thickness)
                    stroke.append(((prev_x, prev_y), point, color, thickness))
                prev_x, prev_y = point

            if not show_frame('Drawing App', cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)):
                break

def main():
    # Create the GUI window
    root = tk.Tk()
    root.title("Computer Vision Multimodel Project")
    root.geometry("800x600")

    # Set the background image
    # Checked first because Ultralytics patches Image.open to pip-install a package on failure
    try:
        if not BACKGROUND_IMAGE_PATH.is_file():
            raise FileNotFoundError(BACKGROUND_IMAGE_PATH)
        background_image = Image.open(BACKGROUND_IMAGE_PATH).resize((800, 600), Image.LANCZOS)
        background_photo = ImageTk.PhotoImage(background_image)
        background_label = tk.Label(root, image=background_photo)
        background_label.place(relwidth=1, relheight=1)
    except OSError as exc:
        print(f"Background image not loaded: {exc}")
        root.configure(bg="#2C3E50")

    # Title label
    title_label = tk.Label(root, text="COMPUTER VISION MULTIMODEL PROJECT", font=("Helvetica", 20, "bold"), bg="#2C3E50", fg="white")
    title_label.pack(pady=10)

    # Project description label
    description_label = tk.Label(root, text="This project includes Hand Gesture Detection, Object Detection and Drawing Application.",
                                 font=("Helvetica", 12), bg="#2C3E50", fg="yellow")
    description_label.pack(pady=5)

    # Create a frame for buttons
    button_frame = tk.Frame(root)
    button_frame.pack(padx=10, pady=10)

    # Hand gesture detection button
    hand_gesture_button = tk.Button(button_frame, text="Hand Gesture Detection",
                                     command=lambda: start_mode(run_hand_gesture_detection),
                                     bg="#27AE60", fg="white", font=("Helvetica", 14), padx=10, pady=10)
    hand_gesture_button.pack(pady=(5, 0))  # Add padding to the top

    # Description for hand gesture detection
    hand_gesture_label = tk.Label(button_frame, text="increase sound by thumb up 👍 and decrease by thumb down 👎 ",
                                   font=("Helvetica", 10), bg="#2C3E50", fg="white")
    hand_gesture_label.pack(pady=(0, 10))  # Add padding to the bottom

    # Object detection button
    object_detection_button = tk.Button(button_frame, text="Object Detection",
                                         command=lambda: start_mode(run_object_detection),
                                         bg="#2980B9", fg="white", font=("Helvetica", 14), padx=10, pady=10)
    object_detection_button.pack(pady=(5, 0))  # Add padding to the top

    # Description for object detection
    object_detection_label = tk.Label(button_frame, text="Realtime object detection, it will detect anything you show ",
                                       font=("Helvetica", 10), bg="#2C3E50", fg="white")
    object_detection_label.pack(pady=(0, 10))  # Add padding to the bottom

    # Add drawing application button
    drawing_app_button = tk.Button(button_frame, text="Drawing Application",
                                    command=lambda: start_mode(run_drawing_application),
                                    bg="#F39C12", fg="white", font=("Helvetica", 14), padx=10, pady=10)
    drawing_app_button.pack(pady=(5, 0))  # Add padding to the top

    # Description for drawing
    drawing_app_label = tk.Label(button_frame, text="You can draw by using your index finger 👆  ",
                                  font=("Helvetica", 10), bg="#2C3E50", fg="white")
    drawing_app_label.pack(pady=(0, 10))  # Add padding to the bottom

    # Add stop button
    stop_button = tk.Button(button_frame, text="Stop Detection",
                            command=stop_event.set,
                            bg="#E74C3C", fg="white", font=("Helvetica", 14), padx=10, pady=10)
    stop_button.pack(pady=(5, 0))  # Add padding to the top

    # Description for stop button
    stop_button_label = tk.Label(button_frame, text="Stop current detection.",
                                  font=("Helvetica", 10), bg="#2C3E50", fg="white")
    stop_button_label.pack(pady=(0, 10))  # Add padding to the bottom

    mode_buttons = (hand_gesture_button, object_detection_button, drawing_app_button)
    worker = None
    worker_error = None

    # Runs in the worker thread, so it must not touch Tkinter
    def run_mode(mode):
        nonlocal worker_error
        try:
            mode()
        except Exception as exc:
            worker_error = str(exc)
            print(f"Error: {exc}")

    # Only one mode runs at a time; the buttons come back once its thread has ended
    def start_mode(mode):
        nonlocal worker, worker_error
        for button in mode_buttons:
            button.config(state=tk.DISABLED)
        stop_event.clear()
        worker_error = None
        worker = threading.Thread(target=run_mode, args=(mode,), daemon=True)
        worker.start()
        root.after(100, check_worker)

    def check_worker():
        if worker.is_alive():
            root.after(100, check_worker)
            return
        for button in mode_buttons:
            button.config(state=tk.NORMAL)
        if worker_error and not stop_event.is_set():
            messagebox.showerror("Detection stopped", worker_error)

    # Let the running mode release the webcam and its windows (up to 5 seconds), then exit
    def close_app(deadline=None):
        stop_event.set()
        deadline = deadline or time.monotonic() + 5
        if worker is not None and worker.is_alive() and time.monotonic() < deadline:
            root.after(50, close_app, deadline)
        else:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_app)
    root.mainloop()

if __name__ == "__main__":
    main()
