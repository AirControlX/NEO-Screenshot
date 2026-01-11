import csv
import os
import time
import pyautogui
import pygetwindow as gw
import cv2
import numpy as np
import serial

# -------------------------------
# SETTINGS
# -------------------------------
CONFIG_FILE = "config.txt"
IMAGE_FOLDER = "Image"
MATCH_THRESHOLD = 0.8  # similarity threshold
DELAY_BETWEEN_RETRIES = 1  # seconds
MIN_WIDTH = 800
MIN_HEIGHT = 600

# -------------------------------
# LOAD CONFIG
# -------------------------------
def load_config():
    tasks = []
    serial_cfg = None

    with open(CONFIG_FILE, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue

            # Serial config line
            if serial_cfg is None and row[0].strip().upper().startswith("COM"):
                serial_cfg = {
                    "port": row[0].strip(),
                    "baudrate": int(row[1].strip()),
                    "bytesize": int(row[2].strip()),
                    "parity": row[3].strip().upper(),
                    "stopbits": int(row[4].strip())
                }
                continue

            # Task lines: image, command, delay
            if len(row) >= 3:
                image = row[0].strip()
                command = row[1].strip()
                delay = float(row[2].strip())
                tasks.append({
                    "image": os.path.join(IMAGE_FOLDER, image),
                    "command": command,
                    "delay": delay
                })
    return serial_cfg, tasks

# -------------------------------
# WAIT FOR SCRCPY WINDOW
# -------------------------------
def wait_for_scrcpy_maximized():
    while True:
        windows = gw.getWindowsWithTitle("Pixel 8")
        if windows:
            win = windows[0]
            if win.visible and win.width >= MIN_WIDTH and win.height >= MIN_HEIGHT:
                return win
            else:
                print("⚠️ scrcpy found but not maximized/visible, waiting...")
        else:
            print("⚠️ scrcpy window not found, waiting...")
        time.sleep(1)

# -------------------------------
# MULTI-SCALE TEMPLATE MATCHING
# -------------------------------
def multi_scale_match(frame_gray, template):
    best_val, best_loc, best_scale = 0, None, 1.0
    h, w = template.shape[:2]
    for scale in np.linspace(0.8, 1.2, 9):
        resized = cv2.resize(template, (int(w*scale), int(h*scale)))
        res = cv2.matchTemplate(frame_gray, resized, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_val:
            best_val, best_loc, best_scale = max_val, max_loc, scale
    return best_val, best_loc, best_scale

# -------------------------------
# MAIN
# -------------------------------
serial_cfg, tasks = load_config()
print(f"✅ Loaded {len(tasks)} tasks from config")
print(f"🔌 Serial setup: {serial_cfg}")

# Serial connection
ser = serial.Serial(
    port=serial_cfg["port"],
    baudrate=serial_cfg["baudrate"],
    bytesize=serial_cfg["bytesize"],
    parity=serial_cfg["parity"],
    stopbits=serial_cfg["stopbits"],
    timeout=1
)

for task in tasks:
    # Load template image
    while True:
        if os.path.exists(task["image"]):
            template = cv2.imread(task["image"], cv2.IMREAD_GRAYSCALE)
            break
        else:
            print(f"⚠️ Image not found: {task['image']}, retrying in {DELAY_BETWEEN_RETRIES}s...")
            time.sleep(DELAY_BETWEEN_RETRIES)

    print(f"🔍 Searching for {os.path.basename(task['image'])}...")

    found = False
    while not found:
        scrcpy_win = wait_for_scrcpy_maximized()

        screenshot = pyautogui.screenshot(region=(scrcpy_win.left, scrcpy_win.top,
                                                  scrcpy_win.width, scrcpy_win.height))
        frame_gray = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2GRAY)
        frame_color = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

        mean_brightness = np.mean(frame_gray)
        if mean_brightness < 10:
            print("⚠️ Camera not active / black screen, waiting...")
            time.sleep(DELAY_BETWEEN_RETRIES)
            continue

        max_val, max_loc, scale = multi_scale_match(frame_gray, template)
        print(f"🔄 Checking {os.path.basename(task['image'])}, similarity={max_val:.2f}, scale={scale:.2f}")

        if max_val >= MATCH_THRESHOLD:
            print(f"✅ Found {os.path.basename(task['image'])}!")
            h, w = (np.array(template.shape[:2]) * scale).astype(int)
            center = (max_loc[0]+w//2, max_loc[1]+h//2)
            cv2.circle(frame_color, center, 30, (0,255,0), 3)
            cv2.imshow("Detection", frame_color)
            cv2.waitKey(500)
            cv2.destroyAllWindows()
            ser.write((task["command"]+"\r\n").encode('utf-8'))
            print(f"📤 Command sent: {task['command']}")
            time.sleep(task["delay"])
            found = True
        else:
            time.sleep(DELAY_BETWEEN_RETRIES)

ser.close()
print("✅ All tasks completed")
