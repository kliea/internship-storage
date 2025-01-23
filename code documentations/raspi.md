### **Detailed Documentation: Fire Detection and Pump Control System**

---

### **1. Importing Libraries**

The script relies on the following libraries:

- **`cv2` (OpenCV)**: Used for capturing video, resizing frames, drawing rectangles, and displaying text on the video feed.
- **`ultralytics`**: Runs the YOLO object detection model for identifying fires in the video frames.
- **`serial`**: Handles communication with the Arduino.
- **`psutil`**: Monitors system resource usage (e.g., CPU, memory).
- **`gc` (Garbage Collection)**: Frees up unused memory to avoid performance issues.

If you don't have these libraries installed, run this command to install them:

```bash
pip install opencv-python ultralytics pyserial psutil
```

---

### **2. Setting Up Arduino Communication**

#### What is Arduino Communication?

- The Arduino controls physical components such as servos and the pump. This script sends commands from your computer (or Raspberry Pi) to the Arduino via a USB cable.

#### Key Function:

```python
def initialize_arduino():
    try:
        arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
        print(f"Connected to {arduino_port} at {baud_rate} baud.")
        time.sleep(2)  # Wait for Arduino to initialize
        if not arduino.is_open:
            print(f"Failed to open port {arduino_port}")
            exit(1)
        return arduino
    except Exception as e:
        print(f"Error initializing serial connection: {e}")
        exit(1)
```

**Steps to Use:**

1. Plug in your Arduino and note its port (e.g., `/dev/ttyUSB0` on Linux or `COM3` on Windows).
2. Update `arduino_port` in the script with your port.
3. Call `initialize_arduino()` in your code. If the connection is successful, you'll see a message like:
   ```
   Connected to /dev/ttyUSB0 at 9600 baud.
   ```

---

### **3. Sending Commands to Arduino**

#### Purpose:

The `send_parameters()` function sends the following data to the Arduino:

- **Servo1 angle**: Controls horizontal (pan) movement.
- **Servo2 angle**: Controls vertical (tilt) movement.
- **Pump state**: Turns the pump ON (1) or OFF (0).

#### Function Details:

```python
def send_parameters(arduino, servo1, servo2, pump_state):
    if 0 <= servo1 <= 180 and 0 <= servo2 <= 180 and pump_state in [0, 1]:
        command = f"{servo1},{servo2},{pump_state}\n"
        arduino.write(command.encode())
        print(f"Sent: {command.strip()}")
```

**Example Command:**
If you want to set:

- Servo1 to 90°,
- Servo2 to 45°,
- Pump to ON,  
  then the function sends this command to Arduino:

```
90,45,1
```

---

### **4. Fire Tracking with `FireTracker`**

#### Why Use FireTracker?

- YOLO might detect multiple fires in a single frame or lose track of a fire temporarily. `FireTracker` ensures that only persistent fires are considered and removes outdated detections.

#### Key Methods:

1. **`update_fires(current_fires)`**:

   - Updates the list of active fires based on the latest detections.
   - Fires not updated for 2 seconds are removed.
   - Returns the earliest detected fire's coordinates.

2. **`is_fire_centered(pan_angle, tilt_angle, tolerance=15)`**:
   - Checks if the fire is within the center of the camera's view, within a given tolerance (default: 15°).

---

### **5. Converting Pixel Coordinates to Angles**

#### Why is This Important?

When YOLO detects a fire, it provides pixel coordinates (x, y) of the fire in the video frame. These coordinates must be converted to servo angles so that the camera can track the fire.

#### Key Class: `AngleCalculator`

```python
def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
    x_norm = (x_pixel - frame_width / 2) / (frame_width / 2)
    y_norm = (y_pixel - frame_height / 2) / (frame_height / 2)
    raw_pan = x_norm * (self.horizontal_fov / 2)
    raw_tilt = y_norm * (self.vertical_fov / 2)
    pan_angle = 90 - raw_pan
    tilt_angle = 90 + raw_tilt
    pan_angle = min(180, max(0, pan_angle))
    tilt_angle = min(180, max(0, tilt_angle))
    return pan_angle, tilt_angle
```

#### Example:

If a fire is detected at pixel (320, 240) in a 640x480 frame, the function calculates the angles required to point the camera at that location.

---

### **6. Managing the Pump**

#### Key Class: `PumpController`

The pump only activates after multiple consecutive fire detections, avoiding false positives.

**Features:**

- **Stabilization**: Ensures servos are stable before activating the pump.
- **Delay**: Introduces a 2-second cooldown between state changes.

#### Example Usage:

If a fire is detected for 3 consecutive frames:

1. The pump turns ON and prints:
   ```
   Fire confirmed - Pump activated
   ```
2. If no fire is detected for 5 frames:
   ```
   No fire confirmed - Pump deactivated
   ```

---

### **7. YOLO Fire Detection**

#### Key Function:

```python
def detect_fires(frame, model, processing_state):
    frame_small = cv2.resize(frame, (320, 240))  # Downscale for speed
    results = model(frame_small, verbose=False)
    ...
```

#### Steps:

1. YOLO detects fires in a resized frame.
2. For each detection:
   - Draw a rectangle around the fire.
   - Calculate the fire's center (x, y) coordinates.

#### Example Output:

On detecting a fire:

- A red rectangle is drawn around the fire.
- The fire's coordinates are stored for servo movement.

---

### **8. Monitoring Resources**

The system periodically checks CPU and memory usage to prevent overheating or crashing. If resources are high:

- Reduce the frame rate or resolution for better performance.

---

### **9. Putting It All Together**

The `main()` function ties everything together:

1. Initialize the model, camera, Arduino, and controllers.
2. Continuously capture frames and detect fires.
3. Calculate servo angles and move the camera to track the fire.
4. Activate or deactivate the pump based on fire detection.
5. Display the video feed with live status updates.

**Run the Script:**

1. Save the script as `fire_detection.py`.
2. Execute:
   ```bash
   python fire_detection.py
   ```

---

### **Common Issues and Fixes**

1. **Arduino Not Detected**:

   - Check the correct port (`arduino_port`).
   - Ensure the baud rate matches Arduino’s code.

2. **YOLO Model Not Found**:

   - Verify the model file path in `initialize_model()`.

3. **Camera Not Working**:
   - Check the camera index in `setup_camera()` (default: `4`).

---

# Troubleshooting

## **1. YOLO Model Usage**

The YOLO model plays a critical role in detecting fires in the video feed. Here's how it works in more detail.

### **Loading the YOLO Model**

```python
from ultralytics import YOLO

def initialize_model(model_path="yolov8n.pt"):
    try:
        model = YOLO(model_path)
        print(f"YOLO model loaded: {model_path}")
        return model
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        exit(1)
```

- **Parameters**:

  - `model_path`: Path to the YOLO model file. Use `yolov8n.pt` for a lightweight model or `yolov8x.pt` for higher accuracy.
  - Replace `yolov8n.pt` with a custom model trained on fire datasets if you have one.

- **Fire Dataset for Training (Optional)**:
  To train your YOLO model for fire detection:
  1. Gather images of fires and non-fires.
  2. Label the images using tools like **LabelImg**.
  3. Train the model using the `ultralytics` library:
     ```bash
     yolo task=detect mode=train data=fire_data.yaml model=yolov8n.pt epochs=50 imgsz=640
     ```

---

### **Detecting Fires in a Video Frame**

```python
def detect_fires(frame, model, processing_state):
    frame_small = cv2.resize(frame, (320, 240))  # Downscale for faster processing
    results = model(frame_small, verbose=False)
    detected_fires = []

    for box in results[0].boxes:
        cls = int(box.cls[0])  # Get class index
        if cls == FIRE_CLASS_INDEX:  # Replace with the index of 'fire' in your model
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box
            detected_fires.append(((x1 + x2) // 2, (y1 + y2) // 2))  # Fire center
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "Fire Detected", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    processing_state["last_frame_time"] = time.time()  # Update timestamp
    return detected_fires
```

**Key Points**:

1. **Bounding Box**: YOLO detects objects by drawing bounding boxes. Here, `box.xyxy` provides the top-left (`x1, y1`) and bottom-right (`x2, y2`) coordinates.
2. **Fire Class Index**: Ensure the model's class labels match, e.g., if "fire" is class 0, use `cls == 0`.

---

### **Example of Running YOLO on an Image**

```python
image = cv2.imread("test_image.jpg")
results = model(image)
results.show()  # Displays the image with detections
```

---

## **2. Arduino Code for Servo and Pump Control**

Here’s the Arduino code to interpret the serial commands sent by the Python script:

### **Arduino Sketch**

```cpp
#include <Servo.h>

Servo servo1;  // Horizontal servo
Servo servo2;  // Vertical servo
int pumpPin = 9;  // Pump connected to pin 9

void setup() {
  Serial.begin(9600);
  servo1.attach(3);  // Connect horizontal servo to pin 3
  servo2.attach(5);  // Connect vertical servo to pin 5
  pinMode(pumpPin, OUTPUT);
  digitalWrite(pumpPin, LOW);  // Pump initially off
}

void loop() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    input.trim();

    int servo1_angle, servo2_angle, pump_state;
    if (parseCommand(input, servo1_angle, servo2_angle, pump_state)) {
      // Set servo angles
      servo1.write(servo1_angle);
      servo2.write(servo2_angle);

      // Control pump
      if (pump_state == 1) {
        digitalWrite(pumpPin, HIGH);  // Turn pump ON
      } else {
        digitalWrite(pumpPin, LOW);  // Turn pump OFF
      }

      Serial.println("Command received and executed.");
    } else {
      Serial.println("Invalid command format.");
    }
  }
}

bool parseCommand(String input, int &servo1_angle, int &servo2_angle, int &pump_state) {
  int firstComma = input.indexOf(',');
  int secondComma = input.lastIndexOf(',');

  if (firstComma == -1 || secondComma == -1 || firstComma == secondComma) return false;

  servo1_angle = input.substring(0, firstComma).toInt();
  servo2_angle = input.substring(firstComma + 1, secondComma).toInt();
  pump_state = input.substring(secondComma + 1).toInt();

  if (servo1_angle < 0 || servo1_angle > 180 || servo2_angle < 0 || servo2_angle > 180 || (pump_state != 0 && pump_state != 1)) {
    return false;
  }
  return true;
}
```

---

### **How It Works**

1. **Serial Communication**:
   - The Arduino listens for commands like `90,45,1\n`.
   - It parses the angles and pump state, then controls the hardware accordingly.
2. **Servo Movement**:

   - Servo angles are adjusted based on the command.

3. **Pump Control**:
   - The pump turns ON when `pump_state` is `1` and OFF when it’s `0`.

---

## **3. Troubleshooting**

Here are solutions to common issues:

### **A. YOLO Model Errors**

- **Error**: `Model file not found.`
  - **Fix**: Check the `model_path`. Ensure the `.pt` file is in the correct directory.
- **Error**: `Out of memory.`
  - **Fix**: Use a smaller model (e.g., `yolov8n.pt`) or reduce the input frame size.

### **B. Arduino Connection Issues**

- **Error**: `SerialException: Port not found.`
  - **Fix**:
    1. Check the correct port using `Device Manager` (Windows) or `ls /dev/tty*` (Linux/Mac).
    2. Update `arduino_port` in the script.
- **Error**: `Invalid command format.`
  - **Fix**: Ensure the command format matches `servo1,servo2,pump\n`.

### **C. Camera Not Working**

- **Error**: `Camera index out of range.`
  - **Fix**:
    1. Try changing `camera_index` in `setup_camera()` to `0`, `1`, etc.
    2. Test the camera with a tool like `Cheese` (Linux) or `Camera` (Windows).
