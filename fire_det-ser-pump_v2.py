import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import OrderedDict
import serial
import psutil
import gc

# Replace with your Arduino's port
arduino_port = "/dev/ttyUSB0"
baud_rate = 9600

# Initialize serial connection with error handling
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

def send_parameters(arduino, servo1, servo2, pump_state):
    """
    Sends the servo angles and pump state to the Arduino.
    Returns True if parameters were accepted, False otherwise.
    """
    if 0 <= servo1 <= 180 and 0 <= servo2 <= 180 and pump_state in [0, 1]:
        command = f"{servo1},{servo2},{pump_state}\n"
        arduino.write(command.encode())
        time.sleep(0.1)
        while arduino.in_waiting > 0:
            response = arduino.readline().decode().strip()
            if response == "OK":
                return True
        return False
    return False

class FireTracker:
    def __init__(self):
        self.fires = OrderedDict()  # Format: {fire_id: (timestamp, coordinates)}
        self.next_id = 0

    def update_fires(self, current_fires):
        current_time = time.time()
        # Remove old fires (more than 2 seconds without update)
        self.fires = OrderedDict(
            {k: v for k, v in self.fires.items() if current_time - v[0] < 2}
        )

        for fire_coords in current_fires:
            if not self.fires:  # If no existing fires, add as new
                self.fires[self.next_id] = (current_time, fire_coords)
                self.next_id += 1

        # Return coordinates of the earliest detected fire
        return self.fires[next(iter(self.fires))][1] if self.fires else None

    def is_fire_centered(self, pan_angle, tilt_angle, tolerance=15):
        """Check if the fire is centered within tolerance degrees"""
        if not self.fires:
            return False
        return abs(pan_angle - 90) <= tolerance and abs(tilt_angle - 90) <= tolerance

class AngleCalculator:
    def __init__(self):
        self.camera_width = 1920
        self.camera_height = 1080
        self.horizontal_fov = 62.2
        self.vertical_fov = 48.8

    def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
        if not (0 <= x_pixel < frame_width and 0 <= y_pixel < frame_height):
            return None, None

        # Convert pixel coordinates to normalized values (-1 to 1)
        x_norm = (x_pixel - frame_width / 2) / (frame_width / 2)
        y_norm = (y_pixel - frame_height / 2) / (frame_height / 2)

        # Calculate raw angles
        raw_pan = y_norm * (self.horizontal_fov / 2)
        raw_tilt = x_norm * (self.vertical_fov / 2)

        # Map pan angle from [-31.1, 31.1] to [0, 180]
        pan_angle = 90 + (raw_pan * 90 / (self.horizontal_fov / 2))

        # Map tilt angle considering the downward mounting
        tilt_angle = 90 - (raw_tilt * 90 / (self.vertical_fov / 2))

        # Clamp angles to valid servo range
        pan_angle = min(180, max(0, pan_angle))
        tilt_angle = min(180, max(0, tilt_angle))

        return pan_angle, tilt_angle

class PumpController:
    def __init__(self):
        self.state = 0
        self.last_toggle = 0
        self.last_activation_time = 0
        self.servo_stable_start = 0
        self.servo_stable_delay = 3  # 3 seconds delay for servo stabilization

    def activate(self, current_time):
        """Activate the pump after servo stabilization"""
        if self.servo_stable_start == 0:
            self.servo_stable_start = current_time
            return
        
        if current_time - self.servo_stable_start >= self.servo_stable_delay:
            self.state = 1
            self.last_activation_time = current_time
            print("Fire detected - Pump active after servo stabilization")
        else:
            print(f"Waiting for servo stabilization: {self.servo_stable_delay - (current_time - self.servo_stable_start):.1f}s")

    def deactivate(self):
        """Deactivate the pump"""
        self.state = 0
        self.servo_stable_start = 0
        print("No fire detected - Pump inactive")

    def update(self, fire_detected):
        """Update pump state based on fire detection"""
        current_time = time.time()
        if fire_detected:
            self.activate(current_time)
        else:
            self.deactivate()

def initialize_model():
    # Load YOLOv8 model with optimization
    model = YOLO("models/YOLOv10-FireSmoke-X.pt")
    model.conf = 0.6  # Increase confidence threshold
    model.iou = 0.5   # Increase IOU threshold
    return model

def setup_camera():
    cap = cv2.VideoCapture(2)
    # Lower resolution for Pi 3
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 5)  # Lower FPS
    return cap

def detect_fires(frame, model, processing_state):
    """Optimized fire detection for Raspberry Pi"""
    if time.time() - processing_state.get("last_process_time", 0) < 0.1:
        return None

    # Resize frame for faster processing
    frame_small = cv2.resize(frame, (320, 240))
    
    results = model(frame_small, verbose=False)
    current_fires = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.conf[0] > 0.6:  # Higher confidence threshold
                x1, y1, x2, y2 = box.xyxy[0]
                # Scale coordinates back to original frame size
                scale_x = frame.shape[1] / frame_small.shape[1]
                scale_y = frame.shape[0] / frame_small.shape[0]
                x1, x2 = x1 * scale_x, x2 * scale_x
                y1, y2 = y1 * scale_y, y2 * scale_y
                
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                fire_center_x = (x1 + x2) / 2
                fire_center_y = (y1 + y2) / 2
                current_fires.append((fire_center_x, fire_center_y))
                break

    processing_state["last_process_time"] = time.time()
    return current_fires[0] if current_fires else None

def monitor_resources():
    """Monitor system resources"""
    cpu_percent = psutil.cpu_percent()
    memory_percent = psutil.virtual_memory().percent
    return cpu_percent, memory_percent

def main():
    # Initialize components
    model = initialize_model()
    cap = setup_camera()
    angle_calculator = AngleCalculator()
    fire_tracker = FireTracker()
    arduino = initialize_arduino()
    pump_controller = PumpController()

    processing_state = {
        "detecting": True,
        "last_detection_time": 0,
        "frame_count": 0,
        "last_frame_time": time.time()
    }
    
    pan_angle, tilt_angle = 90, 90  # Start at center position
    frame_delay = 5.0  # 5 second delay between frames for Raspberry Pi
    frame_skip = 3     # Process every Nth frame
    frame_count = 0
    last_resource_check = time.time()
    resource_check_interval = 30  # Check resources every 30 seconds
    
    try:
        while True:
            current_time = time.time()
            
            # Resource monitoring
            if current_time - last_resource_check > resource_check_interval:
                cpu_percent, memory_percent = monitor_resources()
                print(f"CPU: {cpu_percent}%, Memory: {memory_percent}%")
                last_resource_check = current_time
                gc.collect()  # Manual garbage collection
            
            # Frame rate control
            if current_time - processing_state["last_frame_time"] < frame_delay:
                time.sleep(0.1)
                continue
            
            ret, frame = cap.read()
            if not ret:
                break

            # Frame skipping
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            processing_state["last_frame_time"] = current_time
            
            # Detect fire and calculate angles
            fire_coords = detect_fires(frame, model, processing_state)

            if fire_coords:
                # Update angles when fire is detected
                new_pan, new_tilt = angle_calculator.calculate_angles(
                    fire_coords[0], fire_coords[1], frame.shape[1], frame.shape[0]
                )
                if new_pan is not None and new_tilt is not None:
                    pan_angle, tilt_angle = new_pan, new_tilt
            
            # Update pump state based on fire detection
            pump_controller.update(fire_coords is not None)

            # Send parameters to Arduino
            if send_parameters(arduino, int(tilt_angle), int(pan_angle), False):
                status = "ON" if True else "OFF"
                print(f"Parameters sent - Pan: {pan_angle:.1f}°, Tilt: {tilt_angle:.1f}°, Pump: {status}")

            # Display information on frame
            text = f"Pan: {pan_angle:.1f}, Tilt: {tilt_angle:.1f}, Pump: {'ON' if True else 'OFF'}"
            cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow("Camera", frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pump_controller.deactivate()  # Ensure pump is off when exiting
        cap.release()
        cv2.destroyAllWindows()
        arduino.close()

if __name__ == "__main__":
    main()
