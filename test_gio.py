import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import OrderedDict
import serial
import psutil
import gc

# Replace with your Arduino's port
arduino_port = "/dev/tty"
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
        raw_pan = x_norm * (self.horizontal_fov / 2)
        raw_tilt = y_norm * (self.vertical_fov / 2)

        # Map pan angle from [-31.1, 31.1] to [0, 180]
        pan_angle = 90 + (raw_pan)
        # Map tilt angle considering the downward mounting
        tilt_angle = 90 - (raw_tilt)
        # Clamp angles to valid servo range
        pan_angle = min(180, max(0, pan_angle))
        tilt_angle = min(180, max(0, tilt_angle))

        return pan_angle, tilt_angle


class PumpController:
    def __init__(self):
        self.state = 0
        self.last_toggle = 0
        self.last_activation_time = 0
        self.servo_start_position = None
        self.servo_stable_time = None
        self.servo_stable_threshold = 3  # 3 seconds for stability
        self.angle_tolerance = 2  # degrees tolerance for servo stability

    def check_servo_stability(self, current_pan, current_tilt, current_time):
        """Check if servos have stabilized at their position"""
        if self.servo_start_position is None:
            self.servo_start_position = (current_pan, current_tilt)
            self.servo_stable_time = current_time
            return False

        # Check if servos have moved significantly
        pan_diff = abs(current_pan - self.servo_start_position[0])
        tilt_diff = abs(current_tilt - self.servo_start_position[1])

        if pan_diff > self.angle_tolerance or tilt_diff > self.angle_tolerance:
            # Servos have moved, reset stability timer
            self.servo_start_position = (current_pan, current_tilt)
            self.servo_stable_time = current_time
            return False

        # Check if servos have been stable for long enough
        if current_time - self.servo_stable_time >= self.servo_stable_threshold:
            return True

        return False

    def activate(self, current_pan, current_tilt):
        """Activate the pump after servo stabilization"""
        current_time = time.time()

        if self.check_servo_stability(current_pan, current_tilt, current_time):
            self.state = 1
            self.last_activation_time = current_time
            print("Fire detected - Pump active after servo stabilization")
        else:
            time_left = max(
                0,
                self.servo_stable_threshold
                - (current_time - (self.servo_stable_time or current_time)),
            )
            print(f"Waiting for servo stabilization: {time_left:.1f}s")

    def deactivate(self):
        """Deactivate the pump and reset stability tracking"""
        self.state = 0
        self.servo_start_position = None
        self.servo_stable_time = None
        print("No fire detected - Pump inactive")

    def update(self, fire_detected, current_pan, current_tilt):
        """Update pump state based on fire detection and servo positions"""
        if fire_detected:
            self.activate(current_pan, current_tilt)
        else:
            self.deactivate()

    def get_state(self):
        """Return current pump state"""
        return self.state


def initialize_model():
    # Load YOLOv8 model with optimization
    model = YOLO("YOLOv10-FireSmoke-X.pt")
    model.conf = 0.6  # Increase confidence threshold
    model.iou = 0.5  # Increase IOU threshold
    return model


def setup_camera():
    cap = cv2.VideoCapture(2)
    # Lower resolution for Pi 3
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 5)  # Lower FPS
    return cap


def detect_fires(frame, model, processing_state):
    """Optimized fire detection for Raspberry Pi without display"""
    if time.time() - processing_state.get("last_process_time", 0) < 0.1:
        return None

    original_height, original_width = frame.shape[:2]
    target_width, target_height = 320, 240

    # Calculate scaling factors
    scale_x = original_width / target_width
    scale_y = original_height / target_height

    # Resize frame for faster processing
    frame_small = cv2.resize(frame, (target_width, target_height))

    results = model(frame_small, verbose=False)
    current_fires = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.conf[0] > 0.6:
                # Get coordinates in small frame
                x1, y1, x2, y2 = box.xyxy[0]

                # Calculate center in small frame
                center_x_small = (x1 + x2) / 2
                center_y_small = (y1 + y2) / 2

                # Scale back to original frame coordinates
                fire_center_x = center_x_small * scale_x
                fire_center_y = center_y_small * scale_y

                # Add scaled coordinates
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
        "last_frame_time": time.time(),
    }

    pan_angle, tilt_angle = 90, 90  # Start at center position
    frame_delay = 5.0  # 5 second delay between frames for Raspberry Pi
    frame_skip = 3  # Process every Nth frame
    frame_count = 0
    last_resource_check = time.time()
    resource_check_interval = 30  # Check resources every 30 seconds
    print("Code should be running")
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

            # Update pump state based on fire detection and current servo angles
            pump_controller.update(fire_coords is not None, pan_angle, tilt_angle)

            # Send parameters to Arduino
            if send_parameters(
                arduino, int(pan_angle), int(tilt_angle), pump_controller.get_state()
            ):
                status = "ON" if pump_controller.get_state() == 1 else "OFF"
                print(
                    f"Parameters sent - Pan: {pan_angle:.1f}°, Tilt: {tilt_angle:.1f}°, Pump: {status}"
                )
                text = f"Pan angle: {pan_angle}, tilt angle: {tilt_angle} pump on: {status}"
                cv2.putText(
                    frame,
                    text,
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    color=(255, 255, 255),
                    thickness=2,
                )
            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pump_controller.deactivate()  # Ensure pump is off when exiting
        cap.release()
        cv2.destroyAllWindows()
        arduino.close()


main()