import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import OrderedDict
import serial
import json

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
    Sends the servo angles and pump state to the Arduino as a single command.
    """
    if 0 <= servo1 <= 180 and 0 <= servo2 <= 180 and pump_state in [0, 1]:
        command = f"{servo1},{servo2},{pump_state}\n"
        print(f"Sending parameters: {command.strip()}")
        arduino.write(command.encode())
        time.sleep(0.2)
        while arduino.in_waiting > 0:
            response = arduino.readline().decode().strip()
            print(f"Arduino response: {response}")
            if response == "OK":
                print(f"Parameters accepted: Servo1={servo1}, Servo2={servo2}, Pump={'on' if pump_state == 1 else 'off'}.")
            elif response == "ERR":
                print("Arduino received invalid parameters.")
            else:
                print(f"Unexpected response: {response}")
    else:
        print("Invalid parameters. Servo angles must be between 0-180, and pump state must be 0 or 1.")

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

    def is_fire_centered(self, servo2, servo1, tolerance=15):
        """Check if the fire is centered within tolerance degrees"""
        if not self.fires:
            return False
        return abs(servo2 - 90) <= tolerance and abs(servo1 - 90) <= tolerance

class AngleCalculator:
    def __init__(self, calibration_file='camera_calibration.npz'):
        # Load calibration data from .npz file
        try:
            with np.load(calibration_file) as calib_data:
                self.camera_matrix = calib_data['camera_matrix']
                self.dist_coeffs = calib_data['dist_coeffs']
                self.homography = calib_data.get('homography_matrix', None)
                
                if self.homography is None:
                    print("Warning: No homography matrix found in calibration file")
                    # Create identity homography if none exists
                    self.homography = np.eye(3, dtype=np.float32)
        except Exception as e:
            print(f"Error loading calibration file: {e}")
            # Set default values
            self.camera_matrix = np.eye(3)
            self.dist_coeffs = np.zeros(5)
            self.homography = np.eye(3)
            
        # Adjust the maximum tilt angle and constraints for the angles
        self.min_tilt = 45   # Minimum tilt angle for refined range
        self.max_tilt = 130  # Adjusted maximum tilt for refined range
        self.min_pan = 70  # Minimum pan angle
        self.max_pan = 135  # Maximum pan angle
        self.camera_height = 2000  # mm (height of camera from floor)
        self.marker_forward_offset = 500  # 500mm (0.5m) forward offset
        self.camera_position = (0.2, 0.2)  # Camera at ID 3 position
        self.nozzle_position = (1.0, 1.5)  # ID 6 position (center)
        self.nozzle_height = 2000  # mm (height of nozzle from floor)

    def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
        """Calculate pan and tilt angles for detected fire relative to nozzle position"""
        try:
            # Get the point in original image coordinates
            point = np.array([[[x_pixel, y_pixel]]], dtype=np.float32)
            
            # Transform to real-world coordinates (in meters)
            real_world = cv2.perspectiveTransform(point, self.homography)
            x_real, y_real = real_world[0][0]
            
            # Convert coordinates to millimeters and scale properly
            x_real *= 1000  # Convert to mm
            y_real *= 1000  # Convert to mm
            
            # Calculate relative position from nozzle (in mm)
            dx = x_real - (self.nozzle_position[0] * 1000)  # Distance in X from nozzle
            dy = y_real - (self.nozzle_position[1] * 1000)  # Distance in Y from nozzle
            
            # Calculate ground plane distance for tilt
            ground_distance = np.sqrt(dx*dx + dy*dy)
            
            # Calculate pan angle (horizontal plane)
            servo2 = np.degrees(np.arctan2(dy, dx))
            servo2 = np.clip(servo2, self.min_pan, self.max_pan)  # Constrain to min/max pan
            
            # Calculate tilt angle (vertical plane)
            servo1 = np.degrees(np.arctan2(self.nozzle_height, ground_distance))
            servo1 = np.clip(servo1, self.min_tilt, self.max_tilt)  # Constrain tilt within range
            
            print(f"\nTarget coordinates (mm): ({x_real:.0f}, {y_real:.0f})")
            print(f"Relative to nozzle: dx={dx:.0f}mm, dy={dy:.0f}mm")
            print(f"Ground distance: {ground_distance:.0f}mm")
            print(f"Pan angle (min={self.min_pan}° max={self.max_pan}°): {servo2:.1f}°")
            print(f"Tilt angle (min={self.min_tilt}° max={self.max_tilt}°): {servo1:.1f}°")
            
            return servo2, servo1

        except Exception as e:
            print(f"Error in coordinate transformation: {e}")
            return None, None

class PumpController:
    def __init__(self):
        self.state = 0
        self.last_toggle = 0
        self.last_activation_time = 0
        self.servo_movement_start = 0
        self.servo_last_position = (90, 90)  # Initial servo position (pan, tilt)
        self.consecutive_detections = 0
        self.consecutive_non_detections = 0
        self.min_detections = 1  # Require 3 consecutive detections
        self.min_non_detections = 5  # Require 5 consecutive non-detections
        self.last_state_change = time.time()
        
    def should_activate(self, current_servos):
        """Check if pump should activate based on servo stabilization and timing"""
        current_time = time.time()
        
        # Prevent rapid state changes
        if current_time - self.last_state_change < 2:
            return self.state == 1
            
        # If servos have moved, reset the timer
        if current_servos != self.servo_last_position:
            self.servo_movement_start = current_time
            self.servo_last_position = current_servos
            return False
            
        # Wait 2 seconds after servos stop moving
        return (current_time - self.servo_movement_start) >= 0

    def activate(self):
        """Activate the pump"""
        self.state = 1
        self.last_activation_time = time.time()
        print("Fire detected - Pump active")

    def deactivate(self):
        """Deactivate the pump"""
        self.state = 0
        print("No fire detected - Pump inactive")

    def get_state(self):
        """Return current pump state"""
        return self.state

    def update(self, fire_detected):
        """Update pump state based on fire detection with consecutive checks"""
        current_time = time.time()
        
        if fire_detected:
            self.consecutive_detections += 1
            self.consecutive_non_detections = 0
        else:
            self.consecutive_detections = 0
            self.consecutive_non_detections += 1
            
        # Activate pump only after multiple consecutive detections
        if self.consecutive_detections >= self.min_detections and self.state == 0:
            self.state = 1
            self.last_state_change = current_time
            print("Fire confirmed - Pump activated")
            
        # Deactivate pump only after multiple consecutive non-detections
        elif self.consecutive_non_detections >= self.min_non_detections and self.state == 1:
            self.state = 0
            self.last_state_change = current_time
            print("No fire confirmed - Pump deactivated")

def initialize_model():
    # Load YOLOv8 model with optimization
    model = YOLO("models/YOLOv10-FireSmoke-X.pt")
    model.conf = 0.5
    return model

def setup_camera():
    cap = cv2.VideoCapture(2)
    # Reduce frame rate
    cap.set(cv2.CAP_PROP_FPS, 15)
    return cap

def detect_fires(frame, model, processing_state):
    color = (0, 0, 255)
    if time.time() - processing_state.get("last_process_time", 0) < 0.1:
        return None

    results = model(frame, verbose=False)
    current_fires = []
    
    for result in results:
        boxes = result.boxes.cpu()  # Move to CPU first
        for box in boxes:
            if box.conf[0] > 0.5:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  # Move to CPU and convert to numpy
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                fire_center_x = (x1 + x2) / 2
                fire_center_y = (y1 + y2) / 2
                current_fires.append((fire_center_x, fire_center_y))
                break  # Only get the first fire detected

    processing_state["last_process_time"] = time.time()
    return current_fires[0] if current_fires else None

def main():
    # Initialize components
    model = initialize_model()
    cap = setup_camera()
    angle_calculator = AngleCalculator()
    arduino = initialize_arduino()
    pump_controller = PumpController()

    processing_state = {
        "last_detection_time": 0
    }
    
    tilt_angle, pan_angle = 100, 85  # Initial position
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_height, frame_width = frame.shape[:2]

            # Detect fire and calculate angles
            fire_coords = detect_fires(frame, model, processing_state)
            current_time = time.time()

            if fire_coords:
                new_tilt, new_pan = angle_calculator.calculate_angles(
                    fire_coords[0], fire_coords[1], frame_width, frame_height
                )
                if new_tilt is not None and new_pan is not None:
                    tilt_angle, pan_angle = new_tilt, new_pan
                
                if pump_controller.should_activate((tilt_angle, pan_angle)):
                    pump_controller.update(True)
            else:
                pump_controller.update(False)

            # Send parameters to Arduino and handle response
            if send_parameters(arduino, int(tilt_angle), int(pan_angle), pump_controller.get_state()):
                status = "ON" if pump_controller.get_state() == 1 else "OFF"
                print(f"Parameters sent - Tilt: {tilt_angle:.1f}°, Pan: {pan_angle:.1f}°, Pump: {status}")
            else:
                print("Failed to send parameters to Arduino")
                time.sleep(0.1)

            # Display information on frame
            text = f"Tilt: {tilt_angle:.1f}, Pan: {pan_angle:.1f}, Pump: {'ON' if pump_controller.get_state() == 1 else 'OFF'}"
            cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Consecutive detections: {pump_controller.consecutive_detections}", 
                        (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Consecutive non-detections: {pump_controller.consecutive_non_detections}", 
                        (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Camera", frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pump_controller.deactivate()
        cap.release()
        cv2.destroyAllWindows()
        arduino.close()

if __name__ == "__main__":
    main()