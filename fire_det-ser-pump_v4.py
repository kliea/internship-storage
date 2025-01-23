import cv2
from ultralytics import YOLO
import numpy as np
import time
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

def send_parameters(arduino, tilt_angle, pan_angle, pump_state):
    """
    Sends the servo angles and pump state to the Arduino.
    Returns True if parameters were accepted, False otherwise.
    """
    # Define valid ranges
    TILT_MIN, TILT_MAX = 70, 125
    PAN_MIN, PAN_MAX = 45, 135
    
    if (TILT_MIN <= tilt_angle <= TILT_MAX and 
        PAN_MIN <= pan_angle <= PAN_MAX and 
        pump_state in [0, 1]):
        command = f"{tilt_angle},{pan_angle},{pump_state}\n"
        arduino.write(command.encode())
        # Single sleep after write
        time.sleep(0.1)
        if arduino.in_waiting > 0 and arduino.readline().decode().strip() == "OK":
            return True
    return False

class AngleCalculator:
    def __init__(self, calibration_file='camera_calibration.npz', servo_calibration='servo_calibration.npz'):
#         # Define servo limits as class constants
#         self.TILT_MIN, self.TILT_MAX = 70, 125
#         self.PAN_MIN, self.PAN_MAX = 45, 135
#         # Load camera calibration
#         try:
#             with np.load(calibration_file) as calib_data:
#                 self.camera_matrix = calib_data['camera_matrix']
#                 self.dist_coeffs = calib_data['dist_coeffs']
#                 self.homography = calib_data.get('homography_matrix', None)
                
#                 if self.homography is None:
#                     print("Warning: No homography matrix found in calibration file")
#                     self.homography = np.eye(3)
#         except Exception as e:
#             print(f"Error loading camera calibration: {e}")
#             self.camera_matrix = np.eye(3)
#             self.dist_coeffs = np.zeros(5)
#             self.homography = np.eye(3)

#         # Load servo calibration
#         try:
#             with np.load(servo_calibration) as servo_data:
#                 self.grid_positions = servo_data['grid_positions']
#                 self.grid_angles = servo_data['grid_angles']
#         except Exception as e:
#             print(f"Error loading servo calibration: {e}")
#             # Default to linear mapping if calibration fails
#             self.grid_positions = None
#             self.grid_angles = None

#     def interpolate_angles(self, x_norm, y_norm):
#         """Interpolate servo angles based on normalized position (0-1)"""
#         if self.grid_positions is None or self.grid_angles is None:
#             # Fallback to simple linear mapping
#             servo1 = 70 + x_norm * 55  # Map 0-1 to 70-125 degrees (tilt)
#             servo2 = 45 + y_norm * 90   # Map 0-1 to 45-135 degrees (pan)
#             return servo1, servo2

#         # Find four nearest grid points
#         x_indices = np.searchsorted(np.sort(np.unique(self.grid_positions[:, 0])), x_norm)
#         y_indices = np.searchsorted(np.sort(np.unique(self.grid_positions[:, 1])), y_norm)
        
#         # Perform bilinear interpolation
#         weights = []
#         total_weight = 0
#         interpolated_angles = np.zeros(2)

#         for point, angle in zip(self.grid_positions, self.grid_angles):
#             distance = np.sqrt((point[0] - x_norm)**2 + (point[1] - y_norm)**2)
#             if distance < 0.001: 
#                 return tuple(angle)
#             weight = 1 / (distance + 0.0001)
#             weights.append(weight)
#             interpolated_angles += angle * weight
#             total_weight += weight

#         return tuple(interpolated_angles / total_weight)

#     def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
#         """Calculate tilt and pan angles for detected fire"""
#         try:
#             # Normalize pixel coordinates to 0-1 range
#             x_norm = x_pixel / frame_width
#             y_norm = y_pixel / frame_height
            
#             # Get interpolated angles (tilt, pan)
#             tilt_angle, pan_angle = self.interpolate_angles(x_norm, y_norm)
            
#             # Ensure angles stay within valid ranges (corrected min values)
#             tilt_angle = min(self.TILT_MAX, max(self.TILT_MIN, tilt_angle))
#             pan_angle = min(self.PAN_MAX, max(self.PAN_MIN, pan_angle)) 
            
#             print(f"Normalized position: ({x_norm:.2f}, {y_norm:.2f})")
#             print(f"Interpolated angles - Tilt: {tilt_angle:.1f}°, Pan: {pan_angle:.1f}°")
            
#             return tilt_angle, pan_angle

#         except Exception as e:
#             print(f"Error in angle calculation: {e}")
#             return None, None

class PumpController:
    def __init__(self):
        self.state = 0
        self.last_toggle = 0
        self.last_activation_time = 0
        self.servo_movement_start = 0
        self.servo_last_position = (100, 85)  # Initial servo position (tilt, pan)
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
    return cap

def detect_fires(frame, model, processing_state):
    color = (0, 0, 255)
    if time.time() - processing_state.get("last_process_time", 0) < 0.1:
        return None

    results = model(frame, verbose=False)
    for result in results:
        boxes = result.boxes.cpu()  # Move to CPU first
        for box in boxes:
            if box.conf[0] > 0.5:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                fire_center_x = (x1 + x2) / 2
                fire_center_y = (y1 + y2) / 2
                return (fire_center_x, fire_center_y)
    return None

def main():
    # Initialize components
    model = initialize_model()
    cap = setup_camera()        
    # try:
        #     with np.load(calibration_file) as calib_data:
        #         self.camera_matrix = calib_data['camera_matrix']
        #         self.dist_coeffs = calib_data['dist_coeffs']
        #         self.homography = calib_data.get('homography_matrix', None)
                
        #         if self.homography is None:
        #             print("Warning: No homography matrix found in calibration file")
        #             # Create identity homography if none exists
        #             self.homography = np.eye(3, dtype=np.float32)
        # except Exception as e:
        #     print(f"Error loading calibration file: {e}")
        #     # Set default values
        #     self.camera_matrix = np.eye(3)
        #     self.dist_coeffs = np.zeros(5)
        #     self.homography = np.eye(3)
            
        # # Adjust the maximum tilt angle and constraints for the angles
        # self.min_tilt = 45   # Minimum tilt angle for refined range
        # self.max_tilt = 130  # Adjusted maximum tilt for refined range
        # self.min_pan = 70  # Minimum pan angle
        # self.max_pan = 135  # Maximum pan angle
        # self.camera_height = 2000  # mm (height of camera from floor)
        # self.marker_forward_offset = 500  # 500mm (0.5m) forward offset
        # self.camera_position = (0.2, 0.2)  # Camera at ID 3 position
        # self.nozzle_position = (1.0, 1.5)  # ID 6 position (center)
        # self.nozzle_height = 2000  # mm (height of nozzle from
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