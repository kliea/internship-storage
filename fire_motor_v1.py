import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import OrderedDict
import serial

# Replace with your Arduino's port
arduino_port = "/dev/ttyUSB0"
baud_rate = 9600

# Initialize the connection to the Arduino
arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
time.sleep(2)  # Wait for Arduino to initialize

def set_servo_angles(angle1, angle2):
    """
    Sends commands to set the angles of two servos on the Arduino.
    :param angle1: Angle for the first servo (0 to 180 degrees)
    :param angle2: Angle for the second servo (0 to 180 degrees)
    """
    angle1 += 90
    angle2 += 90 
    if 0 <= angle1 <= 180 and 0 <= angle2 <= 180:
        command = f"{angle1},{angle2}\n"  # Format the angles as comma-separated
        arduino.write(command.encode())  # Send angles as a string
        time.sleep(0.2)  # Allow time for Arduino to respond
        while arduino.in_waiting > 0:  # Check if data is available
            response = arduino.readline().decode().strip()
            if response == "OK":
                print(f"Servos set to {angle1} and {angle2} degrees.")
            elif response == "ERR":
                print("Invalid angle received by Arduino.")
            else:
                print(f"Unexpected response: {response}")
    else:
        print("Invalid angles. Each must be between 0 and 180.")



class FireTracker:
    def __init__(self):
        self.fires = OrderedDict()  # Format: {fire_id: (timestamp, coordinates)}
        self.next_id = 0
    
    def update_fires(self, current_fires):
        current_time = time.time()
        # Remove old fires (more than 2 seconds without update)
        self.fires = OrderedDict({k:v for k,v in self.fires.items() 
                                if current_time - v[0] < 2})
        
        for fire_coords in current_fires:
            if not self.fires:  # If no existing fires, add as new
                self.fires[self.next_id] = (current_time, fire_coords)
                self.next_id += 1
        
        # Return coordinates of the earliest detected fire
        return self.fires[next(iter(self.fires))][1] if self.fires else None

class AngleCalculator:
    def __init__(self):
        # Camera specifications
        self.camera_width = 640    
        self.camera_height = 480   
        self.horizontal_fov = 62.2 
        self.vertical_fov = 48.8   
        
        # Room dimensions (floor-based)
        self.room_width = 3.0   
        self.room_length = 2.0  
        self.mount_height = 2.0  

    def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
        # Convert pixel coordinates to angles directly from camera's fixed perspective
        x_norm = (x_pixel - frame_width/2) / (frame_width/2)
        y_norm = (y_pixel - frame_height/2) / (frame_height/2)
        
        # Calculate pan and tilt angles relative to camera's fixed position
        pan_angle = x_norm * (self.horizontal_fov / 2)
        tilt_angle = y_norm * (self.vertical_fov / 2)
        
        # Adjust tilt angle to account for downward mounting
        tilt_angle = 90 - tilt_angle  # 90 degrees is straight down
        
        return pan_angle, tilt_angle

def initialize_model():
    # Load YOLOv8 model with optimization
    model = YOLO('models/YOLOv10-FireSmoke-X.pt')
    model.conf = 0.5  # Increase confidence threshold
    return model

def setup_camera():
    cap = cv2.VideoCapture(0)
    # Reduce resolution for faster processing
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    # Reduce frame rate
    cap.set(cv2.CAP_PROP_FPS, 15)
    return cap

def detect_fires(frame, model, processing_state):
    """Handle only fire detection logic"""
    if time.time() - processing_state.get('last_process_time', 0) < 0.1:
        return None
        
    results = model(frame, verbose=False)
    current_fires = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.conf[0] > 0.5:
                x1, y1, x2, y2 = box.xyxy[0]
                fire_center_x = (x1 + x2) / 2
                fire_center_y = (y1 + y2) / 2
                current_fires.append((fire_center_x, fire_center_y))
                break  # Only get the first fire detected
    
    processing_state['last_process_time'] = time.time()
    return current_fires[0] if current_fires else None

def main():
    # Initialize components
    model = initialize_model()
    cap = setup_camera()
    angle_calculator = AngleCalculator()
    
    processing_state = {
        'detecting': True,
        'last_detection_time': 0,
        'frame_count': 0
    }
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames for better performance
            processing_state['frame_count'] += 1
            if processing_state['frame_count'] % 2 != 0:
                continue
            
            frame = cv2.resize(frame, (320, 240))
            
            # Detect fire and calculate angles
            fire_coords = detect_fires(frame, model, processing_state)
            if fire_coords:
                pan_angle, tilt_angle = angle_calculator.calculate_angles(
                    fire_coords[0], fire_coords[1],
                    frame.shape[1], frame.shape[0]
                )
                print(f"Required angles - Pan: {pan_angle:.2f}°, Tilt: {tilt_angle:.2f}°")
                set_servo_angles(int(pan_angle), int(tilt_angle))
            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()

if __name__ == "__main__":
    main()
