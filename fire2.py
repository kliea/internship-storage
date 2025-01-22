import cv2
from ultralytics import YOLO
import numpy as np
import time
import serial
from collections import OrderedDict
from threading import Thread, Lock
import queue

# Arduino setup
arduino_port = "/dev/ttyUSB0"  # Replace with your Arduino's port
baud_rate = 9600
arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
time.sleep(2)  # Wait for Arduino to initialize

def set_servo_angles(tilt, pan):
    """
    Sends commands to set the angles of two servos on the Arduino.
    :param tilt: Angle for the first servo (0 to 180 degrees)
    :param pan: Angle for the second servo (0 to 180 degrees)
    """
    if 0 <= tilt <= 180 and 0 <= pan <= 180:
        command = f"{tilt},{pan}\n"  # Format the angles as comma-separated
        arduino.write(command.encode())  # Send angles as a string
        time.sleep(0.2)  # Allow time for Arduino to respond
        while arduino.in_waiting > 0:  # Check if data is available
            response = arduino.readline().decode().strip()
            if response == "OK":
                print(f"Servos set to {tilt} and {pan} degrees.")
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

class ServoController:
    def __init__(self):
        # Camera specifications (unchanged)
        self.camera_width = 640    
        self.camera_height = 480   
        self.horizontal_fov = 62.2 
        self.vertical_fov = 48.8   
        
        # Room dimensions (floor-based)
        self.room_width = 3.0   
        self.room_length = 2.0  
        self.mount_height = 2.0  
        
        # Servo specifications (unchanged)
        self.min_duty_cycle = 2.5   
        self.max_duty_cycle = 12.5  
        self.pan_range = (-90, 90)  
        self.tilt_range = (0, 90)   

    def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
        # Convert pixel coordinates to angles directly from camera's fixed perspective
        x_norm = (x_pixel - frame_width/2) / (frame_width/2)
        y_norm = (y_pixel - frame_height/2) / (frame_height/2)
        
        # Calculate pan and tilt angles relative to camera's fixed position
        pan_angle = x_norm * (self.horizontal_fov / 2)
        tilt_angle = y_norm * (self.vertical_fov / 2)
        
        # Adjust tilt angle to account for downward mounting
        tilt_angle = 90 - tilt_angle  # 90 degrees is straight down
        
        # Constrain angles to servo limits
        pan_angle = max(self.pan_range[0], min(self.pan_range[1], pan_angle))
        tilt_angle = max(self.tilt_range[0], min(self.tilt_range[1], tilt_angle))
        
        return pan_angle, tilt_angle

    def angles_to_duty_cycle(self, pan_angle, tilt_angle):
        # Convert pan angle (-90 to 90) to duty cycle
        pan_dc = ((pan_angle + 90) / 180) * (self.max_duty_cycle - self.min_duty_cycle) + self.min_duty_cycle
        
        # Convert tilt angle (0 to 90) to duty cycle
        # Note: 90 degrees points straight down, 0 degrees points horizontal
        tilt_dc = (tilt_angle / 90) * (self.max_duty_cycle - self.min_duty_cycle) + self.min_duty_cycle
        
        return pan_dc, tilt_dc

def initialize_model():
    model = YOLO('./models/YOLOv10-FireSmoke-X.pt')
    model.conf = 0.5
    return model

def setup_camera():
    cap = cv2.VideoCapture(0)
    # Reduce resolution for faster processing
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    # Reduce frame rate
    cap.set(cv2.CAP_PROP_FPS, 15)
    return cap

class FrameProcessor(Thread):
    def __init__(self, model, frame_queue, result_queue):
        Thread.__init__(self)
        self.model = model
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.running = True

    def run(self):
        while self.running:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                results = self.model(frame, verbose=False)  # Disable verbose output
                self.result_queue.put((frame, results))


def process_frame(frame, model, fire_tracker, servo_controller, processing_state):
    # Resize frame for faster processing if needed
    frame = cv2.resize(frame, (320, 240))
    
    height, width = frame.shape[:2]
    center_x = width // 2
    center_y = height // 2

    if processing_state['detecting']:
        # Skip frames if processing is taking too long
        if time.time() - processing_state.get('last_process_time', 0) < 0.1:
            return frame
            
        results = model(frame, verbose=False)
        current_fires = []
        
        # Process results without any visualization
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = box.conf[0]
                
                if conf > 0.5:
                    fire_center_x = (x1 + x2) / 2
                    fire_center_y = (y1 + y2) / 2
                    current_fires.append((fire_center_x, fire_center_y))
        
        processing_state['last_process_time'] = time.time()
        
        if current_fires:
            processing_state['fire_coords'] = current_fires[0]
            processing_state['detecting'] = False
            processing_state['moving_servo'] = True
            processing_state['last_detection_time'] = time.time()
    
    if processing_state['moving_servo'] and processing_state['fire_coords']:
        fire_center_x, fire_center_y = processing_state['fire_coords']
        x_error = center_x - fire_center_x
        y_error = center_y - fire_center_y
        pan_angle, tilt_angle = servo_controller.calculate_angles(fire_center_x, fire_center_y, width, height)
        tilt_value, pan_value = servo_controller.angles_to_servo_values(pan_angle, tilt_angle)
        set_servo_angles(tilt_value, pan_value)
        if abs(x_error) < 10 and abs(y_error) < 10:
            processing_state['moving_servo'] = False
            processing_state['detecting'] = True

    return frame

def main():
    model = initialize_model()
    cap = setup_camera()
    fire_tracker = FireTracker()
    servo_controller = ServoController()

    processing_state = {
        'detecting': True,
        'moving_servo': False,
        'fire_coords': None,
        'last_process_time': 0,
    }

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            process_frame(frame, model, fire_tracker, servo_controller, processing_state)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        arduino.close()

if __name__ == "__main__":
    main()
