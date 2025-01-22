import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
import cv2
from ultralytics import YOLO
import numpy as np
import time
import RPi.GPIO as GPIO
from collections import OrderedDict
import math
from picamera2 import Picamera2
from libcamera import controls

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
        # Camera specifications
        self.camera_width = 640
        self.camera_height = 480
        self.horizontal_fov = 62.2
        self.vertical_fov = 48.8
        
        # Room dimensions (floor-based)
        self.room_width = 3.0
        self.room_length = 2.0
        self.mount_height = 2.0
        
        # SG90 servo specifications
        self.min_duty_cycle = 2.5
        self.max_duty_cycle = 12.5
        self.pan_range = (-90, 90)
        self.tilt_range = (0, 90)

    def calculate_angles(self, x_pixel, y_pixel, frame_width, frame_height):
        # Convert pixel coordinates to real-world coordinates
        x_norm = (x_pixel - self.camera_width/2) / (self.camera_width/2)
        y_norm = (y_pixel - self.camera_height/2) / (self.camera_height/2)
        
        angle_x = x_norm * (self.horizontal_fov / 2)
        angle_y = y_norm * (self.vertical_fov / 2)
        
        x_meters = self.mount_height * math.tan(math.radians(angle_x))
        y_meters = self.mount_height * math.tan(math.radians(angle_y))
        
        pan_angle = math.degrees(math.atan2(x_meters, y_meters))
        
        distance = math.sqrt(x_meters**2 + y_meters**2)
        tilt_angle = math.degrees(math.atan2(self.mount_height, distance))
        
        pan_angle = max(self.pan_range[0], min(self.pan_range[1], pan_angle))
        tilt_angle = max(self.tilt_range[0], min(self.tilt_range[1], tilt_angle))
        
        return pan_angle, tilt_angle

    def angles_to_duty_cycle(self, pan_angle, tilt_angle):
        pan_dc = ((pan_angle + 90) / 180) * (self.max_duty_cycle - self.min_duty_cycle) + self.min_duty_cycle
        tilt_dc = (tilt_angle / 90) * (self.max_duty_cycle - self.min_duty_cycle) + self.min_duty_cycle
        return pan_dc, tilt_dc

# Servo GPIO setup
SERVO_PIN_X = 17  # Horizontal servo
SERVO_PIN_Y = 18  # Vertical servo

def setup_servos():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SERVO_PIN_X, GPIO.OUT)
    GPIO.setup(SERVO_PIN_Y, GPIO.OUT)
    
    pwm_x = GPIO.PWM(SERVO_PIN_X, 50)
    pwm_y = GPIO.PWM(SERVO_PIN_Y, 50)
    
    pwm_x.start(7.5) 
    pwm_y.start(7.5)
    
    return pwm_x, pwm_y

def move_servos(pwm_x, pwm_y, x_error, y_error, servo_controller, frame_width, frame_height):
    target_x = (frame_width/2) - x_error
    target_y = (frame_height/2) - y_error
    
    pan_angle, tilt_angle = servo_controller.calculate_angles(target_x, target_y, frame_width, frame_height)
    pan_dc, tilt_dc = servo_controller.angles_to_duty_cycle(pan_angle, tilt_angle)
    
    current_x = pwm_x._duty_cycle if hasattr(pwm_x, '_duty_cycle') else 7.5
    current_y = pwm_y._duty_cycle if hasattr(pwm_y, '_duty_cycle') else 7.5
    
    smoothing = 0.2
    new_x = current_x + (pan_dc - current_x) * smoothing
    new_y = current_y + (tilt_dc - current_y) * smoothing
    
    pwm_x._duty_cycle = new_x
    pwm_y._duty_cycle = new_y
    pwm_x.ChangeDutyCycle(new_x)
    pwm_y.ChangeDutyCycle(new_y)
    time.sleep(0.02)

def initialize_model():
    model = YOLO('YOLOv10-FireSmoke-X.pt')
    return model

def process_frame(frame, model, pwm_x, pwm_y, fire_tracker, servo_controller):
    height, width = frame.shape[:2]
    center_x = width // 2
    center_y = height // 2
    
    results = model(frame)
    current_fires = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0]
            cls = box.cls[0]
            
            if conf > 0.5:
                fire_center_x = (x1 + x2) / 2
                fire_center_y = (y1 + y2) / 2
                current_fires.append((fire_center_x, fire_center_y))
                
                cv2.rectangle(frame, 
                            (int(x1), int(y1)), 
                            (int(x2), int(y2)), 
                            (0, 255, 255), 2)
    
    first_fire = fire_tracker.update_fires(current_fires)
    
    if first_fire:
        fire_center_x, fire_center_y = first_fire
        
        x_error = center_x - fire_center_x
        y_error = -(center_y - fire_center_y)
        
        move_servos(pwm_x, pwm_y, x_error, y_error, servo_controller, width, height)
        
        cv2.circle(frame, (int(fire_center_x), int(fire_center_y)), 
                    10, (0, 0, 255), -1)
        cv2.putText(frame, 'First Fire', 
                    (int(fire_center_x), int(fire_center_y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    
    return frame

def initialize_camera():
   # Try initializing the camera
    cap = cv2.VideoCapture(1)  # 0 is usually the first camera

    if not cap.isOpened():
        print("Error: Could not open camera.")
        exit()
    return cap

    
def main():
    # Initialize camera
    cap = initialize_camera()

    # Initialize model, servos, and fire tracker
    model = initialize_model()
    pwm_x, pwm_y = setup_servos()
    fire_tracker = FireTracker()
    servo_controller = ServoController()
    
    try:
        while True:
            # Capture frame from cv2
            ret, frame = cap.read()
            if not ret:
                print("Error: Can't receive frame (stream end?).")
                break
            # Rotate frame 180 degrees for ceiling perspective
            frame = cv2.rotate(frame, cv2.ROTATE_180)
            
            processed_frame = process_frame(frame, model, pwm_x, pwm_y, 
                                          fire_tracker, servo_controller)
            print("Camera should be shown")
            cv2.imshow('Camera', processed_frame)
            print("Cv2 camera imshow is done")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        # Clean up
        cv2.destroyAllWindows()
        pwm_x.stop()
        pwm_y.stop()
        GPIO.cleanup()
        cap.release()

if __name__ == "__main__":
    main()
