import serial
import time
import math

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

