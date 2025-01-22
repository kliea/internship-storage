import serial
import time

# Replace with your Arduino's port
arduino_port = "/dev/ttyUSB0"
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

try:
    while True:
        tilt = int(input("Enter angle for Servo 1 (0-180): "))
        pan = int(input("Enter angle for Servo 2 (0-180): "))
        set_servo_angles(tilt, pan)
except KeyboardInterrupt:
    print("Exiting...")
finally:
    arduino.close()
