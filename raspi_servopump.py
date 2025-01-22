import serial
import time

# Replace with your Arduino's port
arduino_port = "/dev/ttyUSB0"
baud_rate = 9600

try:
    arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
    print(f"Connected to {arduino_port} at {baud_rate} baud.")
    time.sleep(2)  # Wait for Arduino to initialize
    if not arduino.is_open:
        print(f"Failed to open port {arduino_port}")
        exit(1)
except Exception as e:
    print(f"Error initializing serial connection: {e}")
    exit(1)

def send_parameters(servo1, servo2, pump_state):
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

try:
    while True:
        # Get user input for Servo 1 and Servo 2 angles and Pump state
        servo1 = int(input("Enter angle for Servo 1 (0-180): "))
        servo2 = int(input("Enter angle for Servo 2 (0-180): "))
        pump_state = int(input("Enter pump state (0 for off, 1 for on): "))

        # Send parameters to Arduino
        send_parameters(servo1, servo2, pump_state)
except KeyboardInterrupt:
    print("Exiting... Closing the serial connection.")
finally:
    print("Closing connection.")
    arduino.close()
