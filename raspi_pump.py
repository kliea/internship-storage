import serial
import time

# Replace with your Arduino's port
arduino_port = "/dev/ttyUSB0"
baud_rate = 9600

arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
time.sleep(2)  # Wait for Arduino to initialize

def control_pump(state):
    """
    Sends a command to control the pump state.
    :param state: 1 to turn the pump on, 0 to turn it off
    """
    if state in [0, 1]:
        command = f"{state}\n"  # Format the state as a string
        arduino.write(command.encode())  # Send the command to Arduino
        time.sleep(0.2)  # Allow time for Arduino to respond
        while arduino.in_waiting > 0:  # Check if data is available
            response = arduino.readline().decode().strip()
            if response == "OK":
                print(f"Pump turned {'on' if state == 1 else 'off'}.")
            elif response == "ERR":
                print("Invalid state received by Arduino.")
            else:
                print(f"Unexpected response: {response}")
    else:
        print("Invalid state. Must be 0 or 1.")

try:
    while True:
        state_input = input("Enter pump state (0 for off, 1 for on): ").strip()
        if state_input.isdigit():
            state = int(state_input)
            control_pump(state)
        else:
            print("Invalid input. Please enter 0 or 1.")
except KeyboardInterrupt:
    print("Exiting...")
finally:
    arduino.close()
