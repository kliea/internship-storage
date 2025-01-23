 # try:
    #     arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
    #     print(f"Connected to {arduino_port} at {baud_rate} baud.")
    #     time.sleep(2)  # Wait for Arduino to initialize
    #     if not arduino.is_open:
    #         print(f"Failed to open port {arduino_port}")
    #         exit(1)
    #     return arduino
    # except Exception as e:
    #     print(f"Error initializing serial connection: {e}")
    #     exit(1)