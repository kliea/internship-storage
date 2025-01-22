# **Arduino Servo and Pump Controller Documentation**

This program allows you to control two servo motors and a pump using commands sent through the Arduino Serial Monitor or any serial communication interface. The system reads commands, adjusts the servo motors to specified angles, and turns the pump on or off based on your inputs.

---

## **How It Works**

1. **Servo Motors**:

   - Two servo motors are connected to the Arduino.
   - You can specify angles between `0°` and `180°` for each servo.

2. **Pump Control**:

   - The pump is connected to a specific digital pin.
   - It can be turned **ON** (`1`) or **OFF** (`0`).

3. **Communication**:

   - Commands are sent via serial communication in the following format:
     ```
     angle1,angle2,pumpState
     ```
     - `angle1`: Desired angle for Servo 1 (0 to 180).
     - `angle2`: Desired angle for Servo 2 (0 to 180).
     - `pumpState`: `1` to turn the pump ON, `0` to turn it OFF.
     - Example Command: `90,45,1`
       - Servo 1 moves to 90°, Servo 2 moves to 45°, and the pump turns ON.

4. **Error Handling**:

   - The program checks if your input follows the correct format and values.
   - If the input is invalid, it responds with `ERR`.

5. **Success Response**:
   - When the command is executed successfully, the program responds with `OK`.

---

## **Pin Connections**

- **Servo 1**: Connect to pin `9` on the Arduino.
- **Servo 2**: Connect to pin `10` on the Arduino.
- **Pump**: Connect the control pin to pin `7` on the Arduino.

---

## **Code Explanation**

### **Setup Phase**

The `setup` function initializes the components:

- Attach Servo 1 to pin `9` and Servo 2 to pin `10`.
- Configure the pump control pin (`7`) as an output.
- Start the serial communication at `9600` baud rate for sending and receiving data.

### **Main Loop**

The `loop` function continuously checks for incoming serial commands:

1. **Read Command**: Wait for input from the Serial Monitor.

   - Read the command string until a newline character (`\n`).
   - Trim unnecessary spaces.

2. **Parse Command**: Break the input into three parts using commas as separators.

   - `angle1` for Servo 1, `angle2` for Servo 2, and `pumpState` for the pump.

3. **Validate Input**: Ensure that:

   - Servo angles are within the range `0-180`.
   - Pump state is either `0` or `1`.

4. **Execute Actions**:

   - Move the servos to their specified angles.
   - Turn the pump ON (`HIGH`) or OFF (`LOW`).

5. **Respond**:
   - If everything is valid, respond with `OK`.
   - If there’s an error, respond with `ERR`.

---

## **Code Walkthrough**

```cpp
#include <Servo.h> // Library to control servo motors

Servo servo1; // Object to control Servo 1
Servo servo2; // Object to control Servo 2

int pumpPin = 7; // Pin controlling the pump

void setup() {
  servo1.attach(9); // Attach Servo 1 to pin 9
  servo2.attach(10); // Attach Servo 2 to pin 10
  pinMode(pumpPin, OUTPUT); // Set the pump pin as an output
  Serial.begin(9600); // Start serial communication
}

void loop() {
  if (Serial.available() > 0) { // Check if a command is available
    String input = Serial.readStringUntil('\n'); // Read the command
    input.trim(); // Remove unnecessary spaces

    // Split command into parts
    int comma1 = input.indexOf(','); // Find the first comma
    int comma2 = input.lastIndexOf(','); // Find the last comma

    if (comma1 == -1 || comma2 == -1 || comma1 == comma2) {
      Serial.println("ERR"); // Invalid format
      return;
    }

    // Extract values
    String servo1Str = input.substring(0, comma1);
    String servo2Str = input.substring(comma1 + 1, comma2);
    String pumpStr = input.substring(comma2 + 1);

    // Convert to integers
    int servo1Angle = servo1Str.toInt();
    int servo2Angle = servo2Str.toInt();
    int pumpState = pumpStr.toInt();

    // Validate values
    if (servo1Angle < 0 || servo1Angle > 180 || servo2Angle < 0 || servo2Angle > 180 || (pumpState != 0 && pumpState != 1)) {
      Serial.println("ERR"); // Invalid values
      return;
    }

    // Execute commands
    servo1.write(servo1Angle); // Move Servo 1
    servo2.write(servo2Angle); // Move Servo 2
    digitalWrite(pumpPin, pumpState == 1 ? HIGH : LOW); // Control pump

    Serial.println("OK"); // Success
  }
}
```

---

## **Usage Example**

1. Open the Arduino Serial Monitor.
2. Set the baud rate to `9600`.
3. Enter a command like `90,45,1` and press **Send**.
   - Servo 1 moves to 90°.
   - Servo 2 moves to 45°.
   - The pump turns ON.

If the command is invalid, you'll see `ERR`. Otherwise, you'll see `OK`.
