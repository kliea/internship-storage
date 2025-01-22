import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import OrderedDict


class FireTracker:
    def __init__(self):
        self.fires = (
            OrderedDict()
        )  # Format: {fire_id: (timestamp, coordinates, consecutive_detections)}
        self.next_id = 0
        self.MIN_CONSECUTIVE_DETECTIONS = 3  # Require 3 consecutive detections
        self.DETECTION_THRESHOLD = 0.7  # Higher confidence threshold
        self.MAX_MOVEMENT = 50  # Maximum allowed movement between frames

    def calculate_distance(self, coord1, coord2):
        return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)

    def update_fires(self, current_fires, confidences):
        current_time = time.time()
        # Remove old fires (more than 1 second without update)
        self.fires = OrderedDict(
            {k: v for k, v in self.fires.items() if current_time - v[0] < 1}
        )

        # Filter out low confidence detections
        confident_fires = [
            (coord, conf)
            for coord, conf in zip(current_fires, confidences)
            if conf > self.DETECTION_THRESHOLD
        ]

        updated_fires = OrderedDict()

        for coord, conf in confident_fires:
            matched = False

            # Try to match with existing fires
            for fire_id, (
                last_time,
                last_coord,
                consecutive_count,
            ) in self.fires.items():
                if self.calculate_distance(coord, last_coord) < self.MAX_MOVEMENT:
                    consecutive_count += 1
                    updated_fires[fire_id] = (current_time, coord, consecutive_count)
                    matched = True
                    break

            # If no match found, create new fire
            if not matched:
                self.fires[self.next_id] = (current_time, coord, 1)
                self.next_id += 1

        self.fires = updated_fires

        # Return the earliest fire that has enough consecutive detections
        for fire_id, (timestamp, coords, consecutive_count) in self.fires.items():
            if consecutive_count >= self.MIN_CONSECUTIVE_DETECTIONS:
                return coords, consecutive_count
        return None, 0


def initialize_model():
    # Load YOLOv8 model
    model = YOLO("models/YOLOv10-FireSmoke-X.pt")  # Load the smallest YOLOv8 model
    return model


def process_frame(frame, model, fire_tracker):
    results = model(frame)
    current_fires = []
    confidences = []

    # Process results
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Convert CUDA tensors to CPU before converting to numpy
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = box.cls[0].cpu().numpy()

            if conf > 0.5:
                fire_center_x = (x1 + x2) / 2
                fire_center_y = (y1 + y2) / 2
                current_fires.append((fire_center_x, fire_center_y))
                confidences.append(conf)

                # Draw all potential fires in yellow (low opacity)
                cv2.rectangle(
                    frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 1
                )

    # Get the first confirmed fire
    first_fire, consecutive_count = fire_tracker.update_fires(
        current_fires, confidences
    )

    if first_fire:
        fire_center_x, fire_center_y = first_fire

        # Highlight the confirmed fire in red, with thickness based on confidence
        thickness = min(consecutive_count, 5)  # Cap thickness at 5
        cv2.circle(
            frame, (int(fire_center_x), int(fire_center_y)), 10, (0, 0, 255), thickness
        )
        cv2.putText(
            frame,
            f"Confirmed Fire ({consecutive_count})",
            (int(fire_center_x), int(fire_center_y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

    return frame


def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    # Initialize model and fire tracker
    model = initialize_model()
    fire_tracker = FireTracker()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame with fire tracking
            processed_frame = process_frame(frame, model, fire_tracker)
            cv2.imshow("Fire Detection", processed_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
