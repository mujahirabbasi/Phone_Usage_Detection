import cv2
import sys
import numpy as np
import tensorflow as tf

# Load COCO class names
with open("coco.names", "r") as f:
    CLASS_NAMES = f.read().strip().split("\n")

COLORS = np.random.uniform(0, 255, size=(len(CLASS_NAMES), 3))

def load_tflite_model(model_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details

def detect_objects(interpreter, input_details, output_details, frame):
    h, w = input_details[0]['shape'][1], input_details[0]['shape'][2]

    # Preprocess frame
    input_frame = cv2.resize(frame, (w, h))
    input_data = np.expand_dims(input_frame, axis=0).astype(np.uint8)  # model expects uint8

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    # Get outputs
    boxes = interpreter.get_tensor(output_details[0]['index'])[0]     # ymin, xmin, ymax, xmax
    classes = interpreter.get_tensor(output_details[1]['index'])[0].astype(np.int32)
    scores = interpreter.get_tensor(output_details[2]['index'])[0]

    return boxes, classes, scores

def main():
    if len(sys.argv) < 3:
        print("Usage: python detect_tflite.py <tflite_model> <video_file>")
        sys.exit(1)

    model_path = sys.argv[1]
    video_path = sys.argv[2]

    # Load TFLite model
    interpreter, input_details, output_details = load_tflite_model(model_path)

    # Open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        sys.exit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        boxes, classes, scores = detect_objects(interpreter, input_details, output_details, frame)

        h, w, _ = frame.shape
        for i in range(len(scores)):
            if scores[i] > 0.5:  # confidence threshold
                ymin, xmin, ymax, xmax = boxes[i]
                xmin, xmax = int(xmin * w), int(xmax * w)
                ymin, ymax = int(ymin * h), int(ymax * h)

                class_id = classes[i]
                label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else "Unknown"
                color = COLORS[class_id % len(COLORS)]

                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
                cv2.putText(frame, f"{label}: {scores[i]:.2f}",
                            (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Resize frame for smaller display
        display_frame = cv2.resize(frame, (640, 480))
        cv2.imshow("TFLite MobileNet-SSD v3 Detection", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
