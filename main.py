
import cv2
import csv
from ultralytics import YOLO


INPUT_VIDEO = "input_video.mp4"
OUTPUT_VIDEO = "output_video.mp4"
CSV_FILE = "alerts.csv"

UNSTAFFED_SECONDS = 3


print("Loading YOLO11n model...")

model = YOLO("yolo11n.pt")

print("YOLO model loaded successfully!")


cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    raise FileNotFoundError(
        "Cannot open input_video.mp4"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

video_duration = total_frames / fps

print("Video duration:", video_duration, "seconds")
print("Video resolution:", width, "x", height)

station_x1 = int(width * 0.30)
station_y1 = int(height * 0.25)

station_x2 = int(width * 0.70)
station_y2 = int(height * 0.90)


fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video")



absence_start = None
alert_active = False

alert_start = None
alerts = []

frame_number = 0

print("Starting video processing...")


while True:

    success, frame = cap.read()

    if not success:
        break

    current_time = frame_number / fps

    results = model.predict(
        frame,
        classes=[0],
        conf=0.35,
        imgsz=640,
        verbose=False
    )

    inside_count = 0

    cv2.rectangle(
    frame,
    (station_x1, station_y1),
    (station_x2, station_y2),
    (255, 0, 0),
    3
)

    cv2.putText(
        frame,
        "STATION AREA",
        (station_x1, max(25, station_y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    for box in results[0].boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].cpu().tolist()
        )

        confidence = float(box.conf[0])

        # Bottom centre of the bounding box
        foot_x = (x1 + x2) // 2
        foot_y = y2

        is_inside = (
            station_x1 <= foot_x <= station_x2
            and station_y1 <= foot_y <= station_y2
        )

        if is_inside:

            inside_count += 1
            box_color = (0, 255, 0)

        else:

            box_color = (0, 165, 255)

        
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            2
        )

        cv2.putText(
            frame,
            f"Person {confidence:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

        cv2.circle(
            frame,
            (foot_x, foot_y),
            5,
            (0, 0, 255),
            -1
        )

    
    if inside_count > 0:

        # A person has returned

        if alert_active:

            alerts.append({
                "start_time": alert_start,
                "end_time": current_time
            })

            print("Unstaffed alert ended.")

        absence_start = None
        alert_active = False
        alert_start = None

        status = "STATION STAFFED"
        status_color = (0, 255, 0)

    else:

       
        if absence_start is None:

            absence_start = current_time

        absence_duration = (
            current_time - absence_start
        )


        if absence_duration >= UNSTAFFED_SECONDS:

            if not alert_active:

                alert_active = True
                alert_start = current_time

                print(
                    "UNSTAFFED ALERT:",
                    round(current_time, 2)
                )

        if alert_active:

            status = "UNSTAFFED STATION"
            status_color = (0, 0, 255)

        else:

            status = "Checking station..."
            status_color = (0, 255, 255)

    
    cv2.putText(
        frame,
        status,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        status_color,
        3
    )

    cv2.putText(
        frame,
        f"People inside station: {inside_count}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Time: {current_time:.2f}s",
        (30, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    writer.write(frame)

    frame_number += 1

    if frame_number % 30 == 0:

        print(
            f"Processed {frame_number}/{total_frames} frames"
        )


if alert_active:

    alerts.append({
        "start_time": alert_start,
        "end_time": video_duration
    })


def format_time(seconds):

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:06.3f}"
    )


with open(
    CSV_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=["start_time", "end_time"]
    )

    csv_writer.writeheader()

    for alert in alerts:

        csv_writer.writerow({
            "start_time": format_time(
                alert["start_time"]
            ),
            "end_time": format_time(
                alert["end_time"]
            )
        })


cap.release()
writer.release()

print("\nPROCESSING COMPLETED!")
print("Output video:", OUTPUT_VIDEO)
print("CSV file:", CSV_FILE)
print("Total alerts:", len(alerts))
