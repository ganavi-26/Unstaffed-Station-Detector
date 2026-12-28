# Unstaffed-Station-Detector
Real-time unstaffed station detection using YOLO11n and OpenCV
# Unstaffed Station Detector

## Project Overview
This project detects people in a video and monitors a selected station area to identify when it becomes unstaffed.

## Technologies Used
- Python 3.12
- OpenCV
- Ultralytics YOLO11n
- PyTorch
- CSV

## Video Source
Pexels – Free stock video.

## Model
YOLO11n pretrained object detection model. No additional training was performed.

## Working
1. Load the input video.
2. Detect people using YOLO11n.
3. Draw bounding boxes around detected people.
4. Monitor the selected station area.
5. Display an alert if no person is detected for 3 continuous seconds.
6. Save alert start and end times in a CSV file.

## Output Files
- output_video.mp4
- alerts.csv

## Limitations
1. People may be missed when they are far away or partially hidden.
2. Incorrect station-area selection may produce false alerts.

## How to Run
```bash
pip install -r requirements.txt
python main.py
```
