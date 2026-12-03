# Driver Attention Monitor

[![CI](https://github.com/Md-sifatullah1/DriverMonitor/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Md-sifatullah1/DriverMonitor/actions/workflows/ci.yml)

A computer vision application for real-time driver drowsiness and distraction detection using facial landmarks, eye closure, yawning and head pose estimation.

Built with Python, OpenCV and MediaPipe, the application processes webcam feeds and recorded videos, providing visual and audible alerts when predefined detection thresholds are exceeded.

## Features

- Real-time facial landmark detection
- Eye Aspect Ratio (EAR) analysis
- Mouth Aspect Ratio (MAR) analysis
- Prolonged eye closure detection
- PERCLOS-based drowsiness monitoring
- Head pose estimation
- Driver distraction detection
- Individual calibration
- Customizable audio alerts
- Recorded video analysis
- CSV data logging
- Performance evaluation on labelled videos

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application and detection logic |
| OpenCV | Video processing and head pose estimation |
| MediaPipe | Facial landmark detection |
| NumPy | Numerical and geometric calculations |
| Pytest | Automated testing |

## System Architecture

```mermaid
flowchart TD
    A[Webcam or Recorded Video] --> B[Frame Capture]
    B --> C[Facial Landmark Detection]
    C --> D[Feature Extraction]
    D --> E[Eye Aspect Ratio]
    D --> F[Mouth Aspect Ratio]
    D --> G[Head Pose Estimation]
    E --> H[Detection Engine]
    F --> H
    G --> H
    H --> I[Visual Alerts]
    H --> J[Audio Alerts]
    H --> K[CSV Logging]
```

The detection engine operates independently of the video processing and facial landmark detection components. This allows its decision logic to be tested using synthetic input signals without requiring a camera.

## Detection Methodology

### Eye Aspect Ratio (EAR)

EAR measures eye openness using the distances between facial landmarks around each eye. Prolonged eye closure is detected when EAR falls below a percentage of the calibrated baseline.

### Mouth Aspect Ratio (MAR)

MAR measures mouth openness using facial landmark distances. Sustained mouth opening is used to identify potential yawning events.

### PERCLOS

PERCLOS measures the proportion of time the eyes remain closed within a rolling time window. It complements prolonged eye closure detection by monitoring patterns over time.

### Head Pose Estimation

Head orientation is estimated using OpenCV and a generic 3D facial model. Changes in pitch and yaw relative to the calibrated baseline are used to detect head dropping and looking away.

### Detection Thresholds

| Signal | Condition | Warning | Alarm |
|---|---|---|---|
| Eye closure | EAR below 75% of baseline | 0.7 s | 1.5 s |
| PERCLOS | Eye closure over a 60-second window | 15% | 30% |
| Yawning | MAR above 0.6 for at least 1 s | 3 yawns in 10 min | - |
| Head nod | Pitch exceeds baseline by 15° | 1 s | 2.5 s |
| Looking away | Yaw deviation exceeds 30° | 2 s | 4 s |
| Face not visible | No face detected | 2 s | 4 s |

Detection thresholds can be adjusted through the `Config` class in `engine.py`.

## Installation

Clone the repository and navigate to the project directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The MediaPipe face landmark model is downloaded automatically on the first run. A local model can also be supplied using the `--model` argument.

## Usage

Start the application using the default webcam:

```bash
python app.py
```

Use a different camera:

```bash
python app.py --source 1
```

Analyze a recorded video:

```bash
python app.py --source clip.mp4
```

Save per-frame detection data:

```bash
python app.py --log session.csv
```

Run without audio:

```bash
python app.py --no-sound
```

Run without the display window:

```bash
python app.py --source clip.mp4 --no-display
```

Display all available command-line arguments:

```bash
python app.py --help
```

### Calibration

The application initially calibrates eye openness and head orientation using the driver's facial measurements.

During calibration, face forward with your eyes naturally open. The default calibration period is five seconds and requires at least 30 valid samples.

### Keyboard Controls

| Key | Action |
|---|---|
| Q / Esc | Exit the application |
| R | Restart calibration |
| M | Toggle audio alerts |

## Custom Audio Alerts

The application supports custom WAV files for warning and alarm notifications.

Place the audio files in the following directory:

```text
assets/
└── audio/
    ├── warning.wav
    └── alarm.wav
```

The application automatically loads these files when available. If either file is missing, a default alert sound is generated.

Audio playback uses native operating system utilities:

- macOS: afplay
- Windows: winsound
- Linux: paplay or aplay

No additional Python audio libraries are required.

## Project Structure

```text
driver_monitor/
├── assets/
│   └── audio/
│       ├── warning.wav
│       └── alarm.wav
├── models/
├── tests/
│   ├── test_engine.py
│   └── test_metrics.py
├── app.py
├── alerts.py
├── engine.py
├── evaluate.py
├── face_tracker.py
├── metrics.py
├── requirements.txt
├── .gitignore
└── README.md
```

| File | Responsibility |
|---|---|
| `app.py` | Video capture, application execution and visual overlays |
| `engine.py` | Calibration, detection rules and alert classification |
| `metrics.py` | EAR, MAR and head pose calculations |
| `face_tracker.py` | MediaPipe facial landmark detection |
| `alerts.py` | Audio playback and fallback sound generation |
| `evaluate.py` | Batch evaluation of labelled video recordings |
| `tests/` | Automated tests for detection logic and facial metrics |

## Testing

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

The project contains 27 automated tests covering:

- Calibration and baseline estimation
- Normal blinking
- Prolonged eye closure
- PERCLOS thresholds
- Yawning detection
- Head nodding and distraction
- Missing face detection
- Eye and mouth aspect ratio calculations
- Head pose estimation

All 27 tests passed in the latest local test run using Python 3.13 on macOS.

## Performance Evaluation

The evaluation module measures detection performance using labelled video recordings.

Create a CSV file containing video paths, labels and optional drowsiness onset timestamps.

```csv
video,label,onset_s
clips/alert_01.mp4,alert,
clips/drowsy_01.mp4,drowsy,12.5
```

Run the evaluation:

```bash
python evaluate.py labels.csv --level alarm --out results.csv
```

The evaluation reports:

- Accuracy
- Precision
- Recall
- F1 score
- Mean detection delay
- True positives and false positives
- True negatives and false negatives

Videos are classified according to whether the selected alert level is reached after calibration.

## Limitations

- Facial landmark detection may be affected by poor lighting, sunglasses and partial facial occlusion.
- Head pose estimation uses an approximate camera model and generic facial geometry.
- Detection thresholds may require adjustment for different individuals and environments.
- Rule-based detection cannot reliably distinguish every cause of eye closure, yawning or head movement.
- Automated unit tests do not establish real-world detection accuracy or driving safety.

## Safety Notice

This project is intended for learning purposes. It is not a certified driver monitoring or automotive safety system.

Test the application while parked or using recorded video. Never rely on it as a substitute for driver attention, if you love life 🐸.


## Demonstration

DriverMonitor uses facial landmarks and eye aspect ratio (EAR)
to monitor eye closure and assess driver attention.

| Eyes Open | Eyes Closed |
| :---: | :---: |
| ![Eyes open](assets/demo/eyes-open.png) | ![Eyes closed](assets/demo/eyes-closed.png) |

Screenshots captured during application testing with prerecorded footage.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.