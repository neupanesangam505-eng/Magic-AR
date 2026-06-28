# Magic AR

Magic AR is a real-time computer vision project that lets you create magical beam effects using your webcam. It uses MediaPipe to track your hands and renders glowing orbs, energy beams, particles, and bloom effects with OpenCV, NumPy, and Pygame.

Open your hand to charge an orb, then close it into a fist to fire a beam in the direction your hand is pointing. Each hand is tracked independently, allowing you to cast from either hand or both at the same time.

## Features

* Real-time hand tracking
* Charge and fire magic beam effects
* Particle system with glow and bloom
* Five selectable color themes
* Independent tracking for both hands
* Webcam-based AR experience
* Lightweight Python implementation

## Requirements

* Python 3.12
* A webcam

## Installation

### Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python main.py
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

## Usage

1. Start the application.
2. Stand in front of your webcam with one or both hands visible.
3. Hold an open palm toward the camera to begin charging.
4. Close your hand into a fist to fire the beam.
5. Repeat with either hand or use both hands simultaneously.

## Controls

| Key     | Action                 |
| ------- | ---------------------- |
| `1`–`5` | Change beam color      |
| `Space` | Trigger a debug charge |
| `R`     | Reset all effects      |
| `Esc`   | Exit the application   |

## Project Structure

```text
magic_ar/
│
├── main.py
├── camera.py
├── tracking.py
├── caster.py
├── beam.py
├── renderer.py
├── particles.py
├── effects.py
├── gestures.py
├── config.py
└── requirements.txt
```

### File Overview

| File           | Description                                                |
| -------------- | ---------------------------------------------------------- |
| `main.py`      | Starts the application and manages the main loop.          |
| `camera.py`    | Handles webcam capture.                                    |
| `tracking.py`  | Tracks hands and face using MediaPipe.                     |
| `caster.py`    | Controls charging and firing logic for each hand.          |
| `beam.py`      | Manages orb and beam behavior.                             |
| `renderer.py`  | Draws beams, particles, glow, and post-processing effects. |
| `particles.py` | Particle engine for sparks, dust, and explosions.          |
| `effects.py`   | Screen shake, flashes, bloom, and other visual effects.    |
| `config.py`    | Stores application settings and color themes.              |
| `gestures.py`  | Legacy gesture detection module kept for reference.        |

## Configuration

Most settings can be adjusted in `config.py`, including:

* Camera resolution
* Camera index
* Beam width and range
* Charge duration
* Gesture sensitivity
* Color themes

## Troubleshooting

### Webcam does not open

Make sure no other application is using your webcam. If needed, change the camera index in `config.py`.

### Gestures are not detected

Ensure your hand is fully visible, well lit, and facing the camera before making a fist.

### MediaPipe compatibility

This project is designed to work with **MediaPipe 0.10.21**. Later releases changed parts of the API and may require updates to the tracking code before they can be used.

## Technologies Used

* Python
* OpenCV
* MediaPipe
* NumPy
* Pygame
