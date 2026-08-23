# VisionAid

> AI-powered mobile vision assistant for visually impaired people.

**Status: Under Development**

VisionAid is a mobile application designed to assist visually impaired people by using AI-powered computer vision to understand their surroundings and provide real-time voice feedback.

The application is being designed with an **offline-first approach**, allowing core AI features to run directly on the user's smartphone without requiring a constant internet connection.

## Features

### Object Detection

Detect common objects in real time, such as:

* People
* Vehicles
* Chairs
* Bottles
* Other surrounding objects

The application can provide information about the detected object's approximate position.

### Indian Currency Detection

Detect and identify Indian currency notes, including:

* ₹10
* ₹20
* ₹50
* ₹100
* ₹200
* ₹500

### Voice Assistance

Convert detection results into speech to provide useful information to the user.

Examples:

* "Person ahead."
* "Chair on your left."
* "₹500 note detected."

### Text Recognition

Planned support for recognizing and reading text from signs, documents, and other objects using OCR.

### Obstacle Alerts

Planned support for providing warnings about obstacles in the user's path.

### Voice Commands

Planned support for interacting with the application using voice commands.

### Multilingual Support

Planned support for English and Indian languages such as Tamil.

## How It Works

```text
             Smartphone Camera
                     |
                     v
              Camera Frame
                     |
                     v
          +---------------------+
          |    On-Device AI     |
          |   TensorFlow Lite   |
          +----------+----------+
                     |
          +----------+----------+
          |                     |
          v                     v
   Object Detection      Currency Detection
          |                     |
          +----------+----------+
                     |
                     v
              Detection Result
                     |
                     v
              Text-to-Speech
                     |
                     v
                Voice Output
```

## Technology Stack

### Mobile Application

* Flutter
* Dart
* Flutter Camera

### Artificial Intelligence

* Python
* PyTorch
* Ultralytics YOLO
* TensorFlow Lite

### Computer Vision

* OpenCV
* YOLO

### Speech

* Flutter TTS

### OCR

* Google ML Kit / Tesseract

### Development Tools

* Git
* GitHub
* VS Code

## Offline Architecture

VisionAid is designed to perform core AI inference directly on the user's smartphone.

```text
Camera
   |
   v
Flutter Application
   |
   v
TFLite Model
   |
   v
AI Prediction
   |
   v
Voice Feedback
```

The core detection process does not require images to be uploaded to a remote server.

This approach provides:

* Lower latency
* Offline operation
* Improved privacy
* Local AI processing

## Project Structure

```text
vision-aid/
|
├── mobile-app/          # Flutter application
|
├── ai-models/           # Trained AI models
│   ├── object-detection/
│   └── currency-detection/
|
├── training/            # Model training scripts
|
├── datasets/            # Dataset information
|
├── docs/                # Project documentation
|
└── README.md
```

## Project Goal

The goal of VisionAid is to provide a simple, accessible, and affordable AI assistant that helps visually impaired users understand their surroundings using only a smartphone.

## Development Status

This project is currently under active development. The architecture, features, and technologies may change during development.

## License

License information will be added before the first public release.
