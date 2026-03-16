# AI Attendance System

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An automated Attendance Tracking System built with Python that utilizes **One-Shot Learning** and Facial Recognition. This system processes a video feed or webcam input, recognizes individuals based on pre-provided training images, and automatically logs their attendance into a CSV file.

---

## 🚀 Features

- **One-Shot Learning Integration**: Recognizes faces accurately even with just a single training image per person.
- **Real-Time Video Processing**: Processes live webcam feeds or pre-recorded videos to detect and recognize faces.
- **Automated Logging**: Automatically records the names and timestamps of recognized individuals into `Attendance.csv`.
- **Easy to Update**: To add a new person to the system, simply drop a clear image of their face into the `training_images/` folder with their name as the filename.

---

## 📂 Project Structure

```text
attendence/
├── training_images/     # Folder containing images of registered individuals (1 per person)
├── Attendance.csv       # Automatically generated file where attendance logs are saved
├── OMSOM_30.mp4         # Sample video file for testing the system
├── main.py              # Main execution script (e.g., webcam/live attendance)
├── video_test.py        # Script configured to test facial recognition on the sample video
├── requirements.txt     # Python dependencies required to run the project
└── .gitignore           # Git ignore configurations
