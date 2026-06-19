# Deepfake Detection App

This is a Streamlit application for deepfake video detection.

## Prerequisites

- Python 3.8 or higher
- `pip`

## Setup

1.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  (Optional) Install system packages if needed (e.g., for OpenCV):
    - On Linux/Cloud: See `packages.txt`

## Running the App

Run the application using Streamlit:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## Deployment

To deploy to Streamlit Cloud:
1.  Push this repository to GitHub.
2.  Log in to [Streamlit Cloud](https://streamlit.io/cloud).
3.  Connect your GitHub account and select this repository.
4.  Streamlit Cloud will automatically detect `requirements.txt` and `packages.txt`.

## Features

- Video Upload (MP4, MOV, AVI)
- Frame-by-frame analysis using MobileNetV2 and a custom classifier.
- Real-time deepfake probability visualization.
