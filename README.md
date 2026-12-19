# Parallel Image Processing System

Browser-based Python application built with Streamlit.

## User flow
1. Home page: click **Start Processing**.
2. Image & Settings page: upload an image, select an effect and choose 2 or 4 processes.
3. Results page: view Serial and Parallel outputs, execution times, Speedup, Efficiency and chart.

There is no sidebar navigation. Each page leads directly to the next.

## Run
Install Python 3.10, open this folder in Visual Studio or a terminal, then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local browser address Streamlit displays (usually http://localhost:8501).

## Features
- PNG, JPG, JPEG, BMP, WEBP upload
- Grayscale, Brightness, Blur, Edge Detection
- Remove Background (Serial utility)
- Image to ICO Converter with selectable 16, 32, 48, 64, 128, and 256 px sizes
- Serial processing
- Parallel processing with 2 or 4 processes
- Execution time, Speedup, Efficiency and comparison chart
- Download processed images and generated ICO icons

The app runs locally in the browser; it is not published online yet.
