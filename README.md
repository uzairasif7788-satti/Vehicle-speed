# RT-DETR Vehicle Speed Estimation & Control Room

Real-time vehicle detection, tracking, ground-plane homography speed estimation, snapshot capture, CSV reporting, and Streamlit dashboard using a custom-trained RT-DETR model (car, van, truck, bus).

## Setup
pip install -r requirements.txt

## Calibration
python pipeline.py --calibrate

## Run UI
streamlit run app.py

## Model Weights
Download best.pt from Google Drive and place it inside weights/best.pt:
<PASTE_YOUR_GOOGLE_DRIVE_LINK_HERE>
