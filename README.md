# Driver Drowsiness Detection Using Deep Learning Techniques

A blink lasts a fraction of a second. How long should a webcam wait before it raises an alert?

Our prototype gives each frame a score using two MobileNetV2 classifiers and three facial measurements. The display changes immediately, but the warning waits for two seconds in the drowsy state.

**Nimit Sharma & Ayush Rawat** · NTCC project · Amity School of Engineering & Technology · 2026

[Project report](docs/NTCC_Final_Report.docx) · [Literature review](docs/literature_review.md) · [Training notebooks](notebooks/)

## Why we split the model

Our first classifier tried to learn four labels at once. It stalled at 33–45% accuracy. Looking through the [dataset](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset) explained the mismatch. Open and closed examples were tight eye crops, while yawning and non-yawning examples showed the whole face.

We trained a separate classifier for each view. At runtime, MediaPipe landmarks let us cut both views from the same frame.

| Eye state | Yawn detection |
|:---:|:---:|
| ![Eye classification confusion matrix](results/Eye_State_confusion_matrix.png) | ![Yawn classification confusion matrix](results/Yawn_Detection_confusion_matrix_w6.png) |

The [training log](results/results_summary.md) reports 99.54% eye-state accuracy and 90.37% for the tuned yawn model. An earlier README listed 99.08% for eyes. The precise eye result needs reconciliation with the saved run. These tests measure individual images and leave a separate question open — how often does the webcam raise a false alarm?

## Try it at a desk

Use Python 3.10, a webcam and a fresh virtual environment. Run from the repository root with the environment activated.

```sh
python -m pip install -r requirements.txt
python -m zipfile -e models/eye_model.zip models
```

Check that `models/eye_model.h5` and `models/face_model.h5` sit directly inside `models/`. Keep backup copies because the loader edits HDF5 metadata in place.

```sh
python src/realtime_detection.py
```

Press **q** to quit. Use this as a stationary research demo only. Never rely on it while driving.

## Read the overlay

The [camera loop](src/realtime_detection.py) gives 30% each to the eye and yawn predictions, 20% to eye closure geometry, and 10% each to mouth opening and head tilt.

| Score | Display |
|---|---|
| Below 0.30 | AWAKE |
| 0.30 to below 0.50 | ALERT |
| 0.50 or higher | DROWSY |

To follow the experiment from the beginning, start with the [data notes](data/data_README.md), then compare the [baseline](notebooks/Week4_Training_Baseline.ipynb) with [fine-tuning](notebooks/Week6_Tuning.ipynb).
