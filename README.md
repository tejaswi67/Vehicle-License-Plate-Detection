# Quality-Ranked Frame Buffering, Deferred Recognition and Two-Tier Voting for Video Licence Plate Recognition

Code and trained detector for video licence plate recognition using quality-ranked frame buffering,
deferred recognition and two-tier voting.

## Recognition evaluation (revision, Dec 2026)
The evaluation code and summary results for the recognition experiments (YOLO26n detector
`best_license_plate_model.pt`, four recognition strategies, buffer-size sweep, voting tiers and
OCR-call counts) are in the `recognition_evaluation/` folder.

The pipeline reads a traffic video and returns one licence plate string per tracked plate:

Code and trained detector for video licence plate recognition using quality-ranked frame buffering, deferred recognition and two-tier voting.

The pipeline reads a traffic video and returns one licence plate string per tracked plate:

1. **Detection** – a single-class (`LP`) YOLO26n detector localises plates in each frame.
2. **Tracking** – ByteTrack assigns a persistent identity to each plate.
3. **Quality-aware buffering** – every crop is scored on sharpness, exposure and size; the five best crops per plate are kept.
4. **Deferred recognition** – TrOCR (`microsoft/trocr-base-printed`) is run only once per plate, after the plate has left the scene or has been tracked long enough.
5. **Two-tier voting** – exact-match voting over the readings, with character-level positional voting as the fallback.

## Repository contents

| File | Description |
|---|---|
| `video_analyzer_voting.ipynb` | The pipeline described in the paper (tracking, quality-aware buffer, deferred TrOCR, two-tier voting). |
| `VideoAnalyzer.ipynb` | Earlier per-frame version without tracking, buffering or voting. Kept for reference only. |
| `best_license_plate_model.pt` | YOLO26n detector weights (best epoch) loaded by the notebooks. |
| `YOLO26n_training_run.zip` | YOLO26n training run reported in the paper: `args.yaml`, `results.csv`, training and validation curves, confusion matrix and `weights/`. Image mosaics showing plates are excluded. |

## How to run

The notebooks are written for Google Colab with a GPU runtime.

1. Place the files in Google Drive in this layout:

   ```
   DATA/
   ├── Models/
   │   └── best_license_plate_model.pt
   ├── Input_Videos/
   │   └── your_video.mp4
   └── Output_Videos/
   ```

2. Open `video_analyzer_voting.ipynb` in Colab and run the cells in order.
3. Set `VIDEO_SOURCE`, `OUTPUT_VIDEO_PATH` and `MODEL_PATH` in the second code cell to your own paths.
4. The final cell writes the annotated video and prints one reading per tracked plate together with the voting method used.

## Pipeline parameters

| Parameter | Value |
|---|---|
| Frame size | 1280 × 720 |
| Detection confidence threshold | 0.5 |
| Tracker | ByteTrack (`bytetrack.yaml`) |
| Minimum sharpness (variance of Laplacian) | 100 |
| Maximum fraction of clipped pixels | 0.15 |
| Minimum crop size | 100 × 40 px |
| Quality score | 0.5 · sharpness + 0.3 · exposure + 0.2 · size |
| Buffer size | 5 crops per plate |
| Recognition trigger | plate unseen for 15 frames, or tracked for 90 frames |
| TrOCR precision | FP16 on GPU |

## Requirements

```
ultralytics>=8.4  # YOLO26 support; the paper used 8.4.96
transformers==4.52.4
opencv-python==4.11.0.86
torch
```

## Dataset

The roadside video recorded by the authors is not included and is not shared, because it shows real vehicle registration numbers and was collected under permissions that restrict its use to this research. The public datasets used to train the detector are the Foggy License Plates Worldwide dataset (doi:10.17632/rgpddwxrx5.1) and the Indian License Plate dataset on Roboflow Universe; download them from their sources under their own terms. Use the notebooks on your own video.

## Licence

The detector is built with Ultralytics YOLO, which is released under AGPL-3.0; this repository is released under the same licence.

## Citation

If you use this code, please cite the paper (details will be added on publication).
