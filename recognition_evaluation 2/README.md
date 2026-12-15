# Recognition evaluation

Code and summary results for the recognition experiments (four strategies, buffer-size sweep,
voting tiers and OCR-call counts) on 19 test clips with 55 hand-labelled plates.

- `eval_recognition.py` – runs detection (YOLO26n), ByteTrack tracking, the quality gate and TrOCR on every crop,
  then scores four strategies (per-frame OCR, single best crop, majority over all crops, proposed top-K two-tier vote).
  Commands: `run`, `score`, `figure`. Detector weights: `../best_license_plate_model.pt`.
- How to run: put clips in `clips/Daytime`, `clips/Night`, `clips/Fog`, then
  `python eval_recognition.py run`, type the true plates in `eval_out/plates_gt_template.csv`,
  and run `python eval_recognition.py score` and `python eval_recognition.py figure`.
- `results/T1_accuracy.csv` – accuracy, 95% Wilson interval and CER by condition (Table VI).
- `results/T2_acc_vs_K.csv` – accuracy against buffer size K (Fig. 6).
- `results/T3_tiers.csv` – decisions by voting tier (Table VII).
- `results/T4_ocr_calls.csv` – OCR calls, per-frame vs deferred (Table IX).
- `results/fig_acc_vs_k.png`, `results/fig_selected_rejected.png` – Figs. 6 and 7 (plate characters masked).

The test clips, the typed plate labels and the per-crop readings are not shared because they contain
licence plates of members of the public.

Settings: frame 1280x720, detector input 320, confidence 0.5, crops cut from the full-resolution frame,
gate B >= 100, rho < 0.15, size >= 100x40 px, Q = 0.5 b + 0.3 e + 0.2 s, K = 5, exit 15 / max 90 frames,
TrOCR `microsoft/trocr-base-printed` in FP16.
