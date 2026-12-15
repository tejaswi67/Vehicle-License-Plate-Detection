"""
Recognition evaluation for the IJCDS revision (answers Reviewer 1, items 2, 3, 5, 6).

Every number this script prints comes from a REAL run on your own clips and from
ground-truth plate strings that YOU type in. Nothing is estimated or simulated.

STEP 1  python eval_recognition.py run
        Runs detector + ByteTrack + quality filter over each clip. For every tracked
        plate it keeps all detected crops, reads each crop ONCE with TrOCR, and stores:
          eval_out/crop_reads.csv        one row per detected crop (frame, Q, passed, reading)
          eval_out/predictions.csv       plate-level output of every strategy
          eval_out/plates_gt_template.csv  one row per plate, `gt` column empty
          eval_out/crops/<plate_id>.jpg   the best crop, to help you type the ground truth
          eval_out/examples/<plate_id>/   selected (top-K) and rejected crops for Fig. "crops"
          eval_out/counts.csv            frames, detections and OCR calls per clip

STEP 2  Open plates_gt_template.csv and type the TRUE plate string in `gt`, by looking at
        the video itself (pause and zoom), NOT by copying the model output. Write SKIP for
        tracks that are not real plates, or whose plate you cannot read in the video.

STEP 3  python eval_recognition.py score
        Prints and saves (eval_out/results/):
          T1  plate accuracy (exact match, 95% Wilson CI) and CER per condition, for
              per-frame OCR, single best crop, majority over all crops, and the method
          T2  accuracy against buffer size K = 1, 2, 3, 5, 7, 10 (+ fig_acc_vs_k.png)
          T3  how often voting tier 2 decides the result, and whether it changes it
          T4  OCR calls: per-frame OCR vs the method (compute saving)
          latex_tables.tex  the same tables, ready to paste into the paper

STEP 4  python eval_recognition.py figure
        Builds fig_selected_rejected.png from eval_out/examples/ (plate text pixelated,
        except the first two characters, to keep the privacy commitment of the paper).

Requires: ultralytics, transformers, torch, opencv-python, pandas, matplotlib
"""
import sys, os, math, collections, glob
import cv2, numpy as np, pandas as pd

# ----------------------------- CONFIG ------------------------------------
# Clips are found automatically: put them in <CLIP_ROOT>/Daytime, /Night and /Fog.
CLIP_ROOT = os.environ.get("CLIP_ROOT", "clips")
CLIPS = {}
for _cond in ("Daytime", "Night", "Fog"):
    for _f in sorted(glob.glob(os.path.join(CLIP_ROOT, _cond, "*"))):
        if _f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            CLIPS[_f] = _cond
DET_WEIGHTS = os.environ.get("DET_WEIGHTS", "best_license_plate_model.pt")  # YOLO26n weights from the GitHub repo
DET_IMGSZ   = 320                            # the size the detector was trained at
TRACKER     = "bytetrack.yaml"
FRAME_SIZE, CONF, TOP_K = (1280, 720), 0.5, 5
CROP_FULLRES = True       # detect on the 1280x720 frame, cut crops from the original frame
EXIT_FRAMES, MAX_FRAMES, MAX_CROPS = 15, 90, 100
K_SWEEP = [1, 2, 3, 5, 7, 10]
N_EXAMPLES = 4                               # plates per condition saved as examples
OUT = os.environ.get("EVAL_OUT", "eval_out")
# -------------------------------------------------------------------------


def quality(crop):
    """Algorithm 2: returns (Q, passed, reason)."""
    h, w = crop.shape[:2]
    if w < 100 or h < 40:
        return 0.0, False, "small"
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    B = cv2.Laplacian(g, cv2.CV_64F).var()
    rho = ((g <= 5).sum() + (g >= 250).sum()) / g.size
    Q = 0.5 * min(B / 1000, 1) + 0.3 * (1 - rho) + 0.2 * min(w * h / (200 * 80), 1)
    if B < 100:
        return Q, False, "blur"
    if rho >= 0.15:
        return Q, False, "exposure"
    return Q, True, "ok"


def norm(s):
    return "".join(str(s).split()).upper()


def two_tier(readings):
    """Algorithm 3. Returns (string, tier): tier 1 = exact-match consensus,
    tier 2 = character-level positional vote, 0 = single reading / nothing."""
    readings = [norm(r) for r in readings if norm(r)]
    if not readings:
        return "", 0
    top, n = collections.Counter(readings).most_common(1)[0]
    if n > 1:
        return top, 1
    if len(readings) >= 2:
        Lt = collections.Counter(len(r) for r in readings).most_common(1)[0][0]
        same = [r for r in readings if len(r) == Lt]
        return "".join(collections.Counter(r[i] for r in same).most_common(1)[0][0]
                       for i in range(Lt)), 2
    return readings[0], 0


def majority(readings):
    readings = [norm(r) for r in readings if norm(r)]
    return collections.Counter(readings).most_common(1)[0][0] if readings else ""


# ------------------------------- RUN -------------------------------------
def run():
    import torch
    if not CLIPS:
        sys.exit(f"No clips found under {CLIP_ROOT}/Daytime, /Night, /Fog")
    print("Clips:", *[f"  {c:8s} {p}" for p, c in CLIPS.items()], sep="\n")
    from ultralytics import YOLO
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    for d in ("crops", "examples", "parts"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    det = YOLO(DET_WEIGHTS)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| crops from", "full-resolution" if CROP_FULLRES else "resized", "frame")
    proc = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
    ocr = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed").to(dev).eval()
    if dev == "cuda":
        ocr = ocr.half()

    @torch.no_grad()
    def read(crops, bs=16):
        out = []
        for i in range(0, len(crops), bs):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops[i:i + bs]]
            pv = proc(images=rgb, return_tensors="pt").pixel_values.to(dev)
            if dev == "cuda":
                pv = pv.half()
            out += [t.strip().upper() for t in
                    proc.batch_decode(ocr.generate(pv), skip_special_tokens=True)]
        return out

    crop_rows, gt_rows, counts = [], [], []
    saved = collections.Counter()

    def finalise(pid, cond, tr):
        crops = tr["crops"]                        # dicts: frame, Q, ok, why, img
        reads = read([c["img"] for c in crops])    # every crop read once (for baselines)
        for c, r in zip(crops, reads):
            crop_rows.append(dict(plate_id=pid, condition=cond, frame=c["frame"],
                                  Q=round(c["Q"], 4), passed=int(c["ok"]),
                                  reason=c["why"], read=r))
        passing = sorted([c for c in crops if c["ok"]], key=lambda c: -c["Q"])
        if passing:
            cv2.imwrite(f"{OUT}/crops/{pid}.jpg", passing[0]["img"])
        else:
            cv2.imwrite(f"{OUT}/crops/{pid}.jpg", max(crops, key=lambda c: c["Q"])["img"])
        gt_rows.append(dict(plate_id=pid, condition=cond, n_crops=len(crops),
                            n_passed=len(passing), gt=""))
        if passing and saved[cond] < N_EXAMPLES:   # examples for the crop figure
            saved[cond] += 1
            d = f"{OUT}/examples/{pid}"
            os.makedirs(d, exist_ok=True)
            for i, c in enumerate(passing[:TOP_K]):
                cv2.imwrite(f"{d}/sel_{i}_Q{c['Q']:.2f}.jpg", c["img"])
            rej = [c for c in crops if not c["ok"]][:TOP_K]
            for i, c in enumerate(rej):
                cv2.imwrite(f"{d}/rej_{i}_{c['why']}.jpg", c["img"])

    for path, cond in CLIPS.items():
        stem = cond[:3].lower() + "_" + os.path.splitext(os.path.basename(path))[0]
        if os.path.exists(f"{OUT}/parts/{stem}_counts.csv"):
            print(f"{stem}: already done, skipped")
            continue
        crop_rows.clear(); gt_rows.clear(); counts.clear()
        cap, tracks, idx, n_det = cv2.VideoCapture(path), {}, 0, 0
        det.predictor = None                       # fresh tracker state per clip
        while True:
            ok, full = cap.read()
            if not ok:
                break
            frame = cv2.resize(full, FRAME_SIZE)
            src = full if CROP_FULLRES else frame
            sx, sy = src.shape[1] / FRAME_SIZE[0], src.shape[0] / FRAME_SIZE[1]
            for tid, tr in list(tracks.items()):
                if not tr["done"] and tr["crops"] and (
                        idx - tr["last"] >= EXIT_FRAMES or idx - tr["first"] >= MAX_FRAMES):
                    finalise(f"{stem}_{tid}", cond, tr); tr["done"] = True
            res = det.track(frame, persist=True, tracker=TRACKER, conf=CONF,
                            imgsz=DET_IMGSZ, verbose=False)[0]
            if res.boxes is not None and res.boxes.id is not None:
                for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.int().tolist(),
                                                 res.boxes.id.int().tolist()):
                    X1, Y1 = max(int(x1 * sx), 0), max(int(y1 * sy), 0)
                    X2, Y2 = int(x2 * sx), int(y2 * sy)
                    crop = src[Y1:Y2, X1:X2]
                    if crop.size == 0:
                        continue
                    n_det += 1
                    tr = tracks.setdefault(tid, dict(first=idx, last=idx, crops=[],
                                                     done=False))
                    if tr["done"]:
                        continue
                    tr["last"] = idx
                    Q, ok_, why = quality(crop)
                    if len(tr["crops"]) < MAX_CROPS:
                        tr["crops"].append(dict(frame=idx, Q=Q, ok=ok_, why=why,
                                                img=crop.copy()))
            idx += 1
        for tid, tr in tracks.items():
            if not tr["done"] and tr["crops"]:
                finalise(f"{stem}_{tid}", cond, tr)
        cap.release()
        counts.append(dict(clip=stem, condition=cond, frames=idx, detections=n_det,
                           tracks=len(tracks)))
        # save this clip at once, so an interrupted run can resume from the next clip
        cols = {"crops": ["plate_id", "condition", "frame", "Q", "passed", "reason", "read"],
                "gt": ["plate_id", "condition", "n_crops", "n_passed", "gt"]}
        pd.DataFrame(crop_rows, columns=cols["crops"]).to_csv(f"{OUT}/parts/{stem}_crops.csv", index=False)
        pd.DataFrame(gt_rows, columns=cols["gt"]).to_csv(f"{OUT}/parts/{stem}_gt.csv", index=False)
        pd.DataFrame(counts).to_csv(f"{OUT}/parts/{stem}_counts.csv", index=False)
        print(f"{stem}: {idx} frames, {n_det} detections, {len(tracks)} tracks (saved)")
    # merge all finished clips, in clip order
    stems = [cond[:3].lower() + "_" + os.path.splitext(os.path.basename(p))[0] for p, cond in CLIPS.items()]
    missing = [st for st in stems if not os.path.exists(f"{OUT}/parts/{st}_counts.csv")]
    if missing:
        sys.exit(f"clips not finished: {missing} -- run again to resume")
    merge = lambda part: pd.concat([pd.read_csv(f"{OUT}/parts/{st}_{part}.csv", dtype=str)
                                    for st in stems], ignore_index=True)
    merge("crops").to_csv(f"{OUT}/crop_reads.csv", index=False)
    gt_all = merge("gt")
    gt_all.to_csv(f"{OUT}/plates_gt_template.csv", index=False)
    merge("counts").to_csv(f"{OUT}/counts.csv", index=False)
    print(f"\n{len(gt_all)} plates -> type the true plate in the `gt` column of "
          f"{OUT}/plates_gt_template.csv, then run:  python eval_recognition.py score")


# ------------------------------ COPY GT ----------------------------------
def copygt(old_out):
    """Reuse ground truth typed for an earlier run, clip by clip, only where the
    detections and tracks are identical (same plate ids). Plates of clips that
    differ are left blank and must be labelled again."""
    oc = pd.read_csv(f"{old_out}/counts.csv").set_index("clip")
    nc = pd.read_csv(f"{OUT}/counts.csv").set_index("clip")
    same = [c for c in nc.index if c in oc.index and
            (oc.loc[c, ["frames", "detections", "tracks"]] ==
             nc.loc[c, ["frames", "detections", "tracks"]]).all()]
    og = pd.read_csv(f"{old_out}/plates_gt_template.csv", dtype=str).fillna("")
    ng = pd.read_csv(f"{OUT}/plates_gt_template.csv", dtype=str).fillna("")
    old = dict(zip(og.plate_id, og["gt"]))
    clip_of = lambda pid: pid.rsplit("_", 1)[0]
    ng["gt"] = [old.get(p, "") if clip_of(p) in same else "" for p in ng.plate_id]
    ng.to_csv(f"{OUT}/plates_gt_template.csv", index=False)
    print(f"identical clips: {len(same)}/{len(nc)}")
    print("clips that differ (label these again):", [c for c in nc.index if c not in same] or "none")
    print("plates still unlabelled:", int((ng["gt"] == "").sum()), "of", len(ng))


# ------------------------------ SCORE ------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def plate_predictions(cr, k=TOP_K):
    """Plate-level output of every strategy, from the stored per-crop readings."""
    rows = []
    for (pid, cond), g in cr.groupby(["plate_id", "condition"]):
        passing = g[g.passed == 1].sort_values("Q", ascending=False)
        best = norm(passing.read.iloc[0]) if len(passing) else ""
        prop, tier = two_tier(passing.read.head(k).tolist())
        rows += [dict(plate_id=pid, condition=cond, strategy="single_best", pred=best),
                 dict(plate_id=pid, condition=cond, strategy="majority_all",
                      pred=majority(g.read.tolist())),
                 dict(plate_id=pid, condition=cond, strategy="proposed",
                      pred=prop, tier=tier, top_crop=best)]
    return pd.DataFrame(rows)


def agg(x, key="plate_id"):
    n, k = len(x), int(x.exact.sum())
    lo, hi = wilson(k, n)
    cer = 100 * x.dist.sum() / x.glen.sum() if x.glen.sum() else float("nan")
    return pd.Series({"N": n, "correct": k, "Acc_%": round(100 * k / n, 1) if n else np.nan,
                      "CI95": f"[{lo:.1f}, {hi:.1f}]", "CER_%": round(cer, 1)})


def add_err(d, col="pred"):
    d = d.copy()
    d[col] = d[col].fillna("").map(norm)
    d["exact"] = d[col] == d["gt"]
    d["dist"] = [lev(a, b) for a, b in zip(d[col], d["gt"])]
    d["glen"] = d["gt"].str.len()
    return d


def score():
    os.makedirs(f"{OUT}/results", exist_ok=True)
    cr = pd.read_csv(f"{OUT}/crop_reads.csv", dtype={"read": str}).fillna({"read": ""})
    g = pd.read_csv(f"{OUT}/plates_gt_template.csv", dtype=str).fillna("")
    g = g[(g["gt"].str.strip() != "") & (g["gt"].str.upper() != "SKIP")].copy()
    g["gt"] = g["gt"].map(norm)
    cr_all = cr.copy()                         # every tracked plate (for OCR-call counts)
    cr = cr[cr.plate_id.isin(g.plate_id)]
    conds = list(dict.fromkeys(CLIPS.values()))
    lines = []

    # T1: strategies per condition (per-frame OCR scored per crop, the rest per plate)
    pf = add_err(cr.merge(g[["plate_id", "gt"]], on="plate_id"), "read")
    pp = add_err(plate_predictions(cr).merge(g[["plate_id", "gt"]], on="plate_id"))
    t1 = []
    for cond in conds + ["All"]:
        sel = (lambda d: d) if cond == "All" else (lambda d: d[d.condition == cond])
        t1.append(dict(condition=cond, strategy="per_frame_ocr (per crop)",
                       **agg(sel(pf)).to_dict()))
        for s in ["single_best", "majority_all", "proposed"]:
            t1.append(dict(condition=cond, strategy=s,
                           **agg(sel(pp)[sel(pp).strategy == s]).to_dict()))
    t1 = pd.DataFrame(t1)
    t1.to_csv(f"{OUT}/results/T1_accuracy.csv", index=False)
    print("\nT1  Plate accuracy and CER by condition\n", t1.to_string(index=False))

    # T2: accuracy against buffer size K
    t2 = []
    for k in K_SWEEP:
        dk = add_err(plate_predictions(cr, k).merge(g[["plate_id", "gt"]], on="plate_id"))
        dk = dk[dk.strategy == "proposed"]
        for cond in conds + ["All"]:
            x = dk if cond == "All" else dk[dk.condition == cond]
            t2.append(dict(K=k, condition=cond, **agg(x).to_dict()))
    t2 = pd.DataFrame(t2)
    t2.to_csv(f"{OUT}/results/T2_acc_vs_K.csv", index=False)
    print("\nT2  Accuracy against buffer size K\n",
          t2.pivot(index="K", columns="condition", values="Acc_%").to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=300)
        for cond, mk in zip(conds + ["All"], "osD^v"):
            x = t2[t2.condition == cond]
            ax.plot(x.K, x["Acc_%"], marker=mk, lw=1.6 if cond != "All" else 2.4,
                    ls="-" if cond != "All" else "--", label=cond)
        ax.set_xlabel("Number of buffered crops per plate (K)")
        ax.set_ylabel("Plate accuracy (%)")
        ax.set_xticks(K_SWEEP); ax.set_ylim(0, 100); ax.grid(alpha=.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/results/fig_acc_vs_k.png")
        print(f"saved {OUT}/results/fig_acc_vs_k.png")
    except ImportError:
        print("matplotlib not installed: chart skipped")

    # T3: voting tiers
    pr = pp[pp.strategy == "proposed"].copy()
    pr["top_crop"] = pr.top_crop.fillna("").map(norm)
    pr["changed"] = pr.pred != pr.top_crop
    pr["top_exact"] = pr.top_crop == pr["gt"]
    t3 = []
    for tier, name in [(1, "Tier 1 (exact-match consensus)"),
                       (2, "Tier 2 (positional vote)"), (0, "Single reading")]:
        x = pr[pr.tier == tier]
        t3.append(dict(tier=name, plates=len(x),
                       share_pct=round(100 * len(x) / len(pr), 1) if len(pr) else np.nan,
                       acc_pct=round(100 * x.exact.mean(), 1) if len(x) else np.nan,
                       changed_vs_top_crop=int(x.changed.sum()),
                       fixed=int((x.exact & ~x.top_exact).sum()),
                       broke=int((~x.exact & x.top_exact).sum())))
    t3 = pd.DataFrame(t3)
    t3.to_csv(f"{OUT}/results/T3_tiers.csv", index=False)
    print("\nT3  Voting tiers (changed = output differs from the best single crop;"
          "\n    fixed/broke = changed from wrong to right / right to wrong)\n",
          t3.to_string(index=False))

    # T4: compute (OCR calls) -- per-frame OCR reads every detection
    cn = pd.read_csv(f"{OUT}/counts.csv")
    calls = cr_all.groupby("plate_id").passed.sum().clip(upper=TOP_K)
    t4 = pd.DataFrame([dict(frames=int(cn.frames.sum()),
                            ocr_calls_per_frame_ocr=int(cn.detections.sum()),
                            ocr_calls_method=int(calls.sum()),
                            reduction_pct=round(100 * (1 - calls.sum() /
                                                       max(cn.detections.sum(), 1)), 1))])
    t4.to_csv(f"{OUT}/results/T4_ocr_calls.csv", index=False)
    print("\nT4  OCR calls over all clips and all tracked plates\n",
          t4.to_string(index=False))
    print("    For latency, run benchmark_runtime.py on the same clips.")

    # LaTeX snippets
    L = ["% T1", "\\begin{tabular}{llrrrr}\\hline",
         "Condition & Strategy & $N$ & Acc. (\\%) & 95\\% CI & CER (\\%)\\\\\\hline"]
    for _, r in t1.iterrows():
        L.append(f"{r.condition} & {r.strategy.replace('_', ' ')} & {r.N} & "
                 f"{r['Acc_%']} & {r.CI95} & {r['CER_%']}\\\\")
    L += ["\\hline\\end{tabular}", "", "% T3", "\\begin{tabular}{lrrrrr}\\hline",
          "Tier & Plates & Share (\\%) & Acc. (\\%) & Changed & Fixed/Broke\\\\\\hline"]
    for _, r in t3.iterrows():
        L.append(f"{r.tier} & {r.plates} & {r.share_pct} & {r.acc_pct} & "
                 f"{r.changed_vs_top_crop} & {r.fixed}/{r.broke}\\\\")
    L += ["\\hline\\end{tabular}"]
    open(f"{OUT}/results/latex_tables.tex", "w").write("\n".join(L))
    print(f"\nLaTeX rows written to {OUT}/results/latex_tables.tex")


# ------------------------------ FIGURE -----------------------------------
def mask(img, keep=0.22, block=20):
    """Pixelate the plate text except the first ~two characters (privacy).
    The crop is first scaled to 200x80, so the blocks are large at any resolution."""
    img = cv2.resize(img, (200, 80), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    x0 = int(w * keep)
    roi = img[:, x0:]
    small = cv2.resize(roi, (max(1, roi.shape[1] // block), max(1, h // block)),
                       interpolation=cv2.INTER_LINEAR)
    img = img.copy()
    img[:, x0:] = cv2.resize(small, (roi.shape[1], h), interpolation=cv2.INTER_NEAREST)
    return img


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dirs = sorted(glob.glob(f"{OUT}/examples/*"))
    dirs = [d for d in dirs if glob.glob(f"{d}/rej_*")][:4] or dirs[:4]
    if not dirs:
        sys.exit("no examples found: run `run` first")
    fig, axes = plt.subplots(len(dirs), 2 * TOP_K, figsize=(2 * TOP_K * 1.1, len(dirs) * 0.75),
                             dpi=300, squeeze=False)
    for r, d in enumerate(dirs):
        sel = sorted(glob.glob(f"{d}/sel_*"))[:TOP_K]
        rej = sorted(glob.glob(f"{d}/rej_*"))[:TOP_K]
        for c in range(2 * TOP_K):
            ax = axes[r][c]; ax.axis("off")
            files = sel if c < TOP_K else rej
            i = c if c < TOP_K else c - TOP_K
            if i < len(files):
                im = mask(cv2.imread(files[i]))
                ax.imshow(cv2.cvtColor(cv2.resize(im, (200, 80)), cv2.COLOR_BGR2RGB))
                lab = os.path.basename(files[i]).split("_", 2)[-1].rsplit(".", 1)[0]
                ax.set_title(lab, fontsize=5, pad=1.5,
                             color="#1a7f37" if c < TOP_K else "#b42318")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.text(0.27, 0.95, "Selected (top-K by quality score Q)", ha="center", fontsize=7)
    fig.text(0.77, 0.95, "Rejected (reason)", ha="center", fontsize=7)
    os.makedirs(f"{OUT}/results", exist_ok=True)
    fig.savefig(f"{OUT}/results/fig_selected_rejected.png")
    print(f"saved {OUT}/results/fig_selected_rejected.png -- check every plate is masked")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "copygt":
        copygt(sys.argv[2])
    else:
        {"run": run, "score": score, "figure": figure}[cmd]()
