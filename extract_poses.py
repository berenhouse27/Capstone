import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


# clip_paths = Path("drive/MyDrive/labeled-touches")
# clip_paths = Path("Data/labeled-touches")

out_dir = clip_paths.parent / 'pose-data'        # one folder per clip so reruns don't collide
out_dir.mkdir(exist_ok=True)

model = YOLO("yolo26x-pose.pt")

for class_path in clip_paths.iterdir():
  output_folder = out_dir / class_path.stem
  for clip_path in class_path.iterdir():
    name = clip_path.stem
    clip_output = output_folder / name
    clip_output.mkdir(exist_ok=True, parents=True)
    results = model.track(
        clip_path,
        tracker="bytetrack.yaml",
        conf=0.5,
        classes=[0],
        save=True,                            # annotated video
        project=str(output_folder.resolve()),
        name=name,
        exist_ok=True,
        stream=True,
    )

    names = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
            "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
            "l_knee", "r_knee", "l_ankle", "r_ankle"]
    header = ["frame", "track_id"] + [f"{n}_{s}" for n in names for s in ("x", "y", "conf")]

    cap = cv2.VideoCapture(clip_path)
    meta = {
        "video": name,
        "label": class_path.stem,
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    }
    cap.release()

    csv_path = clip_output /"pose.csv"

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for frame_num, r in enumerate(results):
            if r.boxes.id is None:
                continue
            ids = r.boxes.id.int().tolist()
            xy = r.keypoints.xy.tolist()
            cf = r.keypoints.conf.tolist()
            for tid, pts, confs in zip(ids, xy, cf):
                row = [frame_num, tid]
                for (x, y), c in zip(pts, confs):
                    row += [round(x, 2), round(y, 2), round(c, 4)]
                w.writerow(row)

    with open(clip_output / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    
   


