"""
Add missing frame entries to sample_data.json and sample.json for CAM_FRONT_WIDE.

This script:
- Backs up both JSON files with a timestamped suffix.
- Clones the calibrated_sensor_token and ego_pose_token from an existing CAM_FRONT_WIDE entry.
- Adds frames 1, 2, and 22 with new tokens and estimated timestamps.

Adjust the FRAME_NUMS list or timestamp logic as needed before running.
"""

import json
import time
import uuid
from pathlib import Path
import shutil


# --- Configuration ---
# Directory containing annotation/sample_data.json and annotation/sample.json
ANNOTATION_DIR = Path(
    "/home/taozhong/workspace/t4dataset/comlops/synthesis/format_corrected/co-mlops_synthesis_dataset_20251201_1_dog/annotation"
)

# Frames to add for CAM_FRONT_WIDE
FRAME_NUMS = list(range(94))

# Base timestamp approximation (microseconds); adjust if you have exact times
BASE_TS = 1724221715000000
# Approx per-frame delta in microseconds (set to your capture rate; 30ms here)
FRAME_DELTA_US = 30000


def main():
    sd_path = ANNOTATION_DIR / "sample_data.json"
    s_path = ANNOTATION_DIR / "sample.json"
    if not sd_path.exists() or not s_path.exists():
        raise FileNotFoundError("sample_data.json or sample.json not found in annotation dir")

    # Backup
    ts = time.strftime("%Y%m%d-%H%M%S")
    shutil.copy(sd_path, sd_path.with_suffix(f".json.bak-{ts}"))
    shutil.copy(s_path, s_path.with_suffix(f".json.bak-{ts}"))

    sample_data = json.loads(sd_path.read_text())
    samples = json.loads(s_path.read_text())

    # Grab a reference CAM_FRONT_WIDE entry
    try:
        cam_fw_entry = next(x for x in sample_data if x["filename"].startswith("data/CAM_FRONT_WIDE/"))
    except StopIteration:
        raise RuntimeError("No CAM_FRONT_WIDE entry found in sample_data.json to clone tokens from.")

    calib = cam_fw_entry["calibrated_sensor_token"]
    ego = cam_fw_entry["ego_pose_token"]
    scene_token = samples[0]["scene_token"]

    def add_frame(frame_no: int):
        sample_token = uuid.uuid4().hex
        token = uuid.uuid4().hex
        fname = f"data/CAM_FRONT_WIDE/{frame_no:05d}.jpg"
        ts_est = BASE_TS + frame_no * FRAME_DELTA_US
        sd_entry = {
            "token": token,
            "sample_token": sample_token,
            "ego_pose_token": ego,
            "calibrated_sensor_token": calib,
            "filename": fname,
            "fileformat": "jpg",
            "width": cam_fw_entry.get("width", 2880),
            "height": cam_fw_entry.get("height", 1860),
            "timestamp": ts_est,
            "is_key_frame": True,
            "next": "",
            "prev": "",
            "is_valid": True,
        }
        sample_entry = {
            "token": sample_token,
            "timestamp": ts_est,
            "scene_token": scene_token,
            "next": "",
            "prev": "",
        }
        sample_data.append(sd_entry)
        samples.append(sample_entry)

    for fno in FRAME_NUMS:
        add_frame(fno)

    sd_path.write_text(json.dumps(sample_data, indent=4))
    s_path.write_text(json.dumps(samples, indent=4))
    print(f"Added frames {FRAME_NUMS} for CAM_FRONT_WIDE. Backups saved with suffix .bak-{ts}")


if __name__ == "__main__":
    main()


