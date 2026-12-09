"""
40 m UAV Video Frame Extraction & OpenCV SCANS Panoramic Stitching (Section 4.2).
Extracts frames from continuous nadir flight video (1920 x 1080), uniformly selects
K overlapping key frames (default K=26 from 122 extracted frames, >75% overlap),
and stitches them with cv2.Stitcher_create(cv2.Stitcher_SCANS).
"""

import argparse
import os

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Extract frames from 40 m UAV video and stitch rooftop mosaic.")
    parser.add_argument("--video", required=True, help="Path to 40 m UAV flight MP4/MOV video.")
    parser.add_argument("--extract-step", type=int, default=1, help="Frame sampling stride during video extraction.")
    parser.add_argument("--num-keyframes", type=int, default=26, help="Number of evenly spaced overlapping key frames to stitch.")
    parser.add_argument("--out-dir", default="./outputs/stitch_40m", help="Output directory for frames and stitched mosaic.")
    args = parser.parse_args()

    frames_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {args.video}")

    extracted = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % args.extract_step == 0:
            fpath = os.path.join(frames_dir, f"frame_{len(extracted):04d}.jpg")
            cv2.imwrite(fpath, frame)
            extracted.append(frame)
        idx += 1
    cap.release()

    print(f"Extracted {len(extracted)} frames (native resolution: {extracted[0].shape[1]}x{extracted[0].shape[0]})")

    # Select evenly spaced overlapping key frames
    k = min(args.num_keyframes, len(extracted))
    indices = np.linspace(0, len(extracted) - 1, k, dtype=int)
    keyframes = [extracted[i] for i in indices]
    print(f"Selected {len(keyframes)} evenly spaced key frames for OpenCV SCANS stitching.")

    stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
    status, panorama = stitcher.stitch(keyframes)
    if status != cv2.Stitcher_OK:
        raise RuntimeError(f"OpenCV Stitcher failed with status code {status}")

    out_mosaic = os.path.join(args.out_dir, "opencv_40m_stitched.jpg")
    cv2.imwrite(out_mosaic, panorama)
    print(f"Stitched rooftop mosaic ({panorama.shape[1]}x{panorama.shape[0]}) -> {out_mosaic}")


if __name__ == "__main__":
    main()
