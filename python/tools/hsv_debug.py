"""Run the HSV balloon detector live on a blimp camera, without ROS, and save what it sees.

Uses the installed BlobDetectorClass and the same camera settings as camera_node.py.
Saves every left-camera frame plus dets.csv (frame, x, y, width; -1 = no detection)
to /root/hsv_debug/<name>/, so a run can be re-checked offline.

Usage (stop blimp_vision first, only one program can use the camera):
    source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
    python3 hsv_debug.py <name> [seconds]
"""
import sys, os, time, cv2
from blimp_vision.blob_detector import BlobDetectorClass

name = sys.argv[1]; secs = float(sys.argv[2]) if len(sys.argv) > 2 else 10
out = f'/root/hsv_debug/{name}'; os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture('/dev/video0')
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
d = BlobDetectorClass(); n = hits = 0; log = open(f'{out}/dets.csv', 'w')
end = time.time() + secs
while time.time() < end:
    ok, f = cap.read()
    if not ok: continue
    left = f[:, :f.shape[1] // 2].copy(); n += 1
    det = d.contour_find_ball(left)
    cv2.imwrite(f'{out}/{n:04d}.jpg', left, [cv2.IMWRITE_JPEG_QUALITY, 98])
    if det is not None:
        hits += 1; log.write(f'{n},{det.bbox[0]:.0f},{det.bbox[1]:.0f},{det.bbox[2]:.0f}\n')
    else:
        log.write(f'{n},-1,-1,-1\n')
log.close()
print(f'frames: {n}  detected: {hits} ({100 * hits / max(n, 1):.0f}%)  saved to {out}')
