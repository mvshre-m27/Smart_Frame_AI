"""Reframing helpers: turn a crop-centre trajectory into a vertical (9:16) crop box.
Imported by infer_video.py. No need to run it directly."""
import cv2, numpy as np

def crop_box(frame_w, frame_h, cx, aspect=9 / 16):
    """cx is the crop centre in 0-1. Returns x0, x1 of the crop window (full height)."""
    cw = int(round(frame_h * aspect))
    x0 = int(np.clip(cx * frame_w - cw / 2, 0, frame_w - cw))
    return x0, x0 + cw

def draw_panel(frame, cx, label, colour):
    """Full frame with the area outside the crop dimmed and the crop box outlined."""
    h, w = frame.shape[:2]
    x0, x1 = crop_box(w, h, cx)
    out = (frame * 0.35).astype(np.uint8)
    out[:, x0:x1] = frame[:, x0:x1]
    cv2.rectangle(out, (x0, 0), (x1 - 1, h - 1), colour, 3)
    cv2.rectangle(out, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    return out

def cropped_view(frame, cx, out_h=360):
    """The actual reframed 9:16 video frame (use if you want the vertical output itself)."""
    h, w = frame.shape[:2]
    x0, x1 = crop_box(w, h, cx)
    c = frame[:, x0:x1]
    return cv2.resize(c, (int(c.shape[1] * out_h / h), out_h))
