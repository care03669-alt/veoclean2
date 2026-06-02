"""
watermark_remover.py
Menghapus watermark Veo menggunakan:
  1. OpenCV – deteksi watermark via template matching + thresholding
  2. LaMa   – AI inpainting untuk mengisi area yang dihapus
  3. FFmpeg  – rekonstruksi video akhir
"""

import os
import cv2
import numpy as np
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Callable, Optional


# ── Konfigurasi posisi watermark Veo ─────────────────────────────────────────

VEO_WATERMARK_REGIONS = {
    "auto":  None,           # deteksi otomatis
    "tl":    (0.0,  0.0,  0.15, 0.08),   # x1,y1,x2,y2 (rasio)
    "tc":    (0.35, 0.0,  0.65, 0.08),
    "tr":    (0.82, 0.0,  1.0,  0.08),
    "ml":    (0.0,  0.45, 0.15, 0.55),
    "mr":    (0.85, 0.45, 1.0,  0.55),
    "bl":    (0.0,  0.88, 0.20, 1.0),
    "bc":    (0.35, 0.88, 0.65, 1.0),
    "br":    (0.78, 0.88, 1.0,  1.0),    # ← posisi umum watermark Veo
}


def remove_watermark_lama(
    input_path: str,
    output_path: str,
    intensity: int = 85,
    radius: int = 24,
    position: str = "auto",
    progress_callback: Optional[Callable] = None,
) -> None:
    """
    Pipeline utama penghapusan watermark.
    Steps:
      1. Extract frames dari video
      2. Detect watermark mask (per-frame atau sekali)
      3. Inpainting setiap frame dengan LaMa / fallback OpenCV
      4. Rekonstruksi video + audio dari FFmpeg
    """

    def cb(step, pct):
        if progress_callback:
            progress_callback(step, pct)

    tmp_dir = Path(tempfile.mkdtemp(prefix="veoclean_"))
    frames_dir = tmp_dir / "frames"
    inpainted_dir = tmp_dir / "inpainted"
    frames_dir.mkdir(); inpainted_dir.mkdir()

    try:
        # ── Step 1: Extract frames ────────────────────────────────────────────
        cb(1, 5)
        video_info = get_video_info(input_path)
        fps = video_info["fps"]
        extract_frames(input_path, frames_dir)
        frame_files = sorted(frames_dir.glob("*.png"))
        total = len(frame_files)
        if total == 0:
            raise RuntimeError("Tidak ada frame yang dapat diekstrak dari video")

        # ── Step 2: Detect watermark mask ─────────────────────────────────────
        cb(2, 20)
        sample_frame = cv2.imread(str(frame_files[0]))
        h, w = sample_frame.shape[:2]
        mask = detect_watermark_mask(sample_frame, position, radius, w, h)

        # ── Step 3: Inpaint setiap frame ──────────────────────────────────────
        cb(3, 30)
        use_lama = check_lama_available()

        for i, frame_path in enumerate(frame_files):
            pct = 30 + int((i / total) * 55)
            if i % 10 == 0:
                cb(3, pct)

            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            # Inpainting
            if use_lama:
                result = inpaint_lama(frame, mask, intensity)
            else:
                result = inpaint_opencv(frame, mask, radius)

            out_path = inpainted_dir / frame_path.name
            cv2.imwrite(str(out_path), result, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        # ── Step 4: Rekonstruksi video ────────────────────────────────────────
        cb(4, 86)
        reconstruct_video(input_path, inpainted_dir, output_path, fps, video_info)

        cb(5, 100)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ── Utilitas Video ────────────────────────────────────────────────────────────

def get_video_info(path: str) -> dict:
    """Ambil metadata video menggunakan FFprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", path
    ]
    import json, subprocess
    result = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(result.stdout)
    video_stream = next(
        (s for s in data.get("streams", []) if s["codec_type"] == "video"), {}
    )
    # Parse fps
    fps_str = video_stream.get("r_frame_rate", "30/1")
    num, den = fps_str.split("/")
    fps = float(num) / float(den)
    has_audio = any(s["codec_type"] == "audio" for s in data.get("streams", []))
    return {
        "fps": fps,
        "width": int(video_stream.get("width", 1920)),
        "height": int(video_stream.get("height", 1080)),
        "has_audio": has_audio,
        "duration": float(video_stream.get("duration", 0)),
    }


def extract_frames(video_path: str, out_dir: Path) -> None:
    """Extract semua frame dari video menggunakan FFmpeg."""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-q:v", "1",
        str(out_dir / "%06d.png"),
        "-y", "-loglevel", "error"
    ]
    subprocess.run(cmd, check=True)


def reconstruct_video(
    original_path: str,
    frames_dir: Path,
    output_path: str,
    fps: float,
    info: dict,
) -> None:
    """Gabungkan frame + audio jadi video final menggunakan FFmpeg."""
    frame_pattern = str(frames_dir / "%06d.png")

    if info.get("has_audio"):
        cmd = [
            "ffmpeg",
            "-framerate", str(fps),
            "-i", frame_pattern,
            "-i", original_path,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "fast",
            "-c:a", "copy",
            "-movflags", "+faststart",
            output_path,
            "-y", "-loglevel", "error"
        ]
    else:
        cmd = [
            "ffmpeg",
            "-framerate", str(fps),
            "-i", frame_pattern,
            "-c:v", "libx264",
            "-crf", "18",
            "-preset", "fast",
            "-movflags", "+faststart",
            output_path,
            "-y", "-loglevel", "error"
        ]

    subprocess.run(cmd, check=True)


# ── Deteksi Watermark ─────────────────────────────────────────────────────────

def detect_watermark_mask(
    frame: np.ndarray,
    position: str,
    radius: int,
    w: int,
    h: int,
) -> np.ndarray:
    """
    Buat mask area watermark.
    Jika position == 'auto': gunakan deteksi otomatis berdasarkan
    brightness/opacity anomaly di sudut-sudut frame.
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    if position != "auto" and position in VEO_WATERMARK_REGIONS:
        x1r, y1r, x2r, y2r = VEO_WATERMARK_REGIONS[position]
        x1, y1 = int(x1r * w), int(y1r * h)
        x2, y2 = int(x2r * w), int(y2r * h)
        mask[y1:y2, x1:x2] = 255
    else:
        # Auto-detect: periksa 4 sudut untuk anomali
        mask = auto_detect_watermark(frame, mask, radius)

    # Dilate mask sedikit agar tepi tertutup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


def auto_detect_watermark(
    frame: np.ndarray,
    mask: np.ndarray,
    radius: int,
) -> np.ndarray:
    """
    Deteksi otomatis watermark semi-transparan di sudut frame.
    Strategi: konversi ke HSV, cari area dengan saturasi rendah
    (biasanya teks/logo putih semi-transparan) di tepi frame.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Watermark biasanya memiliki value tinggi, saturasi rendah
    low_sat = (hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 180)

    # Hanya perhatikan tepi frame (20% dari setiap sisi)
    edge_mask = np.zeros((h, w), dtype=bool)
    bx, by = w // 5, h // 5
    # Sudut-sudut
    edge_mask[:by, :bx] = True          # top-left
    edge_mask[:by, -bx:] = True         # top-right
    edge_mask[-by:, :bx] = True         # bottom-left
    edge_mask[-by:, -bx:] = True        # bottom-right
    # Strip atas/bawah
    edge_mask[:int(h * 0.1), :] = True
    edge_mask[-int(h * 0.1):, :] = True

    candidate = (low_sat & edge_mask).astype(np.uint8) * 255

    # Morph open untuk hilangkan noise kecil
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)

    # Jika area terdeteksi terlalu kecil, fallback ke pojok kanan bawah
    # (posisi watermark Veo paling umum)
    if cv2.countNonZero(candidate) < 100:
        x1, y1 = int(w * 0.78), int(h * 0.88)
        candidate[y1:, x1:] = 255

    return candidate


# ── Inpainting ────────────────────────────────────────────────────────────────

def check_lama_available() -> bool:
    """Cek apakah model LaMa tersedia."""
    try:
        import torch
        model_path = Path("models/lama_model.pt")
        return model_path.exists()
    except ImportError:
        return False


def inpaint_lama(
    frame: np.ndarray,
    mask: np.ndarray,
    intensity: int,
) -> np.ndarray:
    """
    Inpainting menggunakan LaMa (Large Mask inpainting).
    Dipanggil hanya jika model tersedia.
    """
    import torch
    from torchvision import transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model (cached setelah load pertama)
    if not hasattr(inpaint_lama, "_model"):
        inpaint_lama._model = torch.jit.load(
            "models/lama_model.pt", map_location=device
        ).eval()

    model = inpaint_lama._model

    h, w = frame.shape[:2]
    # Pad agar bisa dibagi 8
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    frame_padded = cv2.copyMakeBorder(frame, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    mask_padded  = cv2.copyMakeBorder(mask,  0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    # Konversi ke tensor
    img_t = torch.from_numpy(frame_padded.astype(np.float32) / 255.0)
    img_t = img_t.permute(2, 0, 1).unsqueeze(0).to(device)  # [1,3,H,W]

    msk_t = torch.from_numpy(mask_padded.astype(np.float32) / 255.0)
    msk_t = msk_t.unsqueeze(0).unsqueeze(0).to(device)       # [1,1,H,W]

    with torch.no_grad():
        output = model(img_t, msk_t)

    result = output[0].permute(1, 2, 0).cpu().numpy()
    result = (result * 255).clip(0, 255).astype(np.uint8)
    result = result[:h, :w]  # crop padding

    # Blend berdasarkan intensity
    alpha = intensity / 100.0
    blended = cv2.addWeighted(result, alpha, frame, 1 - alpha, 0)
    return blended


def inpaint_opencv(
    frame: np.ndarray,
    mask: np.ndarray,
    radius: int,
) -> np.ndarray:
    """
    Fallback: Inpainting OpenCV Telea algorithm.
    Lebih cepat, kualitas cukup baik untuk watermark kecil.
    """
    if cv2.countNonZero(mask) == 0:
        return frame
    result = cv2.inpaint(frame, mask, radius, cv2.INPAINT_TELEA)
    return result
