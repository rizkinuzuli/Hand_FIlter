# Hand Tracking Filter - Flying Love & High-FPS Async

Kamera + pelacakan tangan (MediaPipe) dengan filter berbasis gesture.

## Cara menjalankan
Butuh Python 3.9 - 3.12 (disarankan 3.11) dan webcam.

- **Windows:** klik dua kali `run.bat`
- **Linux/Mac:** `bash run.sh`

Saat pertama kali, paket di-install otomatis dan model tangan (~8 MB) diunduh
otomatis (perlu internet sekali saja).

Manual:
```
pip install -r requirements.txt
python main.py
```

## Gesture
| Gesture | Filter |
|---|---|
| Dua tangan membentuk hati (jempol & telunjuk saling menempel) | Flying Love (hati pink terbang) |
| Dua telapak tangan terbuka | Extreme Thunderstorm (hujan + petir) |
| Tanda V (telunjuk + tengah) | Cyberpunk Laser Club (laser + equalizer) |

Tangan hilang > 1 detik -> filter mati.

## Tombol
`M` mirror - `F` fullscreen - `C` ganti kamera - `Q` / `ESC` keluar

## Opsi
```
python main.py --camera 1          # pakai kamera ke-2
python main.py --camera video.mp4  # tes dengan file video
python main.py --mirror --fullscreen
python main.py --width 640 --height 480   # kalau FPS rendah
```

## Tips FPS
Kamera dibaca di thread terpisah dan MediaPipe berjalan mode LIVE_STREAM
(asinkron), jadi tampilan tidak menunggu deteksi. Kalau masih berat, turunkan
resolusi dengan `--width 640 --height 480`.
