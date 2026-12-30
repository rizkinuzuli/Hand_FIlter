#!/usr/bin/env python3
"""
Hand Tracking Filter - Flying Love & High-FPS Async
===================================================
Buka kamera, lacak tangan (MediaPipe), gambar kerangka tangan neon, dan
aktifkan filter lewat gesture (disesuaikan dengan video contoh):

  * HATI   : dua tangan membentuk hati (jempol kiri-kanan bertemu di bawah,
             ujung jari bertemu di atas)         -> FLYING LOVE
  * PETIR  : ibu jari menunjuk ke BAWAH (jari lain terlipat)
                                                 -> EXTREME THUNDERSTORM
  * LASER  : telunjuk + kelingking diangkat, jari tengah & manis
             terlipat (gaya "metal")             -> CYBERPUNK LASER CLUB

Filter mati beberapa saat setelah gesture dilepas.

Tombol:  [M] Mirror  [F] Fullscreen  [C] Ganti kamera  [D] Debug gesture
         [Q]/ESC Keluar
"""
import argparse
import colorsys
import math
import os
import random
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
except ImportError:  # pragma: no cover
    mp = None

WINDOW = "Hand Tracking Filter - Flying Love & High-FPS Async"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGERTIPS = (4, 8, 12, 16, 20)

# warna BGR
YELLOW = (0, 255, 255)
PINK = (210, 130, 255)
ICE = (255, 190, 80)
NEON = (255, 120, 255)


# --------------------------------------------------------------------------
# Util
# --------------------------------------------------------------------------
def blur_fast(img, sigma):
    """Gaussian blur murah: kecilkan -> blur -> besarkan."""
    h, w = img.shape[:2]
    k = 4
    small = cv2.resize(img, (max(1, w // k), max(1, h // k)),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(0.5, sigma / k))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def add_glow(img, layer, sigma=10, gain=1.2):
    """Tambahkan layer neon + cahaya bloom-nya ke img (in place)."""
    glow = blur_fast(layer, sigma)
    cv2.add(img, layer, dst=img)
    cv2.addWeighted(img, 1.0, glow, gain, 0, dst=img)


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thick, cv2.LINE_AA)


def hsv_bgr(h, s=1.0, v=1.0):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(b * 255), int(g * 255), int(r * 255)


def dist(a, b):
    return float(np.linalg.norm(a - b))


# --------------------------------------------------------------------------
# Kamera (thread terpisah supaya FPS tinggi)
# --------------------------------------------------------------------------
class CameraStream:
    def __init__(self, source, width=1280, height=720):
        self.width, self.height = width, height
        self.source = source
        self.is_file = not isinstance(source, int)
        self.cap = self._open(source)
        if self.cap is None:
            raise RuntimeError(f"Tidak bisa membuka kamera/video: {source}")
        self.frame = None
        self.seq = 0
        self.cap_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _open(self, src):
        if isinstance(src, int) and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            return None
        if isinstance(src, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        while self.running:
            with self.cap_lock:
                ok, frame = self.cap.read()
                fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
                if not ok and self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if not ok:
                time.sleep(0.01)
                continue
            with self.frame_lock:
                self.frame = frame
                self.seq += 1
            if self.is_file:
                time.sleep(1.0 / fps)

    def read(self):
        with self.frame_lock:
            if self.frame is None:
                return None, self.seq
            return self.frame.copy(), self.seq

    def switch_next(self, max_index=4):
        """Coba kamera berikutnya (index 0..max_index-1)."""
        if self.is_file:
            return False
        for step in range(1, max_index):
            idx = (self.source + step) % max_index
            new = self._open(idx)
            if new is not None:
                with self.cap_lock:
                    old, self.cap = self.cap, new
                    self.source = idx
                old.release()
                return True
        return False

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)
        with self.cap_lock:
            self.cap.release()


# --------------------------------------------------------------------------
# Hand tracker (MediaPipe, mode LIVE_STREAM = asinkron)
# --------------------------------------------------------------------------
def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    print("Mengunduh model hand_landmarker.task (sekali saja, ~8 MB)...")
    tmp = MODEL_PATH + ".part"
    try:
        def hook(b, bs, total):
            if total > 0:
                print(f"\r  {min(100, b * bs * 100 // total)}%", end="")
        urllib.request.urlretrieve(MODEL_URL, tmp, hook)
        os.replace(tmp, MODEL_PATH)
        print("\nSelesai.")
    except Exception as e:  # noqa
        print(f"\nGagal mengunduh model: {e}\n"
              f"Unduh manual dari:\n  {MODEL_URL}\n"
              f"lalu simpan sebagai:\n  {MODEL_PATH}")
        sys.exit(1)


class HandTracker:
    def __init__(self, num_hands=2, detect_width=640):
        if mp is None:
            print("mediapipe belum terpasang. Jalankan: pip install -r requirements.txt")
            sys.exit(1)
        ensure_model()
        self.detect_width = detect_width
        self.lock = threading.Lock()
        self.hands = []          # list (21,2) koordinat normalisasi 0..1
        self.last_ts = 0
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self._on_result,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)

    def _on_result(self, result, _image, _ts):
        hands = [np.array([[p.x, p.y] for p in h], dtype=np.float32)
                 for h in result.hand_landmarks]
        with self.lock:
            self.hands = hands

    def submit(self, bgr):
        h, w = bgr.shape[:2]
        if w > self.detect_width:
            bgr = cv2.resize(bgr, (self.detect_width, int(h * self.detect_width / w)),
                             interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        try:
            self.landmarker.detect_async(image, ts)
        except Exception:
            pass

    def latest(self):
        with self.lock:
            return list(self.hands)

    def close(self):
        self.landmarker.close()


# --------------------------------------------------------------------------
# Gesture  (semua koordinat dalam piksel layar)
# --------------------------------------------------------------------------
def hand_size(p):
    return dist(p[0], p[9]) + 1e-6


def hand_metrics(p):
    """Ukuran-ukuran bentuk tangan, dinormalisasi dengan ukuran telapak."""
    s = hand_size(p)
    # jari terlipat: ujung jari lebih dekat ke pergelangan daripada pangkalnya
    curled = [dist(p[t], p[0]) < dist(p[m], p[0]) * 0.95
              for t, m in ((8, 5), (12, 9), (16, 13), (20, 17))]
    spread = np.mean([dist(p[8], p[12]), dist(p[12], p[16]),
                      dist(p[16], p[20])]) / s            # kecil = jari merapat
    thumb_len = dist(p[4], p[0]) / s                      # besar = jempol terentang
    straight = float(np.mean([
        dist(p[m], p[t]) / (dist(p[m], p[a]) + dist(p[a], p[b]) + dist(p[b], p[t]) + 1e-6)
        for m, a, b, t in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16),
                           (17, 18, 19, 20))]))      # 1.0 = jari lurus, kecil = menekuk
    tv = p[4] - p[2]                                      # arah jempol
    return {
        "s": s,
        "curled": curled,
        "n_curled": sum(curled),
        "spread": float(spread),
        "thumb_len": float(thumb_len),
        "thumb_vec": tv,
        "straight": straight,
        "thumb_out": thumb_len > 1.0,
        "thumb_sideways": abs(tv[0]) > 0.6 * abs(tv[1]),
    }


def is_laser_hand(p, m):
    """Telunjuk + kelingking terangkat, jari tengah & manis terlipat (\\m/)."""
    def up(tip, pip):
        return dist(p[tip], p[0]) > dist(p[pip], p[0]) * 1.1
    c = m["curled"]  # urutan: telunjuk, tengah, manis, kelingking
    return (up(8, 6) and up(20, 18)
            and c[1] and c[2]
            and not c[0] and not c[3])


def is_thumbs_down(p, m):
    """Ibu jari menunjuk ke bawah, empat jari lain terlipat."""
    tv = m["thumb_vec"]
    return (m["n_curled"] >= 3
            and m["thumb_len"] > 0.85
            and tv[1] > 0 and abs(tv[1]) > 0.8 * abs(tv[0])
            and p[4][1] > p[5][1] + 0.3 * m["s"])


def classify(hands_px):
    """Kembalikan 'love' | 'thunder' | 'laser' | None."""
    if not hands_px:
        return None
    ms = [hand_metrics(p) for p in hands_px]
    if len(hands_px) == 2:
        a, b = hands_px
        s = (ms[0]["s"] + ms[1]["s"]) / 2
        thumbs = dist(a[4], b[4]) / s
        index = dist(a[8], b[8]) / s
        middle = dist(a[12], b[12]) / s
        if thumbs < 1.1 and (index < 1.6 or middle < 1.6):
            return "love"
    if any(is_thumbs_down(p, m) for p, m in zip(hands_px, ms)):
        return "thunder"
    if any(is_laser_hand(p, m) for p, m in zip(hands_px, ms)):
        return "laser"
    return None


def debug_lines(hands_px):
    out = [f"gesture: {classify(hands_px)}"]
    for i, p in enumerate(hands_px):
        m = hand_metrics(p)
        out.append(f"tangan{i}: curled={m['n_curled']} spread={m['spread']:.2f} "
                   f"thumb={m['thumb_len']:.2f} side={int(m['thumb_sideways'])} "
                   f"bend={m['straight']:.2f}")
    if len(hands_px) == 2:
        a, b = hands_px
        s = (hand_size(a) + hand_size(b)) / 2
        out.append(f"jempol-jempol={dist(a[4], b[4]) / s:.2f} "
                   f"telunjuk={dist(a[8], b[8]) / s:.2f} (hati: <1.1 & <1.6)")
    return out


# --------------------------------------------------------------------------
# Skeleton neon
# --------------------------------------------------------------------------
def draw_skeleton(frame, hands_px, color):
    if not hands_px:
        return
    layer = np.zeros_like(frame)
    for p in hands_px:
        pts = p.astype(np.int32)
        for a, b in HAND_CONNECTIONS:
            cv2.line(layer, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        # jaring antar ujung jari + garis telapak (seperti di video)
        cv2.polylines(layer, [pts[[4, 8, 12, 16, 20]]], False, color, 1, cv2.LINE_AA)
        cv2.polylines(layer, [pts[[0, 1, 5, 9, 13, 17]]], True, color, 1, cv2.LINE_AA)
        for t in (8, 12, 16, 20):
            cv2.line(layer, tuple(pts[t]), tuple(pts[0]), color, 1, cv2.LINE_AA)
        for i, q in enumerate(pts):
            cv2.circle(layer, tuple(q), 4 if i in FINGERTIPS else 2, (255, 255, 255), -1,
                       cv2.LINE_AA)
    add_glow(frame, layer, sigma=7, gain=0.9)


# --------------------------------------------------------------------------
# Efek: FLYING LOVE
# --------------------------------------------------------------------------
_t = np.linspace(0, 2 * math.pi, 48)
HEART = np.stack([16 * np.sin(_t) ** 3,
                  -(13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t) - np.cos(4 * _t))],
                 axis=1) / 17.0


class Heart:
    __slots__ = ("x", "y", "vx", "vy", "size", "life", "max_life", "phase", "color")

    def __init__(self, x, y, size):
        self.x, self.y = x, y
        self.vx = random.uniform(-30, 30)
        self.vy = -random.uniform(110, 300)
        self.size = size
        self.max_life = self.life = random.uniform(1.4, 3.2)
        self.phase = random.uniform(0, 6.28)
        self.color = random.choice([(150, 50, 255), (170, 70, 255), (190, 90, 255),
                                    (130, 40, 240)])


class LoveEffect:
    title = "FILTER: FLYING LOVE"
    title_color = (255, 210, 255)
    skeleton_color = (255, 200, 255)

    def __init__(self):
        self.hearts = []
        self.acc = 0.0
        self._edge = None

    def _edge_img(self, w, h):
        if self._edge is None or self._edge.shape[:2] != (h, w):
            yy, xx = np.mgrid[0:h, 0:w]
            dx = np.minimum(xx, w - 1 - xx) / (0.07 * w)
            dy = np.minimum(yy, h - 1 - yy) / (0.07 * h)
            m = np.clip(1 - np.minimum(dx, dy), 0, 1) ** 2
            self._edge = (m[..., None] * np.array((235, 160, 255))).astype(np.uint8)
        return self._edge

    def apply(self, frame, hands_px, dt, t):
        h, w = frame.shape[:2]
        pink = np.full_like(frame, (205, 100, 255))
        frame = cv2.addWeighted(frame, 0.62, pink, 0.38, 0)
        cv2.addWeighted(frame, 1.0, blur_fast(frame, 22), 0.25, 0, dst=frame)
        cv2.add(frame, self._edge_img(w, h), dst=frame)

        # hati keluar dari tangan dan melayang ke atas (ke wajah)
        pool = [q for p in hands_px for q in p[[0, 4, 5, 8, 9, 12, 17, 20]]]
        self.acc += dt * 60
        while self.acc >= 1 and pool and len(self.hearts) < 280:
            self.acc -= 1
            sx, sy = random.choice(pool)
            self.hearts.append(Heart(sx + random.uniform(-25, 25),
                                     sy + random.uniform(-15, 15),
                                     random.uniform(0.012, 0.045) * h * 2.2))
        self.acc = min(self.acc, 3)

        layer = np.zeros_like(frame)
        alive = []
        for ht in self.hearts:
            ht.life -= dt
            if ht.life <= 0:
                continue
            ht.x += (ht.vx + 25 * math.sin(t * 3 + ht.phase)) * dt
            ht.y += ht.vy * dt
            fade = min(1.0, ht.life / ht.max_life * 2)
            pts = (HEART * ht.size + (ht.x, ht.y)).astype(np.int32)
            col = tuple(int(c * fade) for c in ht.color)
            cv2.fillPoly(layer, [pts], col, cv2.LINE_AA)
            cv2.polylines(layer, [pts], True, (int(255 * fade), int(190 * fade), int(255 * fade)),
                          1, cv2.LINE_AA)
            if ht.size > 14 and random.random() < 0.5:   # kilau kecil
                cv2.circle(layer, (int(ht.x), int(ht.y - ht.size * 0.1)), 1,
                           (255, 255, 255), -1)
            alive.append(ht)
        self.hearts = alive
        mask = layer.max(axis=2) > 0                      # hati menimpa latar, bukan menambah
        frame[mask] = (layer[mask] * 0.8 + frame[mask] * 0.2).astype(np.uint8)
        cv2.addWeighted(frame, 1.0, blur_fast(layer, 9), 0.6, 0, dst=frame)
        return frame


# --------------------------------------------------------------------------
# Efek: EXTREME THUNDERSTORM
# --------------------------------------------------------------------------
class ThunderEffect:
    title = "FILTER: EXTREME THUNDERSTORM"
    title_color = (255, 225, 170)
    skeleton_color = (255, 170, 70)

    def __init__(self):
        self.n = 240
        self.drops = None
        self.next_bolt = time.time() + 0.5
        self.bolt = None
        self.bolt_age = 9.0
        self.ripples = []

    def _make_bolt(self, w, h):
        x, y = random.uniform(0.1, 0.9) * w, 0.0
        end = random.uniform(0.5, 0.95) * h
        main, branches = [(x, y)], []
        while y < end:
            y += random.uniform(14, 38)
            x += random.uniform(-34, 34)
            main.append((x, y))
            if random.random() < 0.18:
                bx, by, br = x, y, [(x, y)]
                for _ in range(random.randint(3, 6)):
                    bx += random.uniform(-10, 40) * random.choice((-1, 1))
                    by += random.uniform(10, 28)
                    br.append((bx, by))
                branches.append(br)
        return [main] + branches

    def apply(self, frame, hands_px, dt, t):
        h, w = frame.shape[:2]
        if self.drops is None or self.drops.shape[0] != self.n:
            self.drops = np.column_stack([
                np.random.uniform(-0.2 * w, 1.3 * w, self.n),
                np.random.uniform(0, h, self.n),
                np.random.uniform(900, 1700, self.n),
                np.random.uniform(16, 40, self.n)])

        blue = np.full_like(frame, (240, 160, 80))
        frame = cv2.addWeighted(frame, 0.55, blue, 0.45, 0)

        d = self.drops
        d[:, 1] += d[:, 2] * dt
        d[:, 0] -= d[:, 2] * dt * 0.2
        reset = d[:, 1] > h
        d[reset, 1] = np.random.uniform(-80, 0, reset.sum())
        d[reset, 0] = np.random.uniform(0, 1.3 * w, reset.sum())
        layer = np.zeros_like(frame)
        for x, y, v, ln in d:
            cv2.line(layer, (int(x), int(y)), (int(x + ln * 0.2), int(y - ln)),
                     (255, 245, 235), 1, cv2.LINE_AA)

        # riak air di bagian bawah
        if random.random() < dt * 14:
            self.ripples.append([random.uniform(0.05, 0.95) * w,
                                 random.uniform(0.86, 0.97) * h, 0.0])
        alive = []
        for r in self.ripples:
            r[2] += dt
            if r[2] < 0.7:
                rad = int(6 + r[2] * 60)
                cv2.ellipse(layer, (int(r[0]), int(r[1])), (rad, max(2, rad // 3)),
                            0, 0, 360, (255, 235, 215), 1, cv2.LINE_AA)
                alive.append(r)
        self.ripples = alive
        cv2.add(frame, layer, dst=frame)

        now = time.time()
        if now >= self.next_bolt:
            self.bolt = self._make_bolt(w, h)
            self.bolt_age = 0.0
            self.next_bolt = now + random.uniform(0.5, 1.8)
        self.bolt_age += dt
        if self.bolt is not None and self.bolt_age < 0.4:
            flash = max(0.0, 1 - self.bolt_age / 0.4)
            if self.bolt_age < 0.15:
                cv2.addWeighted(frame, 1 - 0.35 * flash, np.full_like(frame, 255),
                                0.35 * flash, 0, dst=frame)
            bl = np.zeros_like(frame)
            for i, poly in enumerate(self.bolt):
                pts = np.array(poly, np.int32)
                cv2.polylines(bl, [pts], False, (255, 255, 255), 3 if i == 0 else 1,
                              cv2.LINE_AA)
            bl = (bl.astype(np.float32) * flash).astype(np.uint8)
            add_glow(frame, bl, sigma=12, gain=1.6)
        return frame


# --------------------------------------------------------------------------
# Efek: CYBERPUNK LASER CLUB
# --------------------------------------------------------------------------
class LaserEffect:
    title = "FILTER: CYBERPUNK LASER CLUB"
    title_color = (0, 255, 255)
    skeleton_color = (255, 200, 60)

    def __init__(self):
        self.bars = np.zeros(48, np.float32)
        self._grad = None

    def _gradient(self, w, h):
        if self._grad is None or self._grad.shape[1] != w:
            x = np.linspace(0, 1, w, dtype=np.float32)
            r = 0.5 + 0.5 * np.sin(2 * math.pi * x)
            b = 0.7 + 0.3 * np.sin(2 * math.pi * x + 2.0)
            g = 0.15 + 0.15 * np.sin(2 * math.pi * x + 4.0)
            row = np.stack([b, g, r], axis=1) * 255
            self._grad = np.tile(row[None], (h, 1, 1)).astype(np.uint8)
        return self._grad

    def apply(self, frame, hands_px, dt, t):
        h, w = frame.shape[:2]
        grad = np.roll(self._gradient(w, h), int(t * 120) % w, axis=1)
        frame = cv2.addWeighted(frame, 0.5, grad, 0.5, 0)
        frame = (frame.astype(np.float32) * 0.85).astype(np.uint8)

        layer = np.zeros_like(frame)
        ox, oy = w // 2, 34

        # lantai grid perspektif (hijau)
        y0 = int(h * 0.62)
        green = (90, 255, 120)
        for k in range(1, 12):
            f = ((k + (t * 1.2) % 1.0) / 12.0) ** 2
            y = int(y0 + (h - y0) * f)
            cv2.line(layer, (0, y), (w, y), green, 1, cv2.LINE_AA)
        for k in range(-10, 11):
            cv2.line(layer, (ox, y0), (int(ox + k * w * 0.16), h), green, 1, cv2.LINE_AA)

        # sinar laser dari bola disko + dari sudut
        n = 14
        for i in range(n):
            ang = math.pi / 2 + (i - (n - 1) / 2) * 0.14 + math.sin(t * 1.4 + i * 0.7) * 0.45
            ex, ey = ox + math.cos(ang) * 2 * h, oy + math.sin(ang) * 2 * h
            cv2.line(layer, (ox, oy), (int(ex), int(ey)), hsv_bgr(t * 0.2 + i / n),
                     2, cv2.LINE_AA)
        for i, (cx, cy) in enumerate(((0, 0), (w, 0), (0, h * 0.5), (w, h * 0.5))):
            ang = (math.pi / 4 if cx == 0 else 3 * math.pi / 4) + math.sin(t * 1.1 + i) * 0.5
            cv2.line(layer, (int(cx), int(cy)),
                     (int(cx + math.cos(ang) * 2 * w), int(cy + math.sin(ang) * 2 * w)),
                     hsv_bgr(t * 0.3 + i * 0.25), 2, cv2.LINE_AA)

        # bola disko berwarna
        cv2.circle(layer, (ox, oy), 22, (60, 60, 60), -1, cv2.LINE_AA)
        for gx in range(-2, 3):
            for gy in range(-2, 3):
                if gx * gx + gy * gy <= 5:
                    cv2.circle(layer, (ox + gx * 8, oy + gy * 8), 3,
                               hsv_bgr(random.random()), -1)
        # cincin sudut + bingkai kuning
        ring = hsv_bgr(t * 0.4)
        cv2.circle(layer, (26, 26), 14, ring, 2, cv2.LINE_AA)
        cv2.circle(layer, (w - 26, 26), 14, hsv_bgr(t * 0.4 + 0.5), 2, cv2.LINE_AA)
        cv2.rectangle(layer, (1, 1), (w - 2, h - 2), hsv_bgr(0.15 + 0.1 * math.sin(t * 2)), 3)

        # equalizer
        nb = len(self.bars)
        target = np.clip(0.4 + 0.3 * np.sin(t * 4 + np.arange(nb) * 0.55) +
                         np.random.uniform(-0.25, 0.25, nb), 0.03, 1)
        self.bars += (target - self.bars) * min(1.0, dt * 14)
        bw = w / nb
        for i, v in enumerate(self.bars):
            x0, x1 = int(i * bw + 2), int((i + 1) * bw - 2)
            y0b = int(h - 4 - v * h * 0.25)
            cv2.rectangle(layer, (x0, y0b), (x1, h - 4), hsv_bgr(i / nb + t * 0.1), -1)
        add_glow(frame, layer, sigma=8, gain=0.9)

        # bola cahaya berwarna di tangan (seperti di video)
        blobs = np.zeros_like(frame)
        spots = [q for p in hands_px for q in p[[0, 8, 12, 20]]]
        if not spots:
            spots = [(w * (0.3 + 0.4 * math.sin(t + i)), h * 0.55) for i in range(3)]
        for i, (x, y) in enumerate(spots[:8]):
            cv2.circle(blobs, (int(x), int(y)), int(h * 0.05),
                       hsv_bgr(t * 0.3 + i * 0.22), -1, cv2.LINE_AA)
        add_glow(frame, blobs, sigma=18, gain=1.3)
        return frame


EFFECTS = {"love": LoveEffect, "thunder": ThunderEffect, "laser": LaserEffect}


class FilterManager:
    """Filter hanya aktif selama gesture ditahan (dengan jeda singkat)."""

    HOLD_FRAMES = 3      # gesture harus stabil sekian frame sebelum filter ganti
    GRACE = 0.5          # detik filter bertahan setelah gesture terlepas
    GRACE_BY_EFFECT = {"laser": 3.0}   # efek laser/saber bertahan lebih lama

    def __init__(self):
        self.effects = {k: cls() for k, cls in EFFECTS.items()}
        self.active = None
        self.candidate, self.count = None, 0
        self.last_gesture_time = 0.0

    def update(self, hands_px):
        now = time.time()
        g = classify(hands_px) if hands_px else None
        if g is None:
            self.candidate, self.count = None, 0
            grace = self.GRACE_BY_EFFECT.get(self.active, self.GRACE)
            if self.active and now - self.last_gesture_time > grace:
                self.active = None
            return
        if g == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = g, 1
        if g == self.active:
            self.last_gesture_time = now
        elif self.count >= self.HOLD_FRAMES:
            self.active = g
            self.last_gesture_time = now

    @property
    def effect(self):
        return self.effects.get(self.active) if self.active else None


# --------------------------------------------------------------------------
# HUD
# --------------------------------------------------------------------------
def draw_hud(frame, fps, mirror, effect):
    h, w = frame.shape[:2]
    text = (f"FPS: {fps:.0f} (Async) | [M] Mirror: {'ON' if mirror else 'OFF'} | "
            f"[F] Fullscreen | [C] Kamera | [Q] Keluar")
    scale = max(0.4, min(0.6, w / 1600))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0, y0 = 8, h - th - 22
    ov = frame.copy()
    cv2.rectangle(ov, (x0 - 6, y0 - 6), (x0 + tw + 10, y0 + th + 12), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, dst=frame)
    put_text(frame, text, (x0, y0 + th + 2), scale)
    if effect:
        put_text(frame, effect.title, (14, 30), 0.8, effect.title_color, 2)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_source(s):
    return int(s) if s.isdigit() else s


def main():
    ap = argparse.ArgumentParser(description="Hand Tracking Filter")
    ap.add_argument("--camera", default="0", help="index kamera (0,1,..) atau path video")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--mirror", action="store_true", help="mulai dengan mirror ON")
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    tracker = HandTracker()
    try:
        cam = CameraStream(parse_source(args.camera), args.width, args.height)
    except RuntimeError as e:
        print(e)
        print("Coba: python main.py --camera 1")
        sys.exit(1)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1024, 576)
    fullscreen = args.fullscreen
    if fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    mirror = args.mirror
    debug = False
    manager = FilterManager()
    last_seq, fps, last_t = -1, 0.0, time.perf_counter()
    toast, toast_until = "", 0.0

    try:
        while True:
            frame, seq = cam.read()
            if frame is None or seq == last_seq:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            last_seq = seq
            now = time.perf_counter()
            dt = max(1e-3, now - last_t)
            last_t = now
            fps = fps * 0.9 + (1.0 / dt) * 0.1 if fps else 1.0 / dt

            if mirror:
                frame = cv2.flip(frame, 1)
            tracker.submit(frame)

            h, w = frame.shape[:2]
            hands_px = [p * np.array([w, h], np.float32) for p in tracker.latest()]
            manager.update(hands_px)

            eff = manager.effect
            if eff:
                frame = eff.apply(frame, hands_px, min(dt, 0.1), time.time())
            draw_skeleton(frame, hands_px, eff.skeleton_color if eff else YELLOW)
            draw_hud(frame, fps, mirror, eff)
            if debug:
                for i, line in enumerate(debug_lines(hands_px)):
                    put_text(frame, line, (14, 60 + i * 24), 0.55, (0, 255, 255), 1)
            if time.time() < toast_until:
                put_text(frame, toast, (14, h - 70), 0.7, (0, 255, 255), 2)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("d"):
                debug = not debug
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key == ord("c"):
                ok = cam.switch_next()
                toast = f"Kamera {cam.source}" if ok else "Tidak ada kamera lain"
                toast_until = time.time() + 2
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
