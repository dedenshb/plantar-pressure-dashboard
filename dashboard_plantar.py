import tkinter as tk
import numpy as np
import os
import csv
import time
from datetime import datetime

# ==========================================================
# KONFIGURASI UTAMA (Ubah ke False saat ESP32-S3 terhubung)
# ==========================================================
SIMULATION_MODE = True
SERIAL_PORT = "COM3" if os.name == "nt" else "/dev/ttyACM0"
BAUD_RATE = 115200

# Koordinat normalisasi 8 titik sensor KIRI sesuai konsep visual
# (x: 0=Luar/Lateral, 1=Dalam/Medial; y: 0=Ujung Jari, 1=Tumit)
SENSOR_COORDS_LEFT = [
    (0.64, 0.21),  # 1: Ibu Jari (Great Toe)
    (0.50, 0.33),  # 2: Forefoot Tengah
    (0.28, 0.41),  # 3: Forefoot Luar (Lateral)
    (0.72, 0.41),  # 4: Forefoot Dalam (Medial)
    (0.36, 0.63),  # 5: Midfoot Luar (Lateral)
    (0.64, 0.63),  # 6: Midfoot Dalam (Medial)
    (0.38, 0.83),  # 7: Tumit Luar (Rearfoot Lateral)
    (0.62, 0.83),  # 8: Tumit Dalam (Rearfoot Medial)
]
# Kaki KANAN dicerminkan secara horizontal
SENSOR_COORDS_RIGHT = [(1.0 - x, y) for (x, y) in SENSOR_COORDS_LEFT]

ZONE_LABELS = [
    "Ibu Jari", "Forefoot Tengah", "Forefoot Luar", "Forefoot Dalam",
    "Midfoot Luar", "Midfoot Dalam", "Tumit Luar", "Tumit Dalam"
]

# Preset statis (nilai ternormalisasi 0.0 - 1.0, tidak bergerak-gerak)
STATIC_PRESETS = {
    "KONSEP": {
        "label": "Pratinjau Konsep (Statis)",
        "left":  np.array([0.78, 0.94, 0.48, 0.88, 0.14, 0.12, 0.58, 0.54]),
        "right": np.array([0.42, 0.52, 0.35, 0.38, 0.15, 0.12, 0.92, 0.95]),
    },
    "SEIMBANG": {
        "label": "Berdiri Seimbang (Statis)",
        "left":  np.array([0.45, 0.62, 0.48, 0.55, 0.16, 0.05, 0.68, 0.70]),
        "right": np.array([0.46, 0.60, 0.47, 0.56, 0.15, 0.05, 0.69, 0.68]),
    },
    "NOL": {
        "label": "Tanpa Beban / Nol",
        "left":  np.zeros(8),
        "right": np.zeros(8),
    },
}


def build_colormap_lut(steps=512):
    """Gradasi Biru Tua (rendah) -> Cyan -> Hijau -> Kuning -> Oranye -> Merah (tinggi)."""
    stops = [
        (0.00, (12, 36, 175)),    # Biru tua (tekanan rendah)
        (0.22, (0, 145, 235)),    # Biru cerah / Cyan
        (0.45, (25, 205, 95)),    # Hijau
        (0.68, (245, 225, 25)),   # Kuning
        (0.84, (250, 125, 15)),   # Oranye
        (1.00, (220, 20, 20)),    # Merah (tekanan tinggi)
    ]
    lut = np.zeros((steps, 3), dtype=np.uint8)
    for i in range(steps):
        t = i / (steps - 1)
        for j in range(len(stops) - 1):
            t0, c0 = stops[j]
            t1, c1 = stops[j + 1]
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0 + 1e-9)
                lut[i] = [int(c0[k] + (c1[k] - c0[k]) * u) for k in range(3)]
                break
    return lut


def build_insole_polygon(w, h, is_right=False):
    """Membentuk poligon siluet insole anatomis halus."""
    pts_norm = [
        (0.52, 0.04), (0.67, 0.06), (0.78, 0.14), (0.83, 0.26),
        (0.81, 0.39), (0.75, 0.52), (0.73, 0.66), (0.74, 0.80),
        (0.67, 0.92), (0.50, 0.96), (0.34, 0.92), (0.26, 0.80),
        (0.24, 0.65), (0.21, 0.51), (0.18, 0.37), (0.20, 0.23),
        (0.29, 0.11), (0.40, 0.05)
    ]
    if is_right:
        pts_norm = [(1.0 - x, y) for (x, y) in pts_norm]
    return [(x * w, y * h) for (x, y) in pts_norm]


def point_in_poly_mask(w, h, poly):
    """Masker boolean piksel di dalam siluet kaki."""
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.zeros((h, w), dtype=bool)
    n = len(poly)
    p1x, p1y = poly[0]
    for i in range(1, n + 1):
        p2x, p2y = poly[i % n]
        cond = ((p1y <= yy) & (yy < p2y)) | ((p2y <= yy) & (yy < p1y))
        xints = (yy - p1y) * (p2x - p1x) / (p2y - p1y + 1e-9) + p1x
        inside ^= cond & (xx < xints)
        p1x, p1y = p2x, p2y
    return inside


def draw_pill_badge(canvas, cx, cy, width, height, text, bg="#17376e", fg="#ffffff"):
    """Menggambar label kapsul membulat (seperti badge KIRI / KANAN)."""
    r = height / 2.0
    x1, y1 = cx - width / 2.0, cy - r
    x2, y2 = cx + width / 2.0, cy + r
    canvas.create_oval(x1, y1, x1 + height, y2, fill=bg, outline=bg)
    canvas.create_oval(x2 - height, y1, x2, y2, fill=bg, outline=bg)
    canvas.create_rectangle(x1 + r, y1, x2 - r, y2, fill=bg, outline=bg)
    canvas.create_text(cx, cy, text=text, fill=fg, font=("DejaVu Sans", 9, "bold"))


class PlantarConceptDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Visualisasi Distribusi Plantar Pressure - BRIN")
        self.root.geometry("800x480")
        self.root.configure(bg="#eef3f8")

        self.is_fullscreen = False
        self.preset_order = ["KONSEP", "SEIMBANG", "NOL"]
        self.preset_idx = 0
        self.tare_offset = np.zeros(16, dtype=float)
        self.raw_values = np.zeros(16, dtype=float)
        self.is_recording = False
        self.csv_file = None
        self.csv_writer = None
        self.start_time = time.time()
        self.ser = None

        if not SIMULATION_MODE:
            self._init_serial()

        self.lut = build_colormap_lut()
        self.hm_w, self.hm_h = 155, 275
        self._precompute_kernels()
        self._build_ui()
        self._load_current_preset()

    def _init_serial(self):
        try:
            import serial
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.05)
        except Exception as e:
            print(f"Port serial {SERIAL_PORT} belum terhubung: {e}")

    def _precompute_kernels(self):
        """Pra-komputasi bobot interpolasi Gaussian untuk tiap titik sensor."""
        yy, xx = np.mgrid[0:self.hm_h, 0:self.hm_w]
        nx = xx / float(self.hm_w)
        ny = yy / float(self.hm_h)
        sigma2 = 0.017

        self.poly_left = build_insole_polygon(self.hm_w, self.hm_h, is_right=False)
        self.poly_right = build_insole_polygon(self.hm_w, self.hm_h, is_right=True)
        self.mask_left = point_in_poly_mask(self.hm_w, self.hm_h, self.poly_left)
        self.mask_right = point_in_poly_mask(self.hm_w, self.hm_h, self.poly_right)

        self.kernels_left = np.array([
            np.exp(-((nx - sx) ** 2 + (ny - sy) ** 2) / (2 * sigma2))
            for (sx, sy) in SENSOR_COORDS_LEFT
        ])
        self.kernels_right = np.array([
            np.exp(-((nx - sx) ** 2 + (ny - sy) ** 2) / (2 * sigma2))
            for (sx, sy) in SENSOR_COORDS_RIGHT
        ])

    def _build_ui(self):
        # --- HEADER ATAS ---
        header = tk.Frame(self.root, bg="#17376e", height=40)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(
            header, text="VISUALISASI DISTRIBUSI PLANTAR PRESSURE  |  BRIN",
            font=("DejaVu Sans", 11, "bold"), fg="#ffffff", bg="#17376e"
        ).pack(side=tk.LEFT, padx=14)

        self.lbl_mode = tk.Label(
            header, text="Pratinjau Konsep (Statis)",
            font=("DejaVu Sans", 9, "bold"), fg="#17376e", bg="#dbeafe",
            padx=10, pady=2
        )
        self.lbl_mode.pack(side=tk.RIGHT, padx=14)

        # --- AREA KONTEN UTAMA ---
        main = tk.Frame(self.root, bg="#eef3f8")
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # KARTU KIRI: HEATMAP & CONTOUR VISUALIZATION (Latar Putih Bersih)
        card_feet = tk.Frame(
            main, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1
        )
        card_feet.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.canvas_feet = tk.Canvas(
            card_feet, width=420, height=365, bg="#ffffff", highlightthickness=0
        )
        self.canvas_feet.pack(fill=tk.BOTH, expand=True)

        # KARTU KANAN: KETERANGAN KONSEP & RINGKASAN DISTRIBUSI
        card_info = tk.Frame(
            main, bg="#ffffff", width=335,
            highlightbackground="#cbd5e1", highlightthickness=1
        )
        card_info.pack(side=tk.RIGHT, fill=tk.Y)
        card_info.pack_propagate(False)

        tk.Label(
            card_info, text="Heatmap & Contour Visualization",
            font=("DejaVu Sans", 11, "bold"), fg="#0f172a", bg="#ffffff"
        ).pack(anchor="w", padx=14, pady=(12, 6))

        desc_items = [
            "• Gradasi warna merepresentasikan intensitas\n  distribusi tekanan plantar.",
            "• Garis kontur menunjukkan batas area\n  dengan tingkat tekanan yang sama.",
            "• Interpolasi memperkirakan distribusi\n  tekanan di antara 8 titik sensor."
        ]
        for item in desc_items:
            tk.Label(
                card_info, text=item, font=("DejaVu Sans", 8),
                fg="#334155", bg="#ffffff", justify=tk.LEFT
            ).pack(anchor="w", padx=14, pady=2)

        tk.Frame(card_info, bg="#e2e8f0", height=1).pack(fill=tk.X, padx=14, pady=10)

        # Keseimbangan Beban Kiri vs Kanan (Persentase Relatif, Tanpa kPa)
        tk.Label(
            card_info, text="Proporsi Beban Kiri vs Kanan",
            font=("DejaVu Sans", 9, "bold"), fg="#17376e", bg="#ffffff"
        ).pack(anchor="w", padx=14)

        self.lbl_balance = tk.Label(
            card_info, text="Kiri: 50.0%   |   Kanan: 50.0%",
            font=("DejaVu Sans", 9, "bold"), fg="#0f172a", bg="#ffffff"
        )
        self.lbl_balance.pack(anchor="w", padx=14, pady=(2, 4))

        self.bar_balance = tk.Canvas(
            card_info, width=305, height=14, bg="#e2e8f0", highlightthickness=0
        )
        self.bar_balance.pack(padx=14, pady=(0, 10))

        # Status Intensitas Dominan (Kualitatif Tanpa Angka kPa)
        self.lbl_summary = tk.Label(
            card_info,
            text="Fokus Kaki Kiri  : Forefoot Tengah (Tinggi)\n"
                 "Fokus Kaki Kanan : Tumit Dalam (Tinggi)\n"
                 "Tampilan         : Statis (Non-kPa)",
            font=("DejaVu Sans", 8), fg="#1e293b", bg="#f1f5f9",
            justify=tk.LEFT, padx=10, pady=8
        )
        self.lbl_summary.pack(fill=tk.X, padx=14, pady=4)

        self.lbl_rec = tk.Label(
            card_info, text="Rekam Data: Tidak Aktif",
            font=("DejaVu Sans", 8), fg="#64748b", bg="#ffffff"
        )
        self.lbl_rec.pack(side=tk.BOTTOM, pady=8)

        # --- TOMBOL KONTROL BAWAH ---
        footer = tk.Frame(self.root, bg="#eef3f8", height=44)
        footer.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=(0, 8))
        footer.pack_propagate(False)

        btn_cfg = {
            "font": ("DejaVu Sans", 9, "bold"),
            "fg": "#ffffff",
            "bd": 0,
            "activeforeground": "#ffffff",
            "cursor": "hand2"
        }

        self.btn_preset = tk.Button(
            footer, text="Ganti Preset", bg="#17376e", activebackground="#1e40af",
            command=self.next_preset, **btn_cfg
        )
        self.btn_preset.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)

        tk.Button(
            footer, text="Tare (Nolkan)", bg="#475569", activebackground="#334155",
            command=self.do_tare, **btn_cfg
        ).pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)

        self.btn_rec = tk.Button(
            footer, text="Simpan CSV", bg="#15803d", activebackground="#166534",
            command=self.toggle_record, **btn_cfg
        )
        self.btn_rec.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)

        tk.Button(
            footer, text="Layar Penuh", bg="#0284c7", activebackground="#0369a1",
            command=self.toggle_fullscreen, **btn_cfg
        ).pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)

        tk.Button(
            footer, text="Keluar", bg="#dc2626", activebackground="#b91c1c",
            command=self.close_app, **btn_cfg
        ).pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)

    def _render_foot_image(self, vals, kernels, mask):
        """Menghasilkan gambar heatmap halus + garis kontur di dalam siluet kaki."""
        weighted = kernels * vals[:, None, None]
        # Interpolasi lembut (L3 norm) agar transisi antar-sensor mulus
        field = np.power(np.sum(np.power(weighted, 3), axis=0), 1.0 / 3.0)
        field = np.clip(field, 0.0, 1.0)

        idx = (field * (len(self.lut) - 1)).astype(np.uint8)
        rgb = self.lut[idx].copy()

        # Tambahkan garis kontur (isobar) halus pada interval intensitas tetap
        levels = np.linspace(0.14, 0.86, 7)
        contour_mask = np.zeros_like(mask)
        for lvl in levels:
            above = field >= lvl
            edge = above & (
                (~np.roll(above, 1, axis=0)) |
                (~np.roll(above, -1, axis=0)) |
                (~np.roll(above, 1, axis=1)) |
                (~np.roll(above, -1, axis=1))
            )
            contour_mask |= edge
        contour_mask &= mask
        rgb[contour_mask] = (rgb[contour_mask].astype(np.float32) * 0.68 + 255.0 * 0.32).astype(np.uint8)

        # Area luar siluet kaki berwarna putih bersih
        rgb[~mask] = (255, 255, 255)
        ppm = f"P6 {self.hm_w} {self.hm_h} 255\n".encode("ascii") + rgb.tobytes()
        return tk.PhotoImage(data=ppm)

    def _draw_colorbar(self, c, x_start, y_top, width, height):
        """Menggambar skala warna membulat tanpa angka kPa."""
        r = height // 2
        for dx in range(width):
            idx = int((dx / max(1, width - 1)) * (len(self.lut) - 1))
            cr, cg, cb = self.lut[idx]
            color = f"#{cr:02x}{cg:02x}{cb:02x}"
            # Potong sudut kiri-kanan agar berbentuk kapsul membulat
            trim = 0
            if dx < r:
                trim = int(r - np.sqrt(max(0, r * r - (r - dx) ** 2)))
            elif dx > width - r:
                trim = int(r - np.sqrt(max(0, r * r - (dx - (width - r)) ** 2)))
            c.create_line(x_start + dx, y_top + trim, x_start + dx, y_top + height - trim, fill=color)

        c.create_text(
            x_start, y_top + height + 11, text="Tekanan rendah",
            anchor="w", fill="#1e293b", font=("DejaVu Sans", 8, "bold")
        )
        c.create_text(
            x_start + width, y_top + height + 11, text="Tekanan tinggi",
            anchor="e", fill="#1e293b", font=("DejaVu Sans", 8, "bold")
        )

    def _classify_level(self, val):
        if val >= 0.70:
            return "Tinggi"
        elif val >= 0.35:
            return "Sedang"
        elif val > 0.05:
            return "Rendah"
        return "Nol"

    def _render_dashboard(self):
        vals = np.clip(self.raw_values - self.tare_offset, 0.0, 1.0)
        left_vals = vals[:8]
        right_vals = vals[8:]

        self.photo_l = self._render_foot_image(left_vals, self.kernels_left, self.mask_left)
        self.photo_r = self._render_foot_image(right_vals, self.kernels_right, self.mask_right)

        c = self.canvas_feet
        c.delete("all")

        # Posisi Kaki KIRI & KANAN sejajar rapi
        ox_l, oy = 42, 42
        ox_r = 225

        draw_pill_badge(c, ox_l + self.hm_w / 2, 22, 82, 22, "KIRI")
        draw_pill_badge(c, ox_r + self.hm_w / 2, 22, 82, 22, "KANAN")

        c.create_image(ox_l, oy, anchor=tk.NW, image=self.photo_l)
        c.create_image(ox_r, oy, anchor=tk.NW, image=self.photo_r)

        # Garis tepi luar siluet kaki
        c.create_polygon([(x + ox_l, y + oy) for (x, y) in self.poly_left], outline="#1d4ed8", fill="", width=1.5)
        c.create_polygon([(x + ox_r, y + oy) for (x, y) in self.poly_right], outline="#1d4ed8", fill="", width=1.5)

        # Gambar 8 titik sensor putih bersih (tanpa angka kPa)
        for sx, sy in SENSOR_COORDS_LEFT:
            px, py = ox_l + sx * self.hm_w, oy + sy * self.hm_h
            c.create_oval(px - 4.5, py - 4.5, px + 4.5, py + 4.5, fill="#ffffff", outline="#0f172a", width=1.5)

        for sx, sy in SENSOR_COORDS_RIGHT:
            px, py = ox_r + sx * self.hm_w, oy + sy * self.hm_h
            c.create_oval(px - 4.5, py - 4.5, px + 4.5, py + 4.5, fill="#ffffff", outline="#0f172a", width=1.5)

        # Skala warna horizontal di bagian bawah
        self._draw_colorbar(c, x_start=65, y_top=328, width=290, height=13)

        # Update panel kanan (keseimbangan & fokus zona)
        sum_l, sum_r = float(np.sum(left_vals)), float(np.sum(right_vals))
        tot = sum_l + sum_r
        pct_l = (sum_l / tot * 100.0) if tot > 0.05 else 50.0
        pct_r = 100.0 - pct_l

        self.lbl_balance.config(text=f"Kiri: {pct_l:.1f}%   |   Kanan: {pct_r:.1f}%")
        self.bar_balance.delete("all")
        w_l = int(305 * (pct_l / 100.0))
        self.bar_balance.create_rectangle(0, 0, w_l, 14, fill="#1d4ed8", width=0)
        self.bar_balance.create_rectangle(w_l, 0, 305, 14, fill="#dc2626", width=0)

        idx_l = int(np.argmax(left_vals))
        idx_r = int(np.argmax(right_vals))
        lvl_l = self._classify_level(left_vals[idx_l])
        lvl_r = self._classify_level(right_vals[idx_r])

        zona_l = f"{ZONE_LABELS[idx_l]} ({lvl_l})" if lvl_l != "Nol" else "Tidak Ada Beban"
        zona_r = f"{ZONE_LABELS[idx_r]} ({lvl_r})" if lvl_r != "Nol" else "Tidak Ada Beban"

        self.lbl_summary.config(
            text=f"Fokus Kaki Kiri  : {zona_l}\n"
                 f"Fokus Kaki Kanan : {zona_r}\n"
                 f"Tampilan         : Statis (Non-kPa)"
        )

    def _load_current_preset(self):
        key = self.preset_order[self.preset_idx]
        preset = STATIC_PRESETS[key]
        self.raw_values = np.concatenate([preset["left"], preset["right"]])
        self.tare_offset = np.zeros(16, dtype=float)
        self.lbl_mode.config(text=preset["label"])
        self._render_dashboard()

        if not SIMULATION_MODE:
            self._poll_serial()

    def _poll_serial(self):
        """Dipakai nanti saat SIMULATION_MODE = False (ESP32-S3 terhubung)."""
        if self.ser and self.ser.in_waiting:
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                parts = [float(x) for x in line.split(",")]
                if len(parts) == 16:
                    self.raw_values = np.clip(np.array(parts, dtype=float), 0.0, 1.0)
                    self._render_dashboard()
                    if self.is_recording and self.csv_writer:
                        row = [round(time.time() - self.start_time, 3)] + [round(v, 4) for v in self.raw_values]
                        self.csv_writer.writerow(row)
            except Exception:
                pass
        self.root.after(50, self._poll_serial)

    def next_preset(self):
        self.preset_idx = (self.preset_idx + 1) % len(self.preset_order)
        self._load_current_preset()

    def do_tare(self):
        self.tare_offset = self.raw_values.copy()
        self._render_dashboard()

    def toggle_fullscreen(self):
        self.is_fullscreen = not self.is_fullscreen
        self.root.attributes("-fullscreen", self.is_fullscreen)

    def toggle_record(self):
        if not self.is_recording:
            os.makedirs(os.path.expanduser("~/plantar_logs"), exist_ok=True)
            fname = datetime.now().strftime("plantar_norm_%Y%m%d_%H%M%S.csv")
            fpath = os.path.join(os.path.expanduser("~/plantar_logs"), fname)
            self.csv_file = open(fpath, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            header = ["timestamp_s"] + [f"L_{i+1}" for i in range(8)] + [f"R_{i+1}" for i in range(8)]
            self.csv_writer.writerow(header)
            vals = np.clip(self.raw_values - self.tare_offset, 0.0, 1.0)
            self.csv_writer.writerow([0.0] + [round(float(v), 4) for v in vals])
            self.is_recording = True
            self.btn_rec.config(text="Stop Rekam", bg="#ea580c")
            self.lbl_rec.config(text=f"Tersimpan: {fname}", fg="#15803d")
        else:
            self.is_recording = False
            if self.csv_file:
                self.csv_file.close()
            self.btn_rec.config(text="Simpan CSV", bg="#15803d")
            self.lbl_rec.config(text="Rekam Data: Selesai", fg="#0284c7")

    def close_app(self):
        if self.csv_file:
            self.csv_file.close()
        if self.ser:
            self.ser.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = PlantarConceptDashboard(root)
    root.mainloop()