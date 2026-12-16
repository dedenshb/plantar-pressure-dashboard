import tkinter as tk
import numpy as np
import time
import math
import os
import csv
from datetime import datetime

# ==========================================================
# KONFIGURASI UTAMA (Ubah ke False saat ESP32-S3 siap)
# ==========================================================
SIMULATION_MODE = False
SERIAL_PORT = "/dev/ttyACM0"  # Alternatif: "/dev/ttyUSB0"
BAUD_RATE = 115200
MAX_KPA = 350.0

# Koordinat normalisasi 8 titik sensor KIRI (x: 0=Luar/Lateral, 1=Dalam/Medial; y: 0=Jari, 1=Tumit)
SENSOR_COORDS_LEFT = [
    (0.33, 0.84),  # 1: RF_Lat (Tumit Luar)
    (0.65, 0.84),  # 2: RF_Med (Tumit Dalam)
    (0.27, 0.56),  # 3: MF_Lat (Tengah Luar)
    (0.64, 0.55),  # 4: MF_Med (Lengkungan Dalam)
    (0.23, 0.34),  # 5: FF_Lat (Depan Luar)
    (0.48, 0.30),  # 6: FF_Ct  (Depan Tengah)
    (0.73, 0.33),  # 7: FF_Med (Depan Dalam)
    (0.68, 0.14),  # 8: G_Toe  (Ibu Jari)
]
# Kaki KANAN dicerminkan secara horizontal (1.0 - x)
SENSOR_COORDS_RIGHT = [(1.0 - x, y) for (x, y) in SENSOR_COORDS_LEFT]

SENSOR_NAMES = [
    "1:RF_Lat", "2:RF_Med", "3:MF_Lat", "4:MF_Med",
    "5:FF_Lat", "6:FF_Ct",  "7:FF_Med", "8:G_Toe"
]


def kpa_to_rgb_lut(steps=512):
    """Membuat tabel warna (LUT) Biru -> Cyan -> Hijau -> Kuning -> Merah."""
    lut = np.zeros((steps, 3), dtype=np.uint8)
    for i in range(steps):
        t = i / (steps - 1)
        if t < 0.25:
            u = t / 0.25
            r, g, b = 15, int(40 + 215 * u), int(180 + 75 * u)
        elif t < 0.50:
            u = (t - 0.25) / 0.25
            r, g, b = 15, 255, int(255 * (1 - u))
        elif t < 0.75:
            u = (t - 0.50) / 0.25
            r, g, b = int(15 + 240 * u), 255, 0
        else:
            u = (t - 0.75) / 0.25
            r, g, b = 255, int(255 * (1 - u)), 0
        lut[i] = (r, g, b)
    return lut


def build_foot_polygon(w, h, is_right=False):
    """Membentuk koordinat poligon siluet telapak kaki anatomis."""
    pts_norm = [
        (0.50, 0.04), (0.68, 0.06), (0.80, 0.14), (0.85, 0.27),
        (0.83, 0.40), (0.76, 0.53), (0.75, 0.68), (0.76, 0.83),
        (0.68, 0.94), (0.50, 0.97), (0.32, 0.94), (0.23, 0.83),
        (0.21, 0.67), (0.18, 0.52), (0.14, 0.37), (0.16, 0.23),
        (0.26, 0.11), (0.38, 0.05)
    ]
    if is_right:
        pts_norm = [(1.0 - x, y) for (x, y) in pts_norm]
    return [(x * w, y * h) for (x, y) in pts_norm]


def point_in_poly_mask(w, h, poly):
    """Masker boolean piksel di dalam siluet kaki agar heatmap rapi."""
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


class PlantarDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Plantar Pressure Scanner - BRIN")
        self.root.geometry("800x480")
        self.root.configure(bg="#0f172a")

        self.is_fullscreen = False
        self.sim_profile = "JALAN"  # Pilihan: JALAN, BERDIRI, NOL
        self.tare_offset = np.zeros(16, dtype=float)
        self.raw_values = np.zeros(16, dtype=float)
        self.is_recording = False
        self.csv_file = None
        self.csv_writer = None
        self.start_time = time.time()
        self.ser = None

        if not SIMULATION_MODE:
            self._init_serial()

        self.lut = kpa_to_rgb_lut()
        self.hm_w, self.hm_h = 140, 270
        self._precompute_kernels()
        self._build_ui()
        self._update_loop()

    def _init_serial(self):
        try:
            import serial
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.05)
        except Exception as e:
            print(f"Gagal membuka port serial {SERIAL_PORT}: {e}")

    def _precompute_kernels(self):
        """Pra-komputasi bobot Gaussian tiap sensor untuk render heatmap cepat."""
        yy, xx = np.mgrid[0:self.hm_h, 0:self.hm_w]
        nx = xx / float(self.hm_w)
        ny = yy / float(self.hm_h)
        sigma2 = 0.011

        self.poly_left = build_foot_polygon(self.hm_w, self.hm_h, is_right=False)
        self.poly_right = build_foot_polygon(self.hm_w, self.hm_h, is_right=True)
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
        # --- HEADER ---
        header = tk.Frame(self.root, bg="#1e293b", height=44)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(
            header, text="PLANTAR PRESSURE SCANNER  |  BRIN",
            font=("DejaVu Sans", 12, "bold"), fg="#f8fafc", bg="#1e293b"
        ).pack(side=tk.LEFT, padx=12)

        self.lbl_status = tk.Label(
            header, text="MODE: SIMULASI JALAN",
            font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#0f172a",
            padx=10, pady=3
        )
        self.lbl_status.pack(side=tk.RIGHT, padx=12)

        # --- KONTEN TENGAH ---
        main = tk.Frame(self.root, bg="#0f172a")
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # Panel Kaki KIRI
        frame_l = tk.Frame(main, bg="#1e293b", bd=1, relief=tk.FLAT)
        frame_l.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        tk.Label(
            frame_l, text="KAKI KIRI (8 Sensor)",
            font=("DejaVu Sans", 11, "bold"), fg="#e2e8f0", bg="#1e293b"
        ).pack(pady=(4, 0))
        self.canvas_l = tk.Canvas(
            frame_l, width=220, height=310, bg="#1e293b", highlightthickness=0
        )
        self.canvas_l.pack(expand=True)

        # Panel Kaki KANAN
        frame_r = tk.Frame(main, bg="#1e293b", bd=1, relief=tk.FLAT)
        frame_r.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        tk.Label(
            frame_r, text="KAKI KANAN (8 Sensor)",
            font=("DejaVu Sans", 11, "bold"), fg="#e2e8f0", bg="#1e293b"
        ).pack(pady=(4, 0))
        self.canvas_r = tk.Canvas(
            frame_r, width=220, height=310, bg="#1e293b", highlightthickness=0
        )
        self.canvas_r.pack(expand=True)

        # Panel ANALISIS & METRIK
        panel_info = tk.Frame(main, bg="#1e293b", width=285)
        panel_info.pack(side=tk.RIGHT, fill=tk.Y, padx=4)
        panel_info.pack_propagate(False)

        tk.Label(
            panel_info, text="ANALISIS DISTRIBUSI BEBAN",
            font=("DejaVu Sans", 10, "bold"), fg="#38bdf8", bg="#1e293b"
        ).pack(pady=(8, 6))

        # Keseimbangan Kiri vs Kanan
        tk.Label(
            panel_info, text="Keseimbangan Beban (Kiri vs Kanan)",
            font=("DejaVu Sans", 9), fg="#cbd5e1", bg="#1e293b"
        ).pack(anchor="w", padx=10)
        self.lbl_balance = tk.Label(
            panel_info, text="Kiri: 50.0%   |   Kanan: 50.0%",
            font=("DejaVu Sans", 10, "bold"), fg="#f8fafc", bg="#1e293b"
        )
        self.lbl_balance.pack(anchor="w", padx=10, pady=(2, 4))

        self.bar_balance = tk.Canvas(
            panel_info, width=260, height=16, bg="#334155", highlightthickness=0
        )
        self.bar_balance.pack(padx=10, pady=(0, 10))

        # Tekanan Puncak (Peak Pressure)
        self.lbl_peak = tk.Label(
            panel_info, text="Peak Pressure: 0.0 kPa (-)",
            font=("DejaVu Sans", 10, "bold"), fg="#fbbf24", bg="#1e293b",
            justify=tk.LEFT
        )
        self.lbl_peak.pack(anchor="w", padx=10, pady=4)

        # Ringkasan per Zona Anatomis
        self.lbl_zones = tk.Label(
            panel_info,
            text="Forefoot : 0.0 kPa\nMidfoot  : 0.0 kPa\nRearfoot : 0.0 kPa",
            font=("DejaVu Sans Mono", 9), fg="#e2e8f0", bg="#0f172a",
            justify=tk.LEFT, padx=10, pady=8
        )
        self.lbl_zones.pack(fill=tk.X, padx=10, pady=6)

        # Legenda Skala Warna
        tk.Label(
            panel_info, text="Skala Tekanan (0 - 350 kPa)",
            font=("DejaVu Sans", 8), fg="#94a3b8", bg="#1e293b"
        ).pack(anchor="w", padx=10, pady=(6, 2))
        legend = tk.Canvas(
            panel_info, width=260, height=14, bg="#1e293b", highlightthickness=0
        )
        legend.pack(padx=10)
        for x in range(260):
            idx = int((x / 259.0) * (len(self.lut) - 1))
            r, g, b = self.lut[idx]
            legend.create_line(x, 0, x, 14, fill=f"#{r:02x}{g:02x}{b:02x}")

        self.lbl_rec_info = tk.Label(
            panel_info, text="Status Rekam: Tidak Aktif",
            font=("DejaVu Sans", 8), fg="#94a3b8", bg="#1e293b"
        )
        self.lbl_rec_info.pack(side=tk.BOTTOM, pady=8)

        # --- TOMBOL SENTUH BAWAH ---
        footer = tk.Frame(self.root, bg="#0f172a", height=54)
        footer.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=(0, 6))
        footer.pack_propagate(False)

        btn_style = {
            "font": ("DejaVu Sans", 10, "bold"),
            "fg": "#ffffff",
            "bd": 0,
            "activeforeground": "#ffffff",
            "height": 2
        }

        self.btn_mode = tk.Button(
            footer, text="Mode: Jalan", bg="#0284c7", activebackground="#0369a1",
            command=self.toggle_sim_mode, **btn_style
        )
        self.btn_mode.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

        tk.Button(
            footer, text="Auto-Tare (Nol)", bg="#475569", activebackground="#334155",
            command=self.do_tare, **btn_style
        ).pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

        self.btn_rec = tk.Button(
            footer, text="Mulai Rekam CSV", bg="#16a34a", activebackground="#15803d",
            command=self.toggle_record, **btn_style
        )
        self.btn_rec.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

        tk.Button(
            footer, text="Layar Penuh", bg="#6366f1", activebackground="#4f46e5",
            command=self.toggle_fullscreen, **btn_style
        ).pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

        tk.Button(
            footer, text="Keluar", bg="#dc2626", activebackground="#b91c1c",
            command=self.close_app, **btn_style
        ).pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

    def toggle_sim_mode(self):
        order = ["JALAN", "BERDIRI", "NOL"]
        self.sim_profile = order[(order.index(self.sim_profile) + 1) % len(order)]
        self.btn_mode.config(text=f"Mode: {self.sim_profile.capitalize()}")
        self.lbl_status.config(text=f"MODE: SIMULASI {self.sim_profile}")

    def do_tare(self):
        self.tare_offset = self.raw_values.copy()

    def toggle_fullscreen(self):
        self.is_fullscreen = not self.is_fullscreen
        self.root.attributes("-fullscreen", self.is_fullscreen)

    def toggle_record(self):
        if not self.is_recording:
            os.makedirs(os.path.expanduser("~/plantar_logs"), exist_ok=True)
            fname = datetime.now().strftime("plantar_%Y%m%d_%H%M%S.csv")
            fpath = os.path.join(os.path.expanduser("~/plantar_logs"), fname)
            self.csv_file = open(fpath, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            header = ["timestamp_s"] + [f"L_{n}" for n in SENSOR_NAMES] + [f"R_{n}" for n in SENSOR_NAMES]
            self.csv_writer.writerow(header)
            self.is_recording = True
            self.btn_rec.config(text="Stop Rekam", bg="#ea580c")
            self.lbl_rec_info.config(text=f"Merekam: {fname}", fg="#4ade80")
        else:
            self.is_recording = False
            if self.csv_file:
                self.csv_file.close()
            self.btn_rec.config(text="Mulai Rekam CSV", bg="#16a34a")
            self.lbl_rec_info.config(text="Tersimpan di ~/plantar_logs", fg="#38bdf8")

    def _simulate_gait(self):
        """Menghasilkan data realistis siklus langkah manusia (kPa)."""
        t = time.time() - self.start_time
        if self.sim_profile == "NOL":
            return np.random.uniform(0.0, 1.5, 16)
        elif self.sim_profile == "BERDIRI":
            base = np.array([
                145, 155, 35, 0, 110, 165, 125, 85,
                150, 150, 38, 0, 115, 160, 130, 80
            ], dtype=float)
            return np.clip(base + np.random.normal(0, 3.0, 16), 0, MAX_KPA)

        # Simulasi siklus jalan (1 siklus = 1.4 detik, fase bergantian kiri-kanan)
        def foot_wave(phase):
            p = phase % 1.0
            vals = np.zeros(8)
            if p < 0.62:  # Fase Stance (62% siklus)
                s = p / 0.62
                heel = math.exp(-((s - 0.18) ** 2) / 0.015)
                mid = math.exp(-((s - 0.48) ** 2) / 0.025)
                fore = math.exp(-((s - 0.75) ** 2) / 0.018)
                toe = math.exp(-((s - 0.85) ** 2) / 0.012)
                vals[0] = 260 * heel   # 1: RF_Lat
                vals[1] = 275 * heel   # 2: RF_Med
                vals[2] = 70 * mid     # 3: MF_Lat
                vals[3] = 0.0          # 4: MF_Med (normal arch = 0)
                vals[4] = 215 * fore   # 5: FF_Lat
                vals[5] = 330 * fore   # 6: FF_Ct
                vals[6] = 245 * fore   # 7: FF_Med
                vals[7] = 225 * toe    # 8: G_Toe
            return vals

        left = foot_wave(t / 1.4)
        right = foot_wave((t / 1.4) + 0.5)
        data = np.concatenate([left, right]) + np.random.normal(0, 2.0, 16)
        return np.clip(data, 0, MAX_KPA)

    def _read_sensor_data(self):
        if SIMULATION_MODE or self.ser is None:
            return self._simulate_gait()
        try:
            if self.ser.in_waiting:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                parts = [float(x) for x in line.split(",")]
                if len(parts) == 16:
                    return np.array(parts, dtype=float)
        except Exception:
            pass
        return self.raw_values

    def _render_foot(self, canvas, vals, kernels, mask, poly, coords, is_right=False):
        field = np.tensordot(vals, kernels, axes=(0, 0))
        norm = np.clip(field / MAX_KPA, 0.0, 1.0)
        idx = (norm * (len(self.lut) - 1)).astype(np.uint8)
        rgb = self.lut[idx]
        rgb[~mask] = (30, 41, 59)  # Warna latar #1e293b di luar siluet kaki

        ppm = f"P6 {self.hm_w} {self.hm_h} 255\n".encode("ascii") + rgb.tobytes()
        photo = tk.PhotoImage(data=ppm)
        if is_right:
            self.photo_r = photo
        else:
            self.photo_l = photo

        canvas.delete("all")
        ox, oy = 40, 18
        canvas.create_image(ox, oy, anchor=tk.NW, image=photo)

        # Garis tepi siluet kaki
        shifted_poly = [(x + ox, y + oy) for (x, y) in poly]
        canvas.create_polygon(shifted_poly, outline="#94a3b8", fill="", width=2)

        # Titik & angka tiap sensor
        for i, (sx, sy) in enumerate(coords):
            px = ox + sx * self.hm_w
            py = oy + sy * self.hm_h
            canvas.create_oval(px - 8, py - 8, px + 8, py + 8, fill="#0f172a", outline="#f8fafc", width=1.5)
            canvas.create_text(px, py, text=str(i + 1), fill="#f8fafc", font=("DejaVu Sans", 7, "bold"))
            canvas.create_text(
                px, py + 13, text=f"{vals[i]:.0f}",
                fill="#ffffff", font=("DejaVu Sans", 7, "bold")
            )

        # Hitung & gambar Center of Pressure (CoP)
        total = np.sum(vals)
        if total > 15.0:
            cx = sum(vals[i] * coords[i][0] for i in range(8)) / total
            cy = sum(vals[i] * coords[i][1] for i in range(8)) / total
            cpx = ox + cx * self.hm_w
            cpy = oy + cy * self.hm_h
            canvas.create_line(cpx - 8, cpy, cpx + 8, cpy, fill="#ffffff", width=2)
            canvas.create_line(cpx, cpy - 8, cpx, cpy + 8, fill="#ffffff", width=2)
            canvas.create_oval(cpx - 4, cpy - 4, cpx + 4, cpy + 4, outline="#ef4444", width=2)

    def _update_loop(self):
        self.raw_values = self._read_sensor_data()
        vals = np.clip(self.raw_values - self.tare_offset, 0, MAX_KPA)
        left_vals = vals[:8]
        right_vals = vals[8:]

        self._render_foot(self.canvas_l, left_vals, self.kernels_left, self.mask_left, self.poly_left, SENSOR_COORDS_LEFT, False)
        self._render_foot(self.canvas_r, right_vals, self.kernels_right, self.mask_right, self.poly_right, SENSOR_COORDS_RIGHT, True)

        # Update Keseimbangan Kiri vs Kanan
        sum_l, sum_r = np.sum(left_vals), np.sum(right_vals)
        tot = sum_l + sum_r
        pct_l = (sum_l / tot * 100.0) if tot > 5.0 else 50.0
        pct_r = 100.0 - pct_l
        self.lbl_balance.config(text=f"Kiri: {pct_l:.1f}%   |   Kanan: {pct_r:.1f}%")
        self.bar_balance.delete("all")
        w_l = int(260 * (pct_l / 100.0))
        self.bar_balance.create_rectangle(0, 0, w_l, 16, fill="#38bdf8", width=0)
        self.bar_balance.create_rectangle(w_l, 0, 260, 16, fill="#f97316", width=0)

        # Update Peak Pressure
        max_idx = int(np.argmax(vals))
        side = "Kiri" if max_idx < 8 else "Kanan"
        s_name = SENSOR_NAMES[max_idx % 8]
        self.lbl_peak.config(text=f"Peak: {vals[max_idx]:.1f} kPa ({side} {s_name})")

        # Update Rata-rata per Zona (Forefoot: 5-8, Midfoot: 3-4, Rearfoot: 1-2)
        ff = np.mean(np.concatenate([left_vals[4:8], right_vals[4:8]]))
        mf = np.mean(np.concatenate([left_vals[2:4], right_vals[2:4]]))
        rf = np.mean(np.concatenate([left_vals[0:2], right_vals[0:2]]))
        self.lbl_zones.config(text=f"Forefoot : {ff:5.1f} kPa\nMidfoot  : {mf:5.1f} kPa\nRearfoot : {rf:5.1f} kPa")

        if self.is_recording and self.csv_writer:
            row = [round(time.time() - self.start_time, 3)] + [round(v, 2) for v in vals]
            self.csv_writer.writerow(row)

        self.root.after(40, self._update_loop)  # ~25 FPS refresh layar

    def close_app(self):
        if self.csv_file:
            self.csv_file.close()
        if self.ser:
            self.ser.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = PlantarDashboard(root)
    root.mainloop()