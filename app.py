"""
app.py — Şüpheli Davranış Tespiti — MIL Video Anomali Analizi
==============================================================
Yeni Mimari (CVPR 2018 MIL):
  ResNet-50 (görsel özellik) → MIL Anomali Dedektörü → Gerçek Zamanlı Skor

  - Artık YOLOv8 iskelet yok
  - Direkt videonun görsel içeriğini anlayan derin öğrenme modeli
  - Kavga, hırsızlık, soygun, kundaklama vs. bağlamsal olarak tespit eder
"""

import os
import sys
import time
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import ctypes

# Windows DPI Awareness (Uygulamanın bulanık görünmesini engeller)
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

import cv2
import numpy as np
from collections import deque
from PIL import Image, ImageTk

# Proje root'u sys.path'e ekle
sys.path.insert(0, os.path.dirname(__file__))

from src.inference import VideoAnalyzer

# ─── Renk Paleti ──────────────────────────────────────────────────────────────
COLORS = {
    "bg_dark":        "#0d1117",
    "bg_panel":       "#161b22",
    "bg_card":        "#21262d",
    "border":         "#30363d",
    "text_primary":   "#e6edf3",
    "text_secondary": "#8b949e",
    "text_muted":     "#484f58",
    "accent_blue":    "#1f6feb",
    "accent_cyan":    "#0e9eba",
    "accent_green":   "#3fb950",
    "accent_yellow":  "#d29922",
    "accent_red":     "#da3633",
    "accent_purple":  "#8957e5",
}

# Türkçe suç kategorisi eşlemesi
CLASS_TR = {
    "normal":        "Normal",
    "fighting":      "Kavga",
    "assault":       "Saldırı",
    "abuse":         "Taciz / Suistimal",
    "stealing":      "Hırsızlık",
    "shoplifting":   "Mağaza Hırsızlığı",
    "robbery":       "Gasp / Soygun",
    "burglary":      "Soygun / Haneye Tecavüz",
    "arson":         "Kundaklama",
    "shooting":      "Silahlı Saldırı",
    "explosion":     "Patlama",
    "vandalism":     "Vandalizm / Hasar",
    "road_accident": "Yol Kazası",
}


class SucAnalizApp:
    """
    Ana GUI sınıfı — MIL tabanlı gerçek zamanlı video anomali tespiti.
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🕵️  Şüpheli Davranış Tespiti  —  MIL Anomali Analizi")
        self.root.configure(bg=COLORS["bg_dark"])
        self.root.minsize(1100, 700)
        self.root.geometry("1280x820")

        # Durum değişkenleri
        self.is_running    = False
        self.paused        = False
        self.cap           = None
        self.source_type   = None       # 'video' | 'webcam'
        self.current_source = None
        self.playback_speed = 0.8
        self.seek_frames   = 0
        self.frame_queue   = queue.Queue(maxsize=2)

        # İstatistikler
        self.frame_count  = 0
        self.fps          = 0.0
        self.fps_history  = deque(maxlen=30)
        self.last_fps_time = time.time()
        self.score_history = deque(maxlen=120)
        self.current_score = 0.0
        self.current_behaviors = {}
        self.alarm_active  = False
        self.alarm_count   = 0

        # MIL Analiz Motoru
        self.analyzer = VideoAnalyzer(model_path="models/anomaly_model.pt")

        # Tkinter değişkenler
        self.status_var  = tk.StringVar(value="Hazır")
        self.source_var  = tk.StringVar(value="Kaynak seçilmedi")
        self.alert_var   = tk.StringVar(value="✅  NORMAL")

        self._build_ui()
        self._start_graph_update()

    # ─── UI İnşası ────────────────────────────────────────────────────────────

    def _build_ui(self):
        """Tüm arayüz bileşenlerini oluştur."""

        # ── Top Bar ──────────────────────────────────────────────────────────
        top_bar = tk.Frame(self.root, bg=COLORS["bg_panel"], height=58)
        top_bar.pack(fill="x", side="top")
        top_bar.pack_propagate(False)

        # Logo & Başlık
        logo_frame = tk.Frame(top_bar, bg=COLORS["bg_panel"])
        logo_frame.pack(side="left", padx=20, pady=10)

        tk.Label(logo_frame, text="🕵️", font=("Segoe UI Emoji", 22),
                 bg=COLORS["bg_panel"], fg=COLORS["text_primary"]).pack(side="left")

        title_frame = tk.Frame(logo_frame, bg=COLORS["bg_panel"])
        title_frame.pack(side="left", padx=(8, 0))

        tk.Label(title_frame, text="ŞÜPHELİ DAVRANIŞ TESPİTİ",
                 font=("Segoe UI", 13, "bold"),
                 bg=COLORS["bg_panel"], fg=COLORS["text_primary"]).pack(anchor="w")

        tk.Label(title_frame,
                 text="UCF Crime Dataset  |  ResNet-50 + MIL Anomali Dedektörü",
                 font=("Segoe UI", 8),
                 bg=COLORS["bg_panel"], fg=COLORS["text_muted"]).pack(anchor="w")

        # Kontrol Butonları
        btn_frame = tk.Frame(top_bar, bg=COLORS["bg_panel"])
        btn_frame.pack(side="right", padx=16, pady=10)

        self._btn(btn_frame, "📂  Video Yükle",  COLORS["accent_blue"],   self._open_video).pack(side="left", padx=4)
        self._btn(btn_frame, "📷  Webcam",       COLORS["accent_cyan"],   self._open_webcam).pack(side="left", padx=4)
        self._btn(btn_frame, "⏪ 10s",           COLORS["bg_card"],       self._seek_backward).pack(side="left", padx=2)
        self._btn(btn_frame, "⏸  Duraklat",     COLORS["accent_yellow"], self._toggle_pause).pack(side="left", padx=2)
        self._btn(btn_frame, "⏩ 10s",           COLORS["bg_card"],       self._seek_forward).pack(side="left", padx=2)
        self._btn(btn_frame, "⏹  Durdur",       COLORS["accent_red"],    self._stop).pack(side="left", padx=4)

        # Hız seçici
        tk.Label(btn_frame, text="Hız:", font=("Segoe UI", 9, "bold"),
                 bg=COLORS["bg_panel"], fg=COLORS["text_secondary"]).pack(side="left", padx=(10, 2))

        self.speed_var = tk.StringVar(value="0.8x")
        speed_cb = ttk.Combobox(btn_frame, textvariable=self.speed_var,
                                values=["0.5x", "0.8x", "1.0x", "1.2x", "1.5x"],
                                width=5, state="readonly")
        speed_cb.pack(side="left", padx=4)
        speed_cb.bind("<<ComboboxSelected>>", self._on_speed_change)

        self._style_combobox()

        # Kaynak bilgisi
        tk.Label(top_bar, textvariable=self.source_var,
                 font=("Segoe UI", 8), bg=COLORS["bg_panel"],
                 fg=COLORS["text_muted"]).pack(side="left", padx=10)

        # ── Ana Bölüm ─────────────────────────────────────────────────────────
        main_frame = tk.Frame(self.root, bg=COLORS["bg_dark"])
        main_frame.pack(fill="both", expand=True, padx=8, pady=(4, 4))

        # Sol: Video alanı
        left_frame = tk.Frame(main_frame, bg=COLORS["bg_dark"])
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 4))

        vid_container = tk.Frame(left_frame, bg=COLORS["bg_card"],
                                 highlightbackground=COLORS["border"], highlightthickness=1)
        vid_container.pack(fill="both", expand=True)
        vid_container.pack_propagate(False)

        self.video_label = tk.Label(
            vid_container, bg="#000000",
            text="🎥\n\nKaynak seçin\nVideo yükleyin veya webcam başlatın",
            fg=COLORS["text_muted"], font=("Segoe UI", 13))
        self.video_label.pack(fill="both", expand=True)

        # ── Sağ Panel ─────────────────────────────────────────────────────────
        right_frame = tk.Frame(main_frame, bg=COLORS["bg_dark"], width=300)
        right_frame.pack(side="right", fill="y", padx=(4, 0))
        right_frame.pack_propagate(False)

        # Alert Kartı
        self.alert_card = self._card(right_frame, "UYARI SEVİYESİ")
        self.alert_card.pack(fill="x", pady=(0, 6))

        self.alert_label = tk.Label(
            self.alert_card, textvariable=self.alert_var,
            font=("Segoe UI", 18, "bold"),
            bg=COLORS["bg_card"], fg=COLORS["accent_green"])
        self.alert_label.pack(pady=8)

        # Skor Kartı
        score_card = self._card(right_frame, "ANOMALİ SKORU")
        score_card.pack(fill="x", pady=(0, 6))

        self.score_lbl = tk.Label(
            score_card, text="0",
            font=("Segoe UI", 44, "bold"),
            bg=COLORS["bg_card"], fg=COLORS["accent_cyan"])
        self.score_lbl.pack()

        tk.Label(score_card, text="/ 100",
                 font=("Segoe UI", 11), bg=COLORS["bg_card"],
                 fg=COLORS["text_muted"]).pack()

        self.score_bar = tk.Canvas(score_card, height=12, bg=COLORS["bg_dark"],
                                   highlightthickness=0)
        self.score_bar.pack(fill="x", padx=12, pady=(6, 10))
        self.score_bar.bind("<Configure>", self._draw_bar)

        # Davranış Kartı
        beh_card = self._card(right_frame, "DAVRANIŞ ANALİZİ")
        beh_card.pack(fill="x", pady=(0, 6))

        self.behavior_widgets = {}
        behaviors_def = [
            ("kavga",       "🤜", "Kavga / Şiddet"),
            ("hirsizlik",   "🧥", "Hırsızlık / Gasp"),
            ("kundaklama",  "🔥", "Kundaklama"),
            ("silahli",     "⚡", "Silahlı / Patlama"),
            ("vandalizm",   "📦", "Vandalizm / Hasar"),
            ("kaza",        "🚗", "Yol Kazası"),
        ]

        for key, icon, label in behaviors_def:
            row = tk.Frame(beh_card, bg=COLORS["bg_card"])
            row.pack(fill="x", padx=12, pady=2)

            tk.Label(row, text=icon, font=("Segoe UI Emoji", 13),
                     bg=COLORS["bg_card"], fg=COLORS["text_muted"],
                     width=2).pack(side="left")

            txt_lbl = tk.Label(row, text=label, font=("Segoe UI", 10),
                               bg=COLORS["bg_card"], fg=COLORS["text_secondary"],
                               anchor="w")
            txt_lbl.pack(side="left", padx=(6, 0))

            led = tk.Canvas(row, width=18, height=18, bg=COLORS["bg_card"],
                            highlightthickness=0)
            led.pack(side="right")

            glow_id = led.create_oval(2, 2, 16, 16, fill=COLORS["bg_card"], outline="")
            core_id = led.create_oval(5, 5, 13, 13, fill=COLORS["text_muted"], outline="")
            self.behavior_widgets[key] = (txt_lbl, led, core_id, glow_id)

        tk.Frame(beh_card, bg=COLORS["bg_card"], height=6).pack()

        # Skor Grafiği Kartı
        graph_card = self._card(right_frame, "SKOR GEÇMİŞİ")
        graph_card.pack(fill="x", pady=(0, 6))

        self.graph_canvas = tk.Canvas(graph_card, height=70, bg=COLORS["bg_dark"],
                                      highlightthickness=0)
        self.graph_canvas.pack(fill="x", padx=8, pady=(4, 8))

        # İstatistikler Kartı
        stats_card = self._card(right_frame, "İSTATİSTİKLER")
        stats_card.pack(fill="x", pady=(0, 6))

        stats_grid = tk.Frame(stats_card, bg=COLORS["bg_card"])
        stats_grid.pack(fill="x", padx=12, pady=(4, 10))

        self.fps_label   = self._stat(stats_grid, "FPS",   "—", 0)
        self.frame_label = self._stat(stats_grid, "Frame", "0", 1)
        self.alarm_label = self._stat(stats_grid, "Alarm", "0", 2)
        self.status_label = self._stat(stats_grid, "Durum", "Bekliyor", 3)

    # ─── Yardımcı UI Fonksiyonları ────────────────────────────────────────────

    def _btn(self, parent, text, color, cmd):
        """Renkli buton oluştur."""
        btn = tk.Button(
            parent, text=text, command=cmd,
            bg=color, fg=COLORS["text_primary"],
            font=("Segoe UI", 9, "bold"),
            relief="flat", padx=10, pady=6,
            cursor="hand2", activebackground=self._lighten(color),
            activeforeground=COLORS["text_primary"], bd=0
        )
        btn.bind("<Enter>", lambda e: btn.config(bg=self._lighten(color)))
        btn.bind("<Leave>", lambda e: btn.config(bg=color))
        return btn

    def _card(self, parent, title: str) -> tk.Frame:
        card = tk.Frame(parent, bg=COLORS["bg_card"],
                        highlightbackground=COLORS["border"], highlightthickness=1)
        tk.Label(card, text=title, font=("Segoe UI", 7, "bold"),
                 bg=COLORS["bg_card"], fg=COLORS["text_muted"]).pack(anchor="w", padx=12, pady=(8, 2))
        tk.Frame(card, bg=COLORS["border"], height=1).pack(fill="x", padx=8)
        return card

    def _stat(self, parent, label: str, value: str, row: int) -> tk.Label:
        tk.Label(parent, text=label + ":", font=("Segoe UI", 9),
                 bg=COLORS["bg_card"], fg=COLORS["text_muted"],
                 anchor="w").grid(row=row, column=0, sticky="w", pady=2)
        val_lbl = tk.Label(parent, text=value, font=("Segoe UI", 9, "bold"),
                           bg=COLORS["bg_card"], fg=COLORS["text_primary"], anchor="e")
        val_lbl.grid(row=row, column=1, sticky="e", padx=(20, 0), pady=2)
        parent.columnconfigure(1, weight=1)
        return val_lbl

    def _lighten(self, hex_color: str) -> str:
        try:
            r = min(255, int(hex_color[1:3], 16) + 30)
            g = min(255, int(hex_color[3:5], 16) + 30)
            b = min(255, int(hex_color[5:7], 16) + 30)
            return f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            return hex_color

    def _style_combobox(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                         fieldbackground=COLORS["bg_card"],
                         background=COLORS["border"],
                         foreground=COLORS["text_primary"],
                         arrowcolor=COLORS["text_secondary"],
                         bordercolor=COLORS["border"])
        style.map("TCombobox",
                  fieldbackground=[("readonly", COLORS["bg_card"])],
                  foreground=[("readonly", COLORS["text_primary"])])
        self.root.option_add("*TCombobox*Listbox.background", COLORS["bg_card"])
        self.root.option_add("*TCombobox*Listbox.foreground", COLORS["text_primary"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", COLORS["accent_blue"])

    # ─── Kontrol ──────────────────────────────────────────────────────────────

    def _open_video(self):
        init_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_videos"))
        if not os.path.exists(init_dir):
            init_dir = os.path.dirname(__file__)
            
        path = filedialog.askopenfilename(
            title="Test Videosu Seç",
            initialdir=init_dir,
            filetypes=[("Video", "*.mp4 *.avi *.mkv *.mov *.wmv"), ("Tümü", "*.*")]
        )
        if not path:
            return

        self._stop()
        self.current_source = path
        self.source_type = "video"
        self.source_var.set(f"📼  {os.path.basename(path)}")

        self.analyzer.set_active_category(None)
        self._start()

    def _open_webcam(self):
        self._stop()
        self.current_source = 0
        self.source_type = "webcam"
        self.source_var.set("📷  Webcam (Kamera 0)")
        self.analyzer.set_active_category(None)
        self._start()

    def _toggle_pause(self):
        if not self.is_running:
            return
        self.paused = not self.paused
        self.status_var.set("⏸  Duraklatıldı" if self.paused else "▶  Çalışıyor")

    def _seek_backward(self):
        if self.source_type == "video" and self.is_running:
            self.seek_frames = -300  # ~10 saniye (30fps ise)

    def _seek_forward(self):
        if self.source_type == "video" and self.is_running:
            self.seek_frames = 300

    def _stop(self):
        self.is_running = False
        self.paused = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.analyzer.reset()
        self.frame_count = 0
        self.score_history.clear()
        self.fps_history.clear()
        self.current_score = 0.0
        self.current_behaviors = {}
        self.alarm_count = 0
        self.alarm_active = False
        self.status_var.set("⏹  Durduruldu")
        self.video_label.config(
            image="",
            text="🎥\n\nKaynak seçin\nVideo yükleyin veya webcam başlatın",
            fg=COLORS["text_muted"], font=("Segoe UI", 13))
        self._update_ui(0.0, {})

    def _on_speed_change(self, event=None):
        val = self.speed_var.get().replace("x", "")
        try:
            self.playback_speed = float(val)
        except ValueError:
            self.playback_speed = 1.0

    # ─── İşlem Thread'leri ────────────────────────────────────────────────────

    def _start(self):
        self.is_running = True
        self.paused = False
        self.status_var.set("▶  Çalışıyor")
        t = threading.Thread(target=self._capture_loop, daemon=True)
        t.start()
        self._display_loop()

    def _capture_loop(self):
        """
        Arka plan thread:
          - Frame oku
          - MIL anomali motoruna gönder
          - Sonuçları display queue'ya at
        """
        # Webcam için farklı indeksleri dene (0, 1, 2)
        if self.source_type == "webcam":
            for cam_idx in [0, 1, 2, 3]:
                self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW) # CAP_DSHOW Windows'ta daha hızlı açılır
                if self.cap.isOpened():
                    self.current_source = cam_idx
                    break
            if self.cap and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.cap = cv2.VideoCapture(self.current_source)

        if not self.cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror(
                "Hata", f"Kaynak açılamadı:\n{self.current_source}"))
            self.is_running = False
            return

        try:
            while self.is_running:
                if self.paused:
                    time.sleep(0.05)
                    continue

                # Seek işlemi
                offset = self.seek_frames
                if offset != 0 and self.source_type == "video" and self.cap:
                    cur = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, cur + offset))
                    self.seek_frames = 0
                    self.analyzer.reset()
                    while not self.frame_queue.empty():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            break

                if self.cap is None:
                    break
                ret, frame = self.cap.read()
                if not ret:
                    if self.source_type == "video":
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.analyzer.reset()
                        continue
                    else:
                        break

                # FPS
                t_now = time.time()
                elapsed = t_now - self.last_fps_time
                if elapsed > 0:
                    self.fps = 1.0 / elapsed
                    self.fps_history.append(self.fps)
                self.last_fps_time = t_now
                self.frame_count += 1

                # MIL Anomali Analizi
                score, behaviors = self.analyzer.analyze_frame(frame)
                self.current_score = score
                self.current_behaviors = behaviors

                # Alarm kontrolü
                if score >= 70 and not self.alarm_active:
                    self.alarm_active = True
                    self.alarm_count += 1
                elif score < 55:
                    self.alarm_active = False

                # HUD çizimi kaldırıldı (Sağ panelde zaten tüm bilgiler var)

                # Queue'ya gönder
                if self.source_type == "video":
                    sent = False
                    while self.is_running and not sent:
                        if self.paused:
                            time.sleep(0.05)
                            continue
                        try:
                            self.frame_queue.put((frame, score, behaviors), timeout=0.05)
                            sent = True
                        except queue.Full:
                            pass
                else:
                    # Webcam: eski frame'i at, yenisini koy
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        self.frame_queue.put_nowait((frame, score, behaviors))
                    except queue.Full:
                        pass

        finally:
            if self.cap:
                self.cap.release()
                self.cap = None

        self.root.after(0, lambda: self.status_var.set("⏹  Video bitti"))

    def _display_loop(self):
        """Ana thread: queue'dan frame al → Tkinter'a göster → UI güncelle."""
        if not self.is_running:
            return

        try:
            frame, score, behaviors = self.frame_queue.get_nowait()

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lw = self.video_label.master.winfo_width()
            lh = self.video_label.master.winfo_height()
            if lw > 10 and lh > 10:
                h, w = frame_rgb.shape[:2]
                scale = min(lw / w, lh / h)
                frame_rgb = cv2.resize(frame_rgb,
                                       (int(w * scale), int(h * scale)),
                                       interpolation=cv2.INTER_LINEAR)

            pil_img = Image.fromarray(frame_rgb)
            tk_img  = ImageTk.PhotoImage(pil_img)
            self.video_label.config(image=tk_img, text="")
            self.video_label.image = tk_img

            self._update_ui(score, behaviors)
            self.score_history.append(score)

        except queue.Empty:
            pass

        # Frame hızını ayarla
        if self.source_type == "video":
            fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 30.0
            fps = fps if fps > 0 else 30.0
            delay = max(10, min(500, int((1000.0 / fps) / max(self.playback_speed, 0.1))))
        else:
            delay = 33  # ~30fps

        self.root.after(delay, self._display_loop)

    # ─── UI Güncelleme ────────────────────────────────────────────────────────

    def _update_ui(self, score: float, behaviors: dict):
        """Skor, renkler, LED'ler ve istatistikleri güncelle."""

        # Renk ve uyarı metni
        if score < 35:
            color      = COLORS["accent_green"]
            alert_text = "✅  NORMAL"
        elif score < 55:
            color      = COLORS["accent_yellow"]
            alert_text = "⚠️  DİKKAT"
        elif score < 75:
            color      = "#f97316"
            alert_text = "🚨  ŞÜPHELİ"
        else:
            color      = COLORS["accent_red"]
            alert_text = "🔴  ALARM!"

        self.score_lbl.config(text=f"{score:.0f}", fg=color)
        self.alert_var.set(alert_text)
        self.alert_label.config(fg=color)

        # Alert kart yanıp sönme
        if score >= 75 and self.alarm_active:
            pulse  = int(time.time() * 3) % 2
            card_bg = "#251212" if pulse else COLORS["bg_card"]
            self.alert_card.config(bg=card_bg,
                                   highlightbackground=COLORS["accent_red"],
                                   highlightthickness=2)
            for child in self.alert_card.winfo_children():
                if isinstance(child, tk.Label):
                    child.config(bg=card_bg)
        else:
            self.alert_card.config(bg=COLORS["bg_card"],
                                   highlightbackground=COLORS["border"],
                                   highlightthickness=1)
            for child in self.alert_card.winfo_children():
                if isinstance(child, tk.Label):
                    child.config(bg=COLORS["bg_card"])

        # LED davranışlar (Artık Gerçek Yapay Zeka'dan geliyor!)
        for key, (txt_lbl, led, core_id, glow_id) in getattr(self, "behavior_widgets", {}).items():
            active = behaviors.get(key, False)
            if active:
                led.itemconfig(core_id, fill=COLORS["accent_red"])
                led.itemconfig(glow_id, fill="#381b24")
                txt_lbl.config(fg=COLORS["text_primary"])
            else:
                led.itemconfig(core_id, fill=COLORS["text_muted"])
                led.itemconfig(glow_id, fill=COLORS["bg_card"])
                txt_lbl.config(fg=COLORS["text_secondary"])

        # İstatistikler
        avg_fps = np.mean(list(self.fps_history)) if self.fps_history else 0
        self.fps_label.config(text=f"{avg_fps:.1f}")
        self.frame_label.config(text=str(self.frame_count))
        self.alarm_label.config(
            text=str(self.alarm_count),
            fg=COLORS["accent_red"] if self.alarm_count > 0 else COLORS["text_primary"])
        self.status_label.config(text="▶ Çalışıyor" if self.is_running else "Bekliyor")

        # Score bar
        self._draw_bar_val(score, color)

    def _draw_bar(self, event=None):
        self._draw_bar_val(self.current_score)

    def _draw_bar_val(self, score: float, color: str = None):
        if color is None:
            color = COLORS["accent_green"]
        c = self.score_bar
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 2:
            return
        c.create_rectangle(0, 0, w, h, fill=COLORS["bg_dark"], outline="")
        fill_w = int(w * score / 100)
        if fill_w > 0:
            c.create_rectangle(0, 2, fill_w, h - 2, fill=color, outline="")

    # ─── Skor Grafiği ─────────────────────────────────────────────────────────

    def _start_graph_update(self):
        self._draw_graph()
        self.root.after(500, self._start_graph_update)

    def _draw_graph(self):
        c = self.graph_canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 10 or h < 10:
            return

        # Zemin çizgisi
        c.create_line(0, h // 2, w, h // 2,
                      fill=COLORS["border"], dash=(4, 4))
        # %55 ve %75 tehlike çizgileri
        y55 = int(h - (55 / 100) * h)
        y75 = int(h - (75 / 100) * h)
        c.create_line(0, y55, w, y55, fill=COLORS["accent_yellow"], dash=(3, 4))
        c.create_line(0, y75, w, y75, fill=COLORS["accent_red"],    dash=(3, 4))

        history = list(self.score_history)
        if len(history) < 2:
            return

        xs = np.linspace(0, w, len(history))
        ys = [h - (s / 100) * h for s in history]

        for i in range(len(xs) - 1):
            clr = ("#3fb950" if history[i] < 35 else
                   "#d29922" if history[i] < 55 else
                   "#f97316" if history[i] < 75 else "#da3633")
            c.create_line(xs[i], ys[i], xs[i+1], ys[i+1],
                          fill=clr, width=2, smooth=True)


# ─── Giriş ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app  = SucAnalizApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app._stop(), root.destroy()))
    root.mainloop()
