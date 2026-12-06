#!/usr/bin/env python3
"""Painel de atividade vocal em tempo real para o NeMo Speech e PulseAudio."""
import argparse
import ctypes as c
import os
from collections import deque
from pathlib import Path
import queue
import select
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, ttk

ROOT = Path.home() / ".local/share/nemo-speech"
MODEL = Path.home() / "Downloads/videos/Nemotron-3-Diarization.q8_0.gguf"
COLORS = ("#91db26", "#39b9ec", "#cb55ec", "#f1b348", "#f14d80",
          "#38c9a0", "#a293f8", "#d2dc74")
BG, TILE, EDGE, MUTED = "#101411", "#161c18", "#2a332c", "#93a397"
WINDOWS = (15, 30, 60, 120)
SENSITIVITY = {"Alta": (40, 30), "Equilibrada": (55, 45), "Baixa": (70, 60)}


class Speaker:
    def __init__(self):
        self.prob = 0.0
        self.active = self.seen = False
        self.pending_since = None
        self.runs = deque()

    def update(self, prob, start, end, onset, offset, speech, pause):
        self.prob = prob
        threshold = offset if self.active else onset
        above = prob >= threshold
        if above == self.active:
            self.pending_since = None
            if self.active:
                self.runs[-1][1] = end
        else:
            if self.pending_since is None:
                self.pending_since = start
            delay = pause if self.active else speech
            if end - self.pending_since + 1e-7 >= delay:
                if above:
                    self.runs.append([self.pending_since, end])
                    self.seen = True
                self.active = above
                self.pending_since = None
        while self.runs and self.runs[0][1] < end - WINDOWS[-1]:
            self.runs.popleft()



class Config(c.Structure):
    _fields_ = [("size", c.c_size_t), ("model_path", c.c_char_p),
                ("gpu", c.c_int32), ("preset", c.c_char_p)] + [
                    (name, c.c_int32) for name in
                    ("chunk", "right", "left", "fifo", "cache", "period")]


class Diarizer:
    def __init__(self, model, gpu):
        lib = c.CDLL(str(ROOT / "lib/libnemo_speech_asr_c.so"))
        handle, fp = c.c_void_p, c.POINTER(c.c_float)
        def bind(name, result, *args):
            fn = getattr(lib, "nemo_speech_" + name)
            fn.restype, fn.argtypes = result, args
            return fn
        self.error = bind("asr_last_error", c.c_char_p)
        create = bind("diar_create", c.c_int, c.POINTER(Config), c.POINTER(handle))
        self.destroy = bind("diar_destroy", None, handle)
        self.open_stream = bind("diar_stream_open", c.c_int, handle, c.POINTER(handle))
        self.finish = bind("diar_stream_finish", c.c_int, handle)
        self.close_stream = bind("diar_stream_close", None, handle)
        self.push = bind("diar_stream_push_f32", c.c_int, handle, fp, c.c_size_t, c.c_int)
        self.count = bind("diar_frame_count", c.c_int64, handle)
        self.first = bind("diar_frame_probs_start", c.c_int64, handle)
        self.probs = bind("diar_frame_probs", c.c_int, handle, fp, c.c_size_t)
        self.model, self.stream = handle(), handle()
        cfg = Config(c.sizeof(Config), os.fsencode(model), gpu, None, 0, 0, -1, 0, 0, 0)
        self.check(create(c.byref(cfg), c.byref(self.model)))
        try:
            self.n = bind("diar_num_speakers", c.c_int, handle)(self.model)
            self.dt = bind("diar_seconds_per_frame", c.c_double, handle)(self.model)
            self.check(self.open_stream(self.model, c.byref(self.stream)))
        except Exception:
            self.destroy(self.model)
            raise
        self.cursor = 0
        self.buffer = (c.c_float * 0)()

    def check(self, status):
        if status:
            raise RuntimeError((self.error() or b"Falha no NeMo").decode(errors="replace"))

    def advance(self, data):
        audio = (c.c_float * (len(data) // 4)).from_buffer_copy(data)
        self.check(self.push(self.stream, audio, len(audio), 16000))
        return self.read_frames()

    def read_frames(self):
        end = self.count(self.stream)
        if end == self.cursor:
            return None
        start = self.first(self.stream)
        length = (end - start) * self.n
        if len(self.buffer) < length:
            self.buffer = (c.c_float * max(length, 2 * len(self.buffer)))()
        self.check(self.probs(self.stream, self.buffer, len(self.buffer)))
        result = self.buffer[(max(start, self.cursor) - start) * self.n:length]
        self.cursor = end
        return end * self.dt, result

    def renew_stream(self):
        fresh = c.c_void_p()
        self.check(self.open_stream(self.model, c.byref(fresh)))
        self.close_stream(self.stream)
        self.stream = fresh
        self.cursor = 0

    def close(self):
        self.close_stream(self.stream)
        self.destroy(self.model)


def capture(model, gpu, source, events, stop, reset):
    engine = None
    try:
        engine = Diarizer(model, gpu)
        cmd = ["parec", "--raw", "--format=float32le", "--rate=16000", "--channels=1",
               "--latency-msec=100", "--device", source]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as recorder:
            try:
                events.put(("ready", (engine.n, engine.dt)))
                while not stop.is_set():
                    if reset.is_set():
                        engine.check(engine.finish(engine.stream))
                        tail = engine.read_frames()
                        if tail:
                            events.put(("frames", tail))
                        engine.renew_stream()
                        reset.clear()
                        events.put(("reset", None))
                    if not select.select([recorder.stdout], [], [], 0.15)[0]:
                        continue
                    data = os.read(recorder.stdout.fileno(), 6400)
                    if not data:
                        raise RuntimeError("Captura interrompida. Verifique a fonte " + source)
                    update = engine.advance(data)
                    if update:
                        events.put(("frames", update))
            finally:
                recorder.terminate()
    except Exception as exc:
        events.put(("error", str(exc)))
    finally:
        if engine:
            engine.close()


class Panel:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.events = queue.SimpleQueue()
        self.stop = threading.Event()
        self.n, self.elapsed = 8, 0
        self.speakers = []
        self.sensitivity = tk.StringVar(value="Equilibrada")
        self.onset = tk.IntVar(value=55)
        self.offset = tk.IntVar(value=45)
        self.speech = tk.IntVar(value=150)
        self.pause = tk.IntVar(value=300)
        self.window = tk.IntVar(value=30)
        self.only_seen = tk.BooleanVar()
        self.auto_reset = tk.BooleanVar(value=False)
        self.session = 0
        self.dialog = None
        self.status = "Carregando modelo…"
        root.title("Diarização ao vivo")
        root.geometry("630x760")
        root.minsize(560, 660)
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=0)
        tk.Label(bar, text="Fonte de áudio", bg=BG, fg=MUTED).pack(side="left", padx=(22, 10))
        self.selector = ttk.Combobox(bar, state="readonly", postcommand=self.list_sources)
        self.selector.pack(side="left", fill="x", expand=True, padx=(0, 22), pady=10)
        self.selector.set(args.source)
        self.selector.bind("<<ComboboxSelected>>", self.select_source)
        self.source = args.source
        self.pending = False
        controls = ttk.Frame(root, padding=(16, 6))
        controls.pack(fill="x")
        ttk.Label(controls, text="Sensibilidade").grid(row=0, column=0, sticky="w")
        preset = ttk.Combobox(controls, width=13, textvariable=self.sensitivity,
                              state="readonly", values=list(SENSITIVITY))
        preset.grid(row=1, column=0, padx=(0, 14))
        preset.bind("<<ComboboxSelected>>", self.apply_preset)
        ttk.Label(controls, text="Pausa mínima (ms)").grid(row=0, column=1)
        self.slider(controls, self.pause, 0, 1000, 25).grid(row=1, column=1)
        ttk.Label(controls, text="Histórico (s)").grid(row=0, column=2)
        history = ttk.Combobox(controls, width=5, textvariable=self.window,
                               values=WINDOWS, state="readonly")
        history.grid(row=1, column=2, padx=14)
        history.bind("<<ComboboxSelected>>", lambda _: self.draw())
        ttk.Button(controls, text="Avançado…", command=self.advanced).grid(row=1, column=3)
        ttk.Checkbutton(controls, text="Mostrar apenas quem já falou", variable=self.only_seen,
                        command=self.draw).grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.reset_button = ttk.Button(controls, text="Reiniciar locutores", command=self.request_reset)
        self.reset_button.grid(row=3, column=0, sticky="w", pady=4)
        ttk.Checkbutton(controls, text="Reset automático no 8º locutor", variable=self.auto_reset,
                        command=self.check_auto_reset).grid(row=3, column=1, columnspan=3, sticky="w")
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.start_capture()
        self.refresh()

    @staticmethod
    def slider(parent, variable, low, high, step, command=None):
        return tk.Scale(parent, orient="horizontal", from_=low, to=high, resolution=step,
                        length=145, variable=variable, command=command, highlightthickness=0)

    def apply_preset(self, _event):
        onset, offset = SENSITIVITY[self.sensitivity.get()]
        self.onset.set(onset)
        self.offset.set(offset)
        self.draw()

    def threshold_changed(self, which):
        if self.offset.get() >= self.onset.get():
            if which == "onset":
                self.offset.set(self.onset.get() - 1)
            else:
                self.onset.set(self.offset.get() + 1)
        pair = (self.onset.get(), self.offset.get())
        self.sensitivity.set(next((name for name, limits in SENSITIVITY.items()
                                   if limits == pair), "Personalizada"))
        self.draw()

    def advanced(self):
        if self.dialog is not None and self.dialog.winfo_exists():
            self.dialog.lift()
            return
        self.dialog = tk.Toplevel(self.root)
        self.dialog.title("Ajustes avançados")
        self.dialog.transient(self.root)
        box = ttk.Frame(self.dialog, padding=16)
        box.pack(fill="both", expand=True)
        for row, (label, variable, low, high, step, callback) in enumerate((
            ("Limiar de início (%)", self.onset, 2, 100, 1, lambda _: self.threshold_changed("onset")),
            ("Limiar de término (%)", self.offset, 1, 99, 1, lambda _: self.threshold_changed("offset")),
            ("Fala mínima (ms)", self.speech, 0, 1000, 25, None),
        )):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w")
            self.slider(box, variable, low, high, step, callback).grid(row=row, column=1)
        ttk.Separator(box).grid(row=3, columnspan=2, sticky="ew", pady=10)
        path = tk.StringVar(value=str(self.args.model))
        def browse():
            selected = filedialog.askopenfilename(parent=self.dialog, title="Modelo de diarização",
                                                  filetypes=[("Modelo GGUF", "*.gguf")])
            if selected:
                path.set(selected)
        ttk.Button(box, text="Selecionar GGUF…", command=browse).grid(row=4, column=0, sticky="w")
        ttk.Label(box, textvariable=path, wraplength=240).grid(row=4, column=1)
        gpu_label = f"GPU {max(0, self.args.gpu)}"
        device = ttk.Combobox(box, state="readonly", values=("CPU", gpu_label), width=12)
        device.set("CPU" if self.args.gpu < 0 else gpu_label)
        ttk.Label(box, text="Processamento").grid(row=5, column=0, sticky="w")
        device.grid(row=5, column=1, pady=8)
        def restart():
            self.args.model = Path(path.get())
            self.args.gpu = -1 if device.get() == "CPU" else int(gpu_label.split()[1])
            self.restart_session()
            self.dialog.destroy()
        ttk.Button(box, text="Aplicar modelo e reiniciar sessão", command=restart).grid(
            row=6, columnspan=2, sticky="ew")

    def list_sources(self):
        try:
            result = subprocess.run(["pactl", "list", "short", "sources"], text=True,
                                    capture_output=True, check=True, timeout=2)
            self.selector["values"] = [line.split("\t")[1] for line in result.stdout.splitlines()
                                       if "\t" in line]
        except (OSError, subprocess.SubprocessError) as exc:
            self.selector["values"] = ()
            self.status = f"Falha ao listar fontes: {exc}"
            self.draw()

    def select_source(self, _event):
        if self.selector.get() == self.source and self.worker.is_alive() and not self.pending:
            return
        self.restart_session()

    def request_reset(self):
        if self.pending or self.reset_button.instate(["disabled"]):
            return
        self.reset_button.state(["disabled"])
        self.reset.set()
        self.status = "Reiniciando locutores…"
        self.draw()

    def check_auto_reset(self):
        if self.auto_reset.get() and sum(s.seen for s in self.speakers) >= 8:
            self.request_reset()

    def restart_session(self):
        self.reset_button.state(["disabled"])
        self.stop.set()
        self.pending = True
        self.status = "Reiniciando sessão…"
        self.draw()

    def start_capture(self):
        self.pending = False
        self.source = self.selector.get()
        self.reset = threading.Event()
        self.reset_button.state(["disabled"])
        self.boundaries = deque()
        self.previous_runs = [deque() for _ in range(self.n)]
        self.session_start = 0
        self.stop = threading.Event()
        self.events = queue.SimpleQueue()
        self.elapsed = 0
        self.speakers = [Speaker() for _ in range(self.n)]
        self.status = "Carregando modelo…"
        self.worker = threading.Thread(target=capture, daemon=True,
                                       args=(self.args.model, self.args.gpu, self.source,
                                             self.events, self.stop, self.reset))
        self.worker.start()
        self.draw()

    def close(self):
        self.stop.set()
        self.root.destroy()

    def refresh(self):
        if self.pending and not self.worker.is_alive():
            self.start_capture()
        changed = False
        while not self.pending and not self.events.empty():
            kind, value = self.events.get()
            changed = True
            if kind in ("ready", "reset"):
                if kind == "ready":
                    self.n, self.dt = value
                    self.previous_runs = [deque() for _ in range(self.n)]
                else:
                    for runs, speaker in zip(self.previous_runs, self.speakers):
                        runs.extend(speaker.runs)
                    self.session_start = self.elapsed
                    self.boundaries.append((self.elapsed, self.session + 1))
                self.session += 1
                self.reset_button.state(["!disabled"])
                self.speakers = [Speaker() for _ in range(self.n)]
                self.status = "Aguardando áudio"
            elif kind == "error":
                self.reset_button.state(["disabled"])
                self.status = value
            else:
                relative_end, values = value
                self.elapsed = self.session_start + relative_end
                cutoff = self.elapsed - WINDOWS[-1]
                while self.boundaries and self.boundaries[0][0] < cutoff:
                    self.boundaries.popleft()
                for runs in self.previous_runs:
                    while runs and runs[0][1] < cutoff:
                        runs.popleft()
                total = len(values) // self.n
                limits = (self.onset.get()/100, self.offset.get()/100,
                          self.speech.get()/1000, self.pause.get()/1000)
                for frame in range(total):
                    t = self.elapsed - (total - frame) * self.dt
                    for i, speaker in enumerate(self.speakers):
                        speaker.update(values[frame*self.n+i], t, t+self.dt, *limits)
                if not self.reset_button.instate(["disabled"]):
                    self.status = "Ao vivo"
                    self.check_auto_reset()
        if changed:
            self.draw()
        self.root.after(75, self.refresh)

    def draw(self):
        cv = self.canvas
        cv.delete("all")
        w, h = cv.winfo_width(), cv.winfo_height()
        def label(x, y, text, color=MUTED, size=10, bold=False, anchor="w"):
            cv.create_text(x, y, text=text, fill=color, anchor=anchor,
                           font=("DejaVu Sans", size, "bold" if bold else "normal"))
        label(22, 35, "ATIVIDADE DOS LOCUTORES", "#eef4ef", 12, True)
        session = f"Sessão {self.session}   ·   " if self.session else ""
        label(w-22, 35, f"{session}{self.elapsed:.1f} s", anchor="e")
        cv.create_line(0, 68, w, 68, fill=EDGE)
        gap = 10
        width = (w - 44 - gap) / 2
        visible = [i for i, speaker in enumerate(self.speakers)
                   if speaker.seen or not self.only_seen.get()]
        if not visible:
            label(22, 88, "Aguardando o primeiro locutor…")
        for row, i in enumerate(visible):
            speaker = self.speakers[i]
            x = 22 + (row % 2) * (width + gap)
            y = 84 + (row // 2) * 62
            color = COLORS[i % len(COLORS)]
            active = speaker.active
            cv.create_rectangle(x, y, x+width, y+52, outline=color if active else EDGE,
                                fill="#222a23" if active else TILE, width=2 if active else 1)
            cv.create_oval(x+13, y+21, x+23, y+31, fill=color, outline="")
            label(x+34, y+18, f"Locutor {i+1}", "#f4f6f2" if active else "#bdc8c0", 11, True)
            label(x+34, y+37, "Falando" if active else "Inativo", color if active else MUTED, 9)
            label(x+width-12, y+23, f"{speaker.prob:.0%}", MUTED, 10, anchor="e")
            meter_left, meter_right = x+12, x+width-12
            def position(probability):
                return meter_left + probability * (meter_right-meter_left)
            cv.create_line(meter_left, y+48, meter_right, y+48, fill=EDGE, width=3)
            cv.create_line(meter_left, y+48, position(speaker.prob), y+48, fill=color, width=3)
            threshold = self.offset.get() if active else self.onset.get()
            marker = position(threshold/100)
            cv.create_line(marker, y+44, marker, y+51, fill=MUTED)
        top = 99 + ((len(visible)+1)//2)*62
        window = self.window.get()
        start = max(0, self.elapsed-window)
        left, right = 62, w-23
        timeline = sorted(set(visible).union(
            i for i, runs in enumerate(self.previous_runs) if runs and runs[-1][1] > start))
        span = min(31, (h-top-58)/max(1, len(timeline)))
        for row, i in enumerate(timeline):
            runs = (*self.previous_runs[i], *self.speakers[i].runs)
            y = top + row*span
            color = COLORS[i % len(COLORS)]
            label(22, y, f"S{i+1}", color, 11, True)
            cv.create_line(left, y, right, y, fill="#232c26", width=9, capstyle="round")
            for a, b in runs:
                if b <= start:
                    continue
                x1 = left+(max(a,start)-start)/window*(right-left)
                x2 = left+(b-start)/window*(right-left)
                cv.create_line(x1, y, max(x1+1,x2), y, fill=color, width=8, capstyle="round")
        for boundary, number in self.boundaries:
            if boundary >= start:
                x = left+(boundary-start)/window*(right-left)
                cv.create_line(x, top-8, x, top+len(timeline)*span, dash=(2, 3), fill=MUTED)
                label(x, top-12, f"#{number}", size=8, anchor="e")
        label(left, top+len(timeline)*span+12, f"{start:.0f} s", size=8)
        label(right, top+len(timeline)*span+12, f"{start+window:.0f} s", size=8, anchor="e")
        cv.create_text(22, h-20, anchor="w", width=w-44, fill=MUTED,
                       text=self.status + "  ·  " + self.source, font=("DejaVu Sans", 9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="audio_virtual_1.monitor")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--gpu", type=int, default=0, help="Índice da GPU ou -1 para CPU")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    root = tk.Tk()
    panel = Panel(root, args)
    try:
        root.mainloop()
    finally:
        panel.stop.set()
        panel.worker.join(timeout=2)
