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
from tkinter import ttk

ROOT = Path.home() / ".local/share/nemo-speech"
MODEL = Path.home() / "Downloads/videos/Nemotron-3-Diarization.q8_0.gguf"
COLORS = ("#91db26", "#39b9ec", "#cb55ec", "#f1b348", "#f14d80",
          "#38c9a0", "#a293f8", "#d2dc74")
BG, TILE, EDGE, MUTED = "#101411", "#161c18", "#2a332c", "#93a397"
WINDOW = 30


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
        opening = bind("diar_stream_open", c.c_int, handle, c.POINTER(handle))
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
            self.check(opening(self.model, c.byref(self.stream)))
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

    def close(self):
        self.close_stream(self.stream)
        self.destroy(self.model)


def capture(model, gpu, source, events, stop):
    engine = None
    try:
        engine = Diarizer(model, gpu)
        events.put(("ready", (engine.n, engine.dt)))
        cmd = ["parec", "--raw", "--format=float32le", "--rate=16000", "--channels=1",
               "--latency-msec=100", "--device", source]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as recorder:
            try:
                while not stop.is_set():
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
        self.history = [deque() for _ in range(self.n)]
        self.active = [False] * self.n
        self.status = "Carregando modelo…"
        root.title("Diarização ao vivo")
        root.geometry("552x690")
        root.minsize(440, 640)
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=0)
        tk.Label(bar, text="Fonte de áudio", bg=BG, fg=MUTED).pack(side="left", padx=(22, 10))
        self.selector = ttk.Combobox(bar, state="readonly", postcommand=self.list_sources)
        self.selector.pack(side="left", fill="x", expand=True, padx=(0, 22), pady=10)
        self.selector.set(args.source)
        self.selector.bind("<<ComboboxSelected>>", self.select_source)
        self.source = args.source
        self.pending = False
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.start_capture()
        self.refresh()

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
        self.stop.set()
        self.pending = True
        self.status = "Trocando fonte…"
        self.draw()

    def start_capture(self):
        self.pending = False
        self.source = self.selector.get()
        self.stop = threading.Event()
        self.events = queue.SimpleQueue()
        self.elapsed = 0
        self.active = [False] * self.n
        self.history = [deque() for _ in self.active]
        self.status = "Carregando modelo…"
        self.worker = threading.Thread(target=capture, daemon=True,
                                       args=(self.args.model, self.args.gpu, self.source,
                                             self.events, self.stop))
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
            if kind == "ready":
                self.n, self.dt = value
                self.active = [False] * self.n
                self.history = [deque() for _ in self.active]
                self.status = "Aguardando áudio"
            elif kind == "error":
                self.status = value
            else:
                self.elapsed, values = value
                total = len(values) // self.n
                for frame in range(total):
                    t = self.elapsed - (total - frame) * self.dt
                    for i, intervals in enumerate(self.history):
                        prob = values[frame * self.n + i]
                        on = prob >= (0.45 if self.active[i] else 0.55)
                        if on and self.active[i]:
                            intervals[-1][1] = t + self.dt
                        elif on:
                            intervals.append([t, t + self.dt])
                        self.active[i] = on
                        while intervals and intervals[0][1] < self.elapsed - WINDOW:
                            intervals.popleft()
                self.status = "Ao vivo"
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
        label(w-22, 35, f"{self.elapsed:.1f} s", anchor="e")
        cv.create_line(0, 68, w, 68, fill=EDGE)
        gap = 10
        width = (w - 44 - gap) / 2
        for i in range(self.n):
            x = 22 + (i % 2) * (width + gap)
            y = 84 + (i // 2) * 62
            color = COLORS[i % len(COLORS)]
            active = self.active[i]
            cv.create_rectangle(x, y, x+width, y+52, outline=color if active else EDGE,
                                fill="#222a23" if active else TILE, width=2 if active else 1)
            cv.create_oval(x+13, y+21, x+23, y+31, fill=color, outline="")
            label(x+34, y+18, f"Locutor {i+1}", "#f4f6f2" if active else "#bdc8c0", 11, True)
            label(x+34, y+37, "Falando" if active else "Inativo", color if active else MUTED, 9)
        top = 99 + ((self.n+1)//2)*62
        span = min(31, (h-top-58)/self.n)
        start = max(0, self.elapsed-WINDOW)
        left, right = 62, w-23
        for i, runs in enumerate(self.history):
            y = top + i*span
            color = COLORS[i % len(COLORS)]
            label(22, y, f"S{i+1}", color, 11, True)
            cv.create_line(left, y, right, y, fill="#232c26", width=9, capstyle="round")
            for a, b in runs:
                x1 = left+(max(a,start)-start)/WINDOW*(right-left)
                x2 = left+(b-start)/WINDOW*(right-left)
                cv.create_line(x1, y, max(x1+1,x2), y, fill=color, width=8, capstyle="round")
        label(left, top+self.n*span, f"{start:.0f} s", size=8)
        label(right, top+self.n*span, f"{start+WINDOW:.0f} s", size=8, anchor="e")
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
