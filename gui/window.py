"""Main window."""
import csv
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from neuroai.analysis import analyze
from neuroai.metrics import alarms
from neuroai.config import CHANNELS, DATA, FS, MODEL_PATH as MODEL, ROOT
from .plots import draw_results


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NeuroAI - EEG Seizure Prediction (research use only)")
        self.geometry("1000x700")
        self.jobs = queue.Queue()      # worker threads post UI updates here
        self.result = None
        self.found = []
        self.proc = None
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Control-o>", lambda _: self.open_file())

        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        self.train_btn = ttk.Button(bar, text="Download data and train", command=self.train)
        self.train_btn.pack(side="left")
        self.open_btn = ttk.Button(bar, text="Open EDF file", command=self.open_file)
        self.open_btn.pack(side="left", padx=8)
        ttk.Label(bar, text="Alarm threshold").pack(side="left")
        self.thr = tk.DoubleVar(value=0.5)
        tk.Scale(bar, from_=0.05, to=0.95, resolution=0.05, orient="horizontal",
                 variable=self.thr, command=lambda _: self.draw()).pack(side="left")
        ttk.Label(bar, text="Channel").pack(side="left", padx=(12, 4))
        self.channel = ttk.Combobox(bar, values=CHANNELS, state="readonly", width=8)
        self.channel.current(0)
        self.channel.bind("<<ComboboxSelected>>", lambda _: self.draw())
        self.channel.pack(side="left")
        ttk.Button(bar, text="Export CSV", command=self.export).pack(side="right")
        self.status = ttk.Label(self, text="Ready", padding=(8, 0))
        self.status.pack(fill="x")
        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.pack(fill="x", padx=8, pady=4)
        if not MODEL.exists():
            self.status.config(text="Step 1: click 'Download data and train'")
        else:
            self.status.config(text="Model ready. Click 'Open EDF file' (Ctrl+O)")

        self.fig = Figure(layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, self)
        NavigationToolbar2Tk(self.canvas, self)
        self.events = ttk.Treeview(self, columns=("time", "p"), show="headings", height=5)
        for col, text in zip(("time", "p"), ("Alarm time (s)", "Max probability")):
            self.events.heading(col, text=text)
        self.events.pack(side="bottom", fill="x")
        self.events.bind("<Double-1>", self.zoom)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.after(100, self.poll)

    def poll(self):
        while not self.jobs.empty():
            self.jobs.get()()
        self.after(100, self.poll)

    def run(self, work):
        if str(self.open_btn["state"]) == "disabled":
            return
        self.progress.start()
        for b in (self.train_btn, self.open_btn):
            b.config(state="disabled")

        def task():
            try:
                work()
            except Exception as e:
                msg = str(e)
                self.jobs.put(lambda: messagebox.showerror("Error", msg))
                self.jobs.put(lambda: self.status.config(text="Failed"))
            finally:
                self.jobs.put(self.unlock)
        threading.Thread(target=task, daemon=True).start()

    def unlock(self):
        self.progress.stop()
        for b in (self.train_btn, self.open_btn):
            b.config(state="normal")

    def say(self, text):
        self.jobs.put(lambda: self.status.config(text=text[:150]))

    def train(self):
        def work():
            for script in ("neuroai.download", "neuroai.train"):
                proc = self.proc = subprocess.Popen([sys.executable, "-u", "-m", script], cwd=ROOT, text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                for line in proc.stdout:
                    print(line, end="")
                    self.say(line.strip())
                if proc.wait() != 0:
                    raise RuntimeError(f"{script} failed. See the terminal for details.")
            self.say("Training finished. Open an EDF file, e.g. data/chb01/chb01_26.edf")
        self.run(work)

    def open_file(self):
        if not MODEL.exists():
            messagebox.showinfo("No model", "Click 'Download data and train' first.")
            return
        path = filedialog.askopenfilename(initialdir=DATA if DATA.exists() else ROOT, filetypes=[("EDF files", "*.edf")])
        if not path:
            return

        def work():
            self.say("Analyzing...")
            signal, probs, threshold = analyze(path)

            def done():
                self.result = signal, probs
                self.thr.set(threshold)
                self.draw()
                self.status.config(text=f"{Path(path).name}: {signal.shape[1] / FS / 60:.1f} min")
            self.jobs.put(done)
        self.run(work)

    def draw(self):
        if self.result is None:
            return
        signal, probs = self.result
        events = self.found = alarms(probs, self.thr.get())
        self.top = draw_results(self.fig, signal, probs, self.thr.get(), events, self.channel.current())
        self.events.delete(*self.events.get_children())
        for t, p in events:
            self.events.insert("", "end", values=(t, f"{p:.2f}"))
        self.canvas.draw_idle()

    def zoom(self, _):
        row = self.events.focus()
        if row:
            t, _p = self.found[self.events.index(row)]
            self.top.set_xlim(max(0, t - 120), t + 60)
            self.canvas.draw_idle()

    def export(self):
        if self.result is None:
            messagebox.showinfo("Nothing to export", "Open an EDF file first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="alarms.csv")
        if path:
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["alarm_time_s", "max_probability"])
                writer.writerows(self.found)

    def close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("Quit", "A download or training is running. Stop it and quit?"):
                return
            self.proc.terminate()
        self.destroy()
