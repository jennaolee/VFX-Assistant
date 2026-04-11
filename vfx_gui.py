import os
import sys
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox

try:
    import cv2
    from PIL import Image, ImageTk
    _THUMBNAIL_SUPPORT = True
except ImportError:
    _THUMBNAIL_SUPPORT = False

def _extract_thumbnail(video_path: str, size=(240, 135)) -> "ImageTk.PhotoImage | None":
    """Return a tkinter-compatible thumbnail from the first readable frame."""
    if not _THUMBNAIL_SUPPORT:
        return None
    try:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 4))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img.thumbnail(size, Image.LANCZOS)
        thumb = Image.new("RGB", size, (20, 20, 20))
        offset = ((size[0] - img.width) // 2, (size[1] - img.height) // 2)
        thumb.paste(img, offset)
        return ImageTk.PhotoImage(thumb)
    except Exception:
        return None

class VFXAssistantApp:
    LOG_BG = "#1a1a2e"
    LOG_FG = "#e0e0e0"
    LOG_SEL = "#3a3a5e"
    ACCENT = "#5b8dee"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("VFX Assistant")
        self.root.geometry("1080x700")
        self.root.minsize(800, 560)

        self._process: subprocess.Popen | None = None
        self._thumb_ref = None

        self._configure_styles()
        self._build_ui()

    def _configure_styles(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure("TFrame", background="#f0f2f5")
        s.configure("TLabel", background="#f0f2f5", font=("Helvetica", 10))
        s.configure("Header.TLabel", background="#f0f2f5", font=("Helvetica", 10, "bold"))
        s.configure("TCheckbutton", background="#f0f2f5")
        s.configure("TRadiobutton", background="#f0f2f5")
        s.configure("Section.TFrame", background="#e2e6ec", relief="flat")
        s.configure("Run.TButton",
                    font=("Helvetica", 11, "bold"),
                    foreground="white",
                    background=self.ACCENT,
                    padding=8)
        s.map("Run.TButton",
              background=[("active", "#4a7de0"), ("disabled", "#a0b0c8")])

    def _build_ui(self):
        self.root.configure(bg="#f0f2f5")
        self.root.columnconfigure(0, weight=0, minsize=320)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        left = ttk.Frame(self.root, padding=(12, 12, 6, 12))
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)

        right = ttk.Frame(self.root, padding=(6, 12, 12, 12))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        self._build_controls(left)
        self._build_log(right)

    def _build_controls(self, parent):
        canvas = tk.Canvas(parent, bg="#f0f2f5", 
                           borderwidth=0,
                           highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        self._ctrl = ttk.Frame(canvas)
        self._ctrl.bind("<Configure>",
                        lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self._ctrl, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)

        canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        c = self._ctrl
        c.columnconfigure(0, weight=1)
        r = 0
        r = self._section_label(c, r, "Input Video")

        thumb_outer = ttk.Frame(c, style="Section.TFrame")
        thumb_outer.grid(row=r, column=0, sticky="ew", pady=(0, 6))
        thumb_outer.columnconfigure(0, weight=1)
        r += 1

        self._thumb_label = tk.Label(
            thumb_outer,
            text="Click to select a video file",
            bg="#2a2a3e", fg="#707090",
            width=30, height=6,
            anchor="center",
            cursor="hand2",
        )
        self._thumb_label.grid(row=0, column=0, sticky="ew", padx=1, pady=1)
        self._thumb_label.bind("<Button-1>", lambda _e: self._browse_video())
        self._thumb_label.bind("<Enter>",
                               lambda _e: self._thumb_label.configure(fg="#a0a8c0"))
        self._thumb_label.bind("<Leave>",
                               lambda _e: self._thumb_label.configure(
                                   fg="#707090" if not self.video_path_var.get() else "#a0a8c0"))

        path_row = ttk.Frame(c)
        path_row.grid(row=r, column=0, sticky="ew", pady=(0, 2))
        path_row.columnconfigure(0, weight=1)
        r += 1

        self.video_path_var = tk.StringVar()
        path_entry = ttk.Entry(path_row, textvariable=self.video_path_var,
                               state="readonly", cursor="hand2")
        path_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        path_entry.bind("<Button-1>", lambda _e: self._browse_video())
        ttk.Button(path_row, text="Browse…",
                   command=self._browse_video).grid(row=0, column=1)
        r = self._section_sep(c, r)
        r = self._section_label(c, r, "Creative Prompt")
        self.prompt_text = tk.Text(c, height=3, font=("Helvetica", 10),
                                   wrap="word", relief="flat",
                                   bd=1, highlightthickness=1,
                                   highlightbackground="#c0c4cc",
                                   highlightcolor=self.ACCENT)
        self.prompt_text.grid(row=r, column=0, sticky="ew", pady=(0, 2))
        r += 1
        ttk.Label(c, text='e.g. "Add thick morning fog" or "Swirling smoke"',
                  foreground="#888", font=("Helvetica", 9)).grid(
            row=r, column=0, sticky="w")
        r += 1

        r = self._section_sep(c, r)
        r = self._section_label(c, r, "Mode")

        self.mode_var = tk.StringVar(value="standard")
        modes = [
            ("Standard", "standard",
             "Generate one set of VFX layers and composite onto the full video"),
            ("Variations",  "variations",
             "Generate N alternative looks and pick the best one"),
            ("Multi-effect", "multi",
             "Stack multiple effect types (e.g. fog + smoke)"),
        ]
        for label, val, tip in modes:
            rb = ttk.Radiobutton(c, text=label, variable=self.mode_var,
                                 value=val, command=self._on_mode_change)
            rb.grid(row=r, column=0, sticky="w")
            ttk.Label(c, text=f"  {tip}", foreground="#888",
                      font=("Helvetica", 8)).grid(row=r+1, column=0, sticky="w")
            r += 2

        self._var_frame = ttk.Frame(c)
        self._var_frame.grid(row=r, column=0, sticky="ew", pady=(2, 0))
        ttk.Label(self._var_frame, text="  Number of variations:").pack(side="left")
        self.n_variations_var = tk.IntVar(value=6)
        ttk.Spinbox(self._var_frame, from_=4, to=8,
                    textvariable=self.n_variations_var, width=4).pack(side="left", padx=4)
        r += 1

        self._fx_frame = ttk.Frame(c)
        self._fx_frame.grid(row=r, column=0, sticky="ew", pady=(2, 0))
        ttk.Label(self._fx_frame, text="  Effects (comma-separated):").pack(side="left")
        self.effects_var = tk.StringVar(value="fog,smoke")
        ttk.Entry(self._fx_frame, textvariable=self.effects_var,
                  width=16).pack(side="left", padx=4)
        r += 1

        self._on_mode_change()

        r = self._section_sep(c, r)
        r = self._section_label(c, r, "Output Options")

        self.depth_var = tk.BooleanVar()
        self.compare_var = tk.BooleanVar()
        self.exr_var = tk.BooleanVar()

        opts = [
            (self.depth_var, "Depth-aware compositing",
             "MiDaS depth mask — VFX stays behind foreground objects"),
            (self.compare_var, "Side-by-side comparison video",
             "Output original and composited side by side"),
            (self.exr_var, "Export 16-bit TIFF frame sequence",
             "Write linear TIFF frames for downstream compositing"),
        ]
        for var, label, tip in opts:
            ttk.Checkbutton(c, text=label, variable=var).grid(
                row=r, column=0, sticky="w")
            ttk.Label(c, text=f"  {tip}", foreground="#888",
                      font=("Helvetica", 8)).grid(row=r+1, column=0, sticky="w")
            r += 2

        tf = ttk.Frame(c)
        tf.grid(row=r, column=0, sticky="ew", pady=(4, 0))
        self.temporal_var = tk.BooleanVar()
        ttk.Checkbutton(tf, text="Temporal sequence —",
                        variable=self.temporal_var,
                        command=self._on_temporal_toggle).pack(side="left")
        self.temporal_n_var = tk.IntVar(value=8)
        self._temporal_spin = ttk.Spinbox(tf, from_=2, to=64,
                                           textvariable=self.temporal_n_var,
                                           width=4, state="disabled")
        self._temporal_spin.pack(side="left", padx=4)
        ttk.Label(tf, text="keyframes per layer").pack(side="left")
        r += 1
        ttk.Label(c, text="  Generates a unique image per keyframe and cross-fades them",
                  foreground="#888", font=("Helvetica", 8)).grid(
            row=r, column=0, sticky="w")
        r += 1

        r = self._section_sep(c, r)
        self._adv_open = tk.BooleanVar(value=False)
        ttk.Checkbutton(c, text="▶  Advanced Options",
                        variable=self._adv_open,
                        command=self._toggle_advanced,
                        style="Toolbutton").grid(row=r, column=0, sticky="w")
        r += 1
        self._adv_frame = ttk.Frame(c)
        self._adv_frame.grid(row=r, column=0, sticky="ew")
        self._adv_frame.columnconfigure(0, weight=1)
        self._adv_frame.grid_remove()
        self._build_advanced(self._adv_frame)
        r += 1

        r = self._section_sep(c, r)

        run_row = ttk.Frame(c)
        run_row.grid(row=r, column=0, sticky="ew", pady=(4, 6))
        run_row.columnconfigure(0, weight=1)
        r += 1

        self.run_btn = ttk.Button(run_row, text="▶   Run VFX Pipeline",
                                   command=self._run, style="Run.TButton")
        self.run_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.stop_btn = ttk.Button(run_row, text="■  Stop",
                                    command=self._stop, state="disabled")
        self.stop_btn.grid(row=0, column=1)

        self.status_var = tk.StringVar(value="Ready")
        self._status_lbl = ttk.Label(c, textvariable=self.status_var,
                                      foreground="#888", font=("Helvetica", 9))
        self._status_lbl.grid(row=r, column=0, sticky="w")

    def _build_advanced(self, parent):
        r = 0

        ttk.Label(parent, text="Negative prompt:",
                  style="Header.TLabel").grid(row=r, column=0, columnspan=2,
                                              sticky="w", pady=(6, 2))
        r += 1
        self.negative_var = tk.StringVar()
        ttk.Entry(parent, textvariable=self.negative_var).grid(
            row=r, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        r += 1

        ttk.Label(parent, text="Reference image (colour guide):",
                  style="Header.TLabel").grid(row=r, column=0, columnspan=2,
                                              sticky="w", pady=(2, 2))
        r += 1
        ref_row = ttk.Frame(parent)
        ref_row.grid(row=r, column=0, columnspan=2, sticky="ew")
        ref_row.columnconfigure(0, weight=1)
        self.reference_var = tk.StringVar()
        ttk.Entry(ref_row, textvariable=self.reference_var,
                  state="readonly").grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(ref_row, text="Browse…",
                   command=self._browse_reference).grid(row=0, column=1)
        r += 1

        ttk.Label(parent, text="Layer parameter overrides:",
                  style="Header.TLabel").grid(row=r, column=0, columnspan=2,
                                              sticky="w", pady=(8, 2))
        r += 1

        self._override_vars: dict[str, tuple[tk.BooleanVar, tk.Variable]] = {}
        param_specs = [
            ("density", "Density", 0.0, 1.0, 0.05, tk.DoubleVar, 0.5),
            ("opacity", "Opacity", 0.0, 1.0, 0.05, tk.DoubleVar, 0.8),
            ("blur", "Blur radius", 0, 32, 1, tk.IntVar, 4),
            ("wind", "Wind direction (°)", 0, 360, 5, tk.IntVar, 90),
            ("falloff", "Height falloff", 0.0, 1.0, 0.05, tk.DoubleVar, 0.3),
        ]
        for key, label, mn, mx, step, VarCls, default in param_specs:
            en_var = tk.BooleanVar(value=False)
            val_var = VarCls(value=default)
            self._override_vars[key] = (en_var, val_var)

            pf = ttk.Frame(parent)
            pf.grid(row=r, column=0, columnspan=2, sticky="ew", pady=1)
            ttk.Checkbutton(pf, text=f"{label}:", variable=en_var, width=20).pack(side="left")
            ttk.Spinbox(pf, from_=mn, to=mx, increment=step, textvariable=val_var, width=7).pack(side="left")
            r += 1

        ttk.Label(parent, text="Preset:",
                  style="Header.TLabel").grid(row=r, column=0, columnspan=2, sticky="w", pady=(8, 2))
        r += 1
        preset_row = ttk.Frame(parent)
        preset_row.grid(row=r, column=0, columnspan=2, sticky="ew")
        preset_row.columnconfigure(0, weight=1)
        self.preset_name_var = tk.StringVar()
        ttk.Entry(preset_row, textvariable=self.preset_name_var,
                  width=16).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        btn_col = ttk.Frame(preset_row)
        btn_col.grid(row=0, column=1)
        ttk.Button(btn_col, text="Save",
                   command=lambda: self._set_preset_mode("save")).pack(side="left", padx=2)
        ttk.Button(btn_col, text="Load",
                   command=lambda: self._set_preset_mode("load")).pack(side="left")
        r += 1
        self._preset_mode: str | None = None
        self._preset_hint_var = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self._preset_hint_var,
                  foreground=self.ACCENT, font=("Helvetica", 8)).grid(
            row=r, column=0, columnspan=2, sticky="w")

        parent.columnconfigure(0, weight=1)

    def _build_log(self, parent):
        hdr = ttk.Frame(parent)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        hdr.columnconfigure(0, weight=1)
        ttk.Label(hdr, text="Pipeline Log",
                  style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Button(hdr, text="Clear",
                   command=self._clear_log).grid(row=0, column=1)

        self.log_text = scrolledtext.ScrolledText(
            parent,
            state="disabled",
            wrap="char",
            font=("Courier New", 9),
            bg=self.LOG_BG,
            fg=self.LOG_FG,
            selectbackground=self.LOG_SEL,
            insertbackground="white",
            relief="flat",
            borderwidth=0,
        )
        self.log_text.grid(row=1, column=0, sticky="nsew")
        self.log_text.tag_configure("cmd", foreground="#a8d8ea")
        self.log_text.tag_configure("ok", foreground="#84d68a")
        self.log_text.tag_configure("err", foreground="#ff6b6b")
        self.log_text.tag_configure("warn",foreground="#ffd166")
        self.log_text.tag_configure("info",foreground="#e0e0e0")

    def _section_label(self, parent, row, text):
        ttk.Label(parent, text=text, style="Header.TLabel").grid(
            row=row, column=0, sticky="w", pady=(4, 2))
        return row + 1

    def _section_sep(self, parent, row):
        ttk.Separator(parent, orient="horizontal").grid(
            row=row, column=0, sticky="ew", pady=8)
        return row + 1

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select input video",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.avi *.mkv *.webm *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.video_path_var.set(path)
        self._update_thumbnail(path)

    def _update_thumbnail(self, path):
        thumb = _extract_thumbnail(path)
        if thumb:
            self._thumb_ref = thumb 
            self._thumb_label.configure(image=thumb, text="", bg="#1a1a2e")
        else:
            fname = os.path.basename(path)
            self._thumb_label.configure(image="", text=f"\U0001f3ac  {fname}", fg="#a0a0c0", bg="#2a2a3e")
            self._thumb_ref = None
        self._thumb_label.bind("<Enter>",
                               lambda _e: self._thumb_label.configure(fg="#c0c8e0"))
        self._thumb_label.bind("<Leave>",
                               lambda _e: self._thumb_label.configure(fg="#a0a0c0"))

    def _browse_reference(self):
        path = filedialog.askopenfilename(
            title="Select reference image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.webp *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.reference_var.set(path)

    def _on_mode_change(self):
        mode = self.mode_var.get()
        if mode == "variations":
            self._var_frame.grid()
        else:
            self._var_frame.grid_remove()
        if mode == "multi":
            self._fx_frame.grid()
        else:
            self._fx_frame.grid_remove()

    def _on_temporal_toggle(self):
        state = "normal" if self.temporal_var.get() else "disabled"
        self._temporal_spin.configure(state=state)

    def _toggle_advanced(self):
        if self._adv_open.get():
            self._adv_frame.grid()
        else:
            self._adv_frame.grid_remove()

    def _set_preset_mode(self, mode: str):
        self._preset_mode = mode
        name = self.preset_name_var.get().strip()
        if name:
            self._preset_hint_var.set(f"Will {mode} preset '{name}' on next run")
        else:
            self._preset_hint_var.set(f"Enter a preset name above, then click {mode}")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _build_command(self) -> list | None:
        video = self.video_path_var.get().strip()
        prompt = self.prompt_text.get("1.0", "end").strip()

        if not video:
            messagebox.showerror("Missing input", "Please select an input video file.")
            return None
        if not os.path.exists(video):
            messagebox.showerror("File not found",
                                 f"Video file not found:\n{video}")
            return None
        if not prompt:
            messagebox.showerror("Missing input", "Please enter a creative prompt.")
            return None

        cmd = [sys.executable, "main.py", video, prompt]

        mode = self.mode_var.get()
        if mode == "variations":
            cmd += ["--variations", str(self.n_variations_var.get())]
        elif mode == "multi":
            effects = self.effects_var.get().strip()
            if not effects:
                messagebox.showerror("Missing input",
                                     "Enter effect types for multi-effect mode (e.g. fog,smoke).")
                return None
            cmd += ["--effects", effects]

        if self.depth_var.get():
            cmd.append("--depth")
        if self.compare_var.get():
            cmd.append("--compare")
        if self.exr_var.get():
            cmd.append("--exr")
        if self.temporal_var.get():
            cmd += ["--temporal-frames", str(self.temporal_n_var.get())]

        negative = self.negative_var.get().strip()
        if negative:
            cmd += ["--negative", negative]

        reference = self.reference_var.get().strip()
        if reference:
            cmd += ["--reference", reference]

        for key, (en_var, val_var) in self._override_vars.items():
            if en_var.get():
                cmd += ["--set", f"{key}={val_var.get()}"]

        preset_name = self.preset_name_var.get().strip()
        if preset_name:
            if self._preset_mode == "save":
                cmd += ["--save-preset", preset_name]
            elif self._preset_mode == "load":
                cmd += ["--load-preset", preset_name]

        return cmd

    def _run(self):
        cmd = self._build_command()
        if cmd is None:
            return

        self._clear_log()
        display_cmd = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        self._log(f"$ {display_cmd}\n\n", tag="cmd")

        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._set_status("Running…", color="#f0a500")

        thread = threading.Thread(target=self._run_thread, args=(cmd,), daemon=True)
        thread.start()

    def _run_thread(self, cmd: list):
        try:
            cwd = os.path.dirname(os.path.abspath(__file__))
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=cwd,
            )
            for line in self._process.stdout:
                self._log_line(line)
            self._process.wait()
            rc = self._process.returncode
            if rc == 0:
                self._log("\n✓ Pipeline finished successfully.\n", tag="ok")
                self.root.after(0, lambda: self._set_status("Done ✓", color="#4caf50"))
            else:
                self._log(f"\n✗ Process exited with code {rc}.\n", tag="err")
                self.root.after(0, lambda: self._set_status(f"Error (exit {rc})", color="#e53935"))
        except Exception as exc:
            self._log(f"\nFailed to start pipeline: {exc}\n", tag="err")
            self.root.after(0, lambda: self._set_status("Error", color="#e53935"))
        finally:
            self._process = None
            self.root.after(0, self._on_done)

    def _stop(self):
        if self._process:
            self._process.terminate()
            self._log("\n[Stopped by user]\n", tag="warn")
            self._set_status("Stopped", color="#888")

    def _on_done(self):
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

    def _log_line(self, line: str):
        """Pick a colour tag based on the line content."""
        l = line.lower()
        if any(k in l for k in ("error", "traceback", "✗", "failed")):
            tag = "err"
        elif any(k in l for k in ("warning", "warn", "skipping")):
            tag = "warn"
        elif any(k in l for k in ("done →", "saved →", "✓", "complete", "checkpoint")):
            tag = "ok"
        else:
            tag = "info"
        self._log(line, tag=tag)

    def _log(self, text: str, tag: str = "info"):
        def _append():
            self.log_text.configure(state="normal")
            self.log_text.insert("end", text, tag)
            self.log_text.see("end")
            self.log_text.configure(state="disabled")
        self.root.after(0, _append)

    def _set_status(self, text: str, color: str = "#888"):
        self.status_var.set(text)
        self._status_lbl.configure(foreground=color)

def main():
    root = tk.Tk()
    app = VFXAssistantApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
