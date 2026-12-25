import ctypes
import threading
import tkinter as tk


def get_primary_screen_size() -> tuple[int, int]:
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def get_default_roi() -> dict[str, int]:
    """
    Size the action box so that with a ~65px (~1.3 cell) outer recognition
    margin, the outer capture box fits cleanly between the top HUD and bottom UI.
    """
    sw, sh = get_primary_screen_size()
    left = int(sw * 0.055)
    top = int(sh * 0.125)
    width = int(sw * 0.91)
    height = int(sh * 0.76)
    return {"left": left, "top": top, "width": width, "height": height}


def expand_roi(roi: dict[str, int], margin: int = 65) -> dict[str, int]:
    """Return a larger capture ROI around the action ROI for border context."""
    sw, sh = get_primary_screen_size()
    left = max(0, roi["left"] - margin)
    top = max(0, roi["top"] - margin)
    right = min(sw, roi["left"] + roi["width"] + margin)
    bottom = min(sh, roi["top"] + roi["height"] + margin)
    return {"left": left, "top": top, "width": right - left, "height": bottom - top}


class ROIOverlay:
    """
    Transparent, always-on-top, click-through dual-frame overlay:
    - Outer dashed cyan frame: recognition capture area (drawn just outside capture_roi)
    - Inner solid green frame: actual click/action area (pure #00FF00, ignored by vision)
    """

    def __init__(
        self,
        action_roi: dict[str, int],
        capture_roi: dict[str, int],
        action_color: str = "#00FF00",
        capture_color: str = "#00E5FF",
        thickness: int = 2,
    ):
        self.action_roi = action_roi
        self.capture_roi = capture_roi
        self.action_color = action_color
        self.capture_color = capture_color
        self.thickness = thickness
        self._visible = True
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None
        self._label_id: int | None = None
        self._base_text = "藍虛線: 辨識區 | 綠實線: 操作區 (F5 隱藏/顯示)"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        root = tk.Tk()
        self._root = root
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        bg_key = "#010101"
        root.config(bg=bg_key)
        root.attributes("-transparentcolor", bg_key)

        pad_x = self.thickness + 3
        pad_top = 24
        pad_bot = self.thickness + 3

        ox = max(0, self.capture_roi["left"] - pad_x)
        oy = max(0, self.capture_roi["top"] - pad_top)
        w = self.capture_roi["width"] + pad_x * 2
        h = self.capture_roi["height"] + pad_top + pad_bot
        root.geometry(f"{w}x{h}+{ox}+{oy}")

        canvas = tk.Canvas(root, width=w, height=h, bg=bg_key, highlightthickness=0)
        self._canvas = canvas
        canvas.pack(fill="both", expand=True)
        t = self.thickness

        # Outer frame (recognition area, drawn outside capture_roi)
        canvas.create_rectangle(
            t // 2,
            pad_top - t // 2,
            w - (t + 1) // 2,
            h - (t + 1) // 2,
            outline=self.capture_color,
            width=t,
            dash=(8, 5),
        )

        # Inner frame (action area)
        ax1 = self.action_roi["left"] - ox
        ay1 = self.action_roi["top"] - oy
        ax2 = ax1 + self.action_roi["width"]
        ay2 = ay1 + self.action_roi["height"]
        canvas.create_rectangle(
            ax1,
            ay1,
            ax2,
            ay2,
            outline=self.action_color,
            width=t,
        )

        self._label_id = canvas.create_text(
            pad_x,
            2,
            anchor="nw",
            text=self._base_text,
            fill=self.capture_color,
            font=("Microsoft JhengHei UI", 10, "bold"),
        )

        # Make window click-through on Windows (WS_EX_LAYERED | WS_EX_TRANSPARENT)
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        if hwnd == 0:
            hwnd = root.winfo_id()
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)

        root.mainloop()

    def toggle(self):
        if self._root is None:
            return
        self._visible = not self._visible
        if self._visible:
            self._root.after(0, self._root.deiconify)
        else:
            self._root.after(0, self._root.withdraw)

    def set_mode_label(self, mode_label: str):
        if self._root is None or self._canvas is None or self._label_id is None:
            return
        text = f"{self._base_text} | F4方向: {mode_label} (F3 切換)"
        self._root.after(0, lambda: self._canvas.itemconfigure(self._label_id, text=text))
