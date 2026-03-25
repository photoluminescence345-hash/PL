from __future__ import annotations

__version__ = "0.1.0"
import os
import math
from datetime import datetime
from typing import List, Optional

import numpy as np
from PIL import Image as PILImage, ImageDraw, ImageFilter

from kivy.app import App
from kivy.core.image import Image as CoreImage
from kivy.core.text import LabelBase
from kivy.graphics import Color, Ellipse, Line, Rectangle
from kivy.graphics.texture import Texture
from kivy.properties import ObjectProperty, StringProperty
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.scatter import Scatter
from kivy.uix.textinput import TextInput

# Optional Android runtime permissions.
try:
    from android.permissions import Permission, request_permissions  # type: ignore
except Exception:  # pragma: no cover
    Permission = None
    request_permissions = None

BOXES_X = 10
BOXES_Y = 10
SMALL_BOX_MM = 1.0
DEFAULT_CALIBRATION_SETS = 3
SNAP_RADIUS = 20


def request_android_permissions() -> None:
    if request_permissions is None or Permission is None:
        return
    try:
        request_permissions([
            Permission.READ_EXTERNAL_STORAGE,
            Permission.WRITE_EXTERNAL_STORAGE,
        ])
    except Exception:
        pass


# -----------------------------------------------------------------------------
# Geometry + image helpers
# -----------------------------------------------------------------------------
def calibration_factor_mm2_per_px2(p1, p2, p3,
                                   boxes_x=BOXES_X,
                                   boxes_y=BOXES_Y,
                                   small_box_mm=SMALL_BOX_MM):
    v1 = np.array(p2, dtype=float) - np.array(p1, dtype=float)
    v2 = np.array(p3, dtype=float) - np.array(p1, dtype=float)
    pixel_parallelogram_area = abs(np.linalg.det(np.column_stack([v1, v2])))
    if pixel_parallelogram_area <= 0:
        raise ValueError("Calibration points are degenerate or nearly collinear.")
    real_area_mm2 = (boxes_x * small_box_mm) * (boxes_y * small_box_mm)
    return real_area_mm2 / pixel_parallelogram_area


def polygon_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def smooth_1d(arr: np.ndarray) -> np.ndarray:
    kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    kernel /= kernel.sum()
    return np.convolve(arr, kernel, mode="same")


def snap_to_graph_intersection(image_rgb: np.ndarray, point, radius=20):
    h, w = image_rgb.shape[:2]
    x, y = int(round(point[0])), int(round(point[1]))

    x0 = max(0, x - radius)
    x1 = min(w, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(h, y + radius + 1)

    patch = image_rgb[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0:
        return np.array(point, dtype=float)

    score = patch[:, :, 1] - 0.5 * patch[:, :, 0] - 0.5 * patch[:, :, 2]
    score = np.maximum(score, 0)
    if np.max(score) <= 0:
        return np.array(point, dtype=float)

    row_profile = smooth_1d(score.mean(axis=1))
    col_profile = smooth_1d(score.mean(axis=0))

    ry = int(np.argmax(row_profile))
    cx = int(np.argmax(col_profile))
    return np.array([x0 + cx, y0 + ry], dtype=float)


def mask_from_polygon(width: int, height: int, points: np.ndarray) -> np.ndarray:
    img = PILImage.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    draw.polygon([tuple(map(float, p)) for p in points], fill=255)
    return np.array(img, dtype=np.uint8)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = radius * 2 + 1
    img = PILImage.fromarray(mask, mode="L")
    out = img.filter(ImageFilter.MaxFilter(size=size))
    return np.array(out, dtype=np.uint8)


def erode_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = radius * 2 + 1
    img = PILImage.fromarray(mask, mode="L")
    out = img.filter(ImageFilter.MinFilter(size=size))
    return np.array(out, dtype=np.uint8)


def build_green_mask(image_rgb: np.ndarray) -> np.ndarray:
    r = image_rgb[:, :, 0].astype(np.float32)
    g = image_rgb[:, :, 1].astype(np.float32)
    b = image_rgb[:, :, 2].astype(np.float32)
    green_score = g - 0.55 * r - 0.55 * b
    green = (green_score > 10) & (g > 60)
    return (green.astype(np.uint8) * 255)


def keep_best_component(mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    best_pixels = []
    best_score = -1

    coords = np.argwhere(mask > 0)
    for y, x in coords:
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]
        visited[y, x] = 1
        pixels = []
        area = 0
        overlap = 0
        while stack:
            cy, cx = stack.pop()
            pixels.append((cy, cx))
            area += 1
            if seed_mask[cy, cx] > 0:
                overlap += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx] > 0:
                    visited[ny, nx] = 1
                    stack.append((ny, nx))
        score = overlap * 100000 + area
        if score > best_score:
            best_score = score
            best_pixels = pixels

    out = np.zeros_like(mask)
    for y, x in best_pixels:
        out[y, x] = 255
    return out


def refine_film_mask(image_rgb: np.ndarray, polygon_pts: np.ndarray) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    rough = mask_from_polygon(w, h, polygon_pts)
    area0 = max(1, int(np.count_nonzero(rough)))
    radius = max(2, int(0.02 * math.sqrt(area0)))

    sure_fg = erode_mask(rough, radius)
    near_fg = dilate_mask(rough, radius)
    search = dilate_mask(rough, radius * 2)
    ring_out = np.clip(near_fg.astype(int) - rough.astype(int), 0, 255).astype(np.uint8)
    green = build_green_mask(image_rgb)

    fg_samples = image_rgb[(sure_fg > 0) & (green == 0)]
    if len(fg_samples) < 20:
        fg_samples = image_rgb[rough > 0]

    bg_samples = image_rgb[((ring_out > 0) | (green > 0)) & (sure_fg == 0)]
    if len(bg_samples) < 20:
        bg_samples = image_rgb[rough == 0]

    fg_mean = fg_samples.mean(axis=0)
    fg_std = np.maximum(fg_samples.std(axis=0), 8.0)
    bg_mean = bg_samples.mean(axis=0)
    bg_std = np.maximum(bg_samples.std(axis=0), 8.0)

    rgb = image_rgb.astype(np.float32)
    fg_dist = np.sum(((rgb - fg_mean) / fg_std) ** 2, axis=2)
    bg_dist = np.sum(((rgb - bg_mean) / bg_std) ** 2, axis=2)

    candidate = (search > 0)
    film = candidate & ((fg_dist <= bg_dist * 1.08) | (sure_fg > 0))
    film &= ~((green > 0) & (sure_fg == 0) & (bg_dist < fg_dist))
    film = film.astype(np.uint8) * 255

    film = dilate_mask(erode_mask(film, 1), 1)
    film = keep_best_component(film, sure_fg)

    if np.count_nonzero(film) == 0:
        return rough
    return film


def rgba_texture_from_mask(mask: np.ndarray, color=(0, 180, 255, 90)) -> Texture:
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = color[0]
    rgba[:, :, 1] = color[1]
    rgba[:, :, 2] = color[2]
    rgba[:, :, 3] = np.where(mask > 0, color[3], 0).astype(np.uint8)
    rgba = np.flipud(rgba)
    tex = Texture.create(size=(w, h), colorfmt="rgba")
    tex.blit_buffer(rgba.tobytes(), colorfmt="rgba", bufferfmt="ubyte")
    tex.flip_vertical()
    return tex


def save_annotated_image(app, out_png: str, out_txt: str) -> None:
    pil = PILImage.open(app.image_path).convert("RGBA")
    overlay = PILImage.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Calibration
    for idx, triplet in enumerate(app.calibration_triplets(), start=1):
        p0, p1, p2 = [tuple(map(float, p)) for p in triplet]
        draw.line([p0, p1], fill=(255, 255, 0, 255), width=4)
        draw.line([p0, p2], fill=(255, 0, 255, 255), width=4)
        for p in (p0, p1, p2):
            x, y = p
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(0, 255, 255, 255))

    if len(app.polygon_points) >= 3:
        draw.line([tuple(map(float, p)) for p in app.polygon_points] + [tuple(map(float, app.polygon_points[0]))],
                  fill=(255, 100, 0, 255), width=4)

    if app.refined_mask is not None:
        mask_img = PILImage.fromarray(app.refined_mask, mode="L")
        blue = PILImage.new("RGBA", pil.size, (0, 180, 255, 85))
        overlay = PILImage.composite(blue, overlay, mask_img)

    combined = PILImage.alpha_composite(pil, overlay)

    # Text panel
    text_lines = [
        f"Area: {app.area_mm2:.3f} mm^2",
        f"Area: {app.area_cm2:.5f} cm^2",
    ]
    if app.mass_g is not None:
        text_lines.append(f"Mass: {app.mass_g:.8f} g")
        text_lines.append(f"Mass: {app.mass_ug:.3f} ug")
        text_lines.append(f"Areal thickness: {app.areal_density_ug_cm2:.3f} ug/cm^2")
    panel_h = 30 + 28 * len(text_lines)
    panel = PILImage.new("RGBA", (combined.size[0], panel_h), (255, 255, 255, 235))
    pdraw = ImageDraw.Draw(panel)
    y = 8
    for line in text_lines:
        pdraw.text((10, y), line, fill=(0, 0, 0, 255))
        y += 24

    final = PILImage.new("RGBA", (combined.size[0], combined.size[1] + panel_h), (255, 255, 255, 255))
    final.paste(combined, (0, 0))
    final.paste(panel, (0, combined.size[1]))
    final.save(out_png)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Thin Film Area Measurement Report\n")
        f.write("=" * 60 + "\n")
        f.write(f"Date/Time: {datetime.now()}\n")
        f.write(f"Image: {app.image_path}\n")
        f.write(f"Calibration sets: {app.calibration_sets}\n")
        for i, fac in enumerate(app.calibration_factors, start=1):
            f.write(f"Calibration factor {i}: {fac:.8f} mm^2/pixel^2\n")
        if app.mm2_per_px2 is not None:
            f.write(f"Final calibration: {app.mm2_per_px2:.8f} mm^2/pixel^2\n")
        f.write(f"Area: {app.area_mm2:.3f} mm^2\n")
        f.write(f"Area: {app.area_cm2:.5f} cm^2\n")
        if app.mass_g is not None:
            f.write(f"Mass: {app.mass_g:.8f} g\n")
            f.write(f"Mass: {app.mass_ug:.3f} ug\n")
            f.write(f"Areal thickness: {app.areal_density_ug_cm2:.3f} ug/cm^2\n")


# -----------------------------------------------------------------------------
# Kivy UI widgets
# -----------------------------------------------------------------------------
class ImageScatter(Scatter):
    app_ref = ObjectProperty(allownone=True)
    base_texture = ObjectProperty(allownone=True)
    overlay_texture = ObjectProperty(allownone=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.do_rotation = False
        self.do_scale = True
        self.do_translation = True
        self.auto_bring_to_front = False
        self.size_hint = (None, None)
        self.size = (100, 100)
        self.redraw()

    def load_image(self, path: str):
        img = CoreImage(path)
        self.base_texture = img.texture
        self.size = self.base_texture.size
        parent = self.parent
        if parent is not None:
            self.center = parent.center
        self.scale = 1.0
        self.redraw()

    def set_overlay_mask(self, mask: Optional[np.ndarray]):
        self.overlay_texture = rgba_texture_from_mask(mask) if mask is not None else None
        self.redraw()

    def image_point_to_widget(self, p):
        if self.base_texture is None:
            return 0, 0
        w, h = self.base_texture.size
        return float(p[0]), float(h - p[1])

    def widget_to_image_point(self, xw, yw):
        if self.base_texture is None:
            return None
        w, h = self.base_texture.size
        if 0 <= xw <= w and 0 <= yw <= h:
            return np.array([float(xw), float(h - yw)], dtype=float)
        return None

    def redraw(self, *args):
        self.canvas.clear()
        with self.canvas:
            if self.base_texture is not None:
                Rectangle(texture=self.base_texture, pos=self.pos, size=self.size)
                if self.overlay_texture is not None:
                    Rectangle(texture=self.overlay_texture, pos=self.pos, size=self.size)

        with self.canvas.after:
            app = self.app_ref
            if app is None or self.base_texture is None:
                return

            # calibration points and lines
            Color(1.0, 1.0, 0.0, 1.0)
            for idx, triplet in enumerate(app.calibration_triplets(), start=1):
                p0, p1, p2 = [self.image_point_to_widget(p) for p in triplet]
                Line(points=[self.x + p0[0], self.y + p0[1], self.x + p1[0], self.y + p1[1]], width=1.2)
                Color(1.0, 0.0, 1.0, 1.0)
                Line(points=[self.x + p0[0], self.y + p0[1], self.x + p2[0], self.y + p2[1]], width=1.2)
                for p in (p0, p1, p2):
                    Color(0.0, 1.0, 1.0, 1.0)
                    Ellipse(pos=(self.x + p[0] - 4, self.y + p[1] - 4), size=(8, 8))

            # polygon
            if len(app.polygon_points) >= 1:
                Color(1.0, 0.4, 0.0, 1.0)
                pts = []
                for p in app.polygon_points:
                    pw = self.image_point_to_widget(p)
                    pts.extend([self.x + pw[0], self.y + pw[1]])
                    Ellipse(pos=(self.x + pw[0] - 3, self.y + pw[1] - 3), size=(6, 6))
                if len(pts) >= 4:
                    Line(points=pts, width=1.3)
                if len(app.polygon_points) >= 3:
                    first = self.image_point_to_widget(app.polygon_points[0])
                    last = self.image_point_to_widget(app.polygon_points[-1])
                    Line(points=[self.x + last[0], self.y + last[1], self.x + first[0], self.y + first[1]], width=1.0)

    def on_touch_down(self, touch):
        if self.base_texture is None:
            return super().on_touch_down(touch)

        if self.collide_point(*touch.pos) and touch.is_double_tap and self.app_ref is not None:
            local = self.to_local(*touch.pos)
            img_pt = self.widget_to_image_point(local[0], local[1])
            if img_pt is not None:
                if self.app_ref.mode in ("calibration", "polygon"):
                    self.app_ref.handle_image_point(img_pt)
                    return True
        return super().on_touch_down(touch)

    def on_transform_with_touch(self, touch):
        out = super().on_transform_with_touch(touch)
        self.redraw()
        return out


class ControlBar(BoxLayout):
    pass


class RootWidget(BoxLayout):
    status_text = StringProperty("Load an image to begin.")


class ThinFilmApp(App):
    def build(self):
        request_android_permissions()
        self.title = "Thin Film Area"

        self.image_path: Optional[str] = None
        self.image_rgb: Optional[np.ndarray] = None
        self.image_pil: Optional[PILImage.Image] = None
        self.calibration_sets = DEFAULT_CALIBRATION_SETS
        self.calibration_points: List[np.ndarray] = []
        self.calibration_factors: List[float] = []
        self.polygon_points: List[np.ndarray] = []
        self.refined_mask: Optional[np.ndarray] = None
        self.mm2_per_px2: Optional[float] = None
        self.mass_g: Optional[float] = None
        self.mass_ug: Optional[float] = None
        self.area_mm2: float = 0.0
        self.area_cm2: float = 0.0
        self.areal_density_ug_cm2: Optional[float] = None
        self.mode = "navigate"

        root = RootWidget(orientation="vertical")

        toolbar = BoxLayout(size_hint_y=None, height="52dp", spacing=4, padding=4)
        btns = [
            ("Load", self.open_file_popup),
            ("Cal Sets", self.ask_calibration_sets),
            ("Calibration", self.start_calibration_mode),
            ("Polygon", self.start_polygon_mode),
            ("Undo", self.undo_last),
            ("Reset", self.reset_current_mode),
            ("Refine", self.refine_polygon),
            ("Mass", self.ask_mass),
            ("Measure", self.measure_all),
            ("Save", self.save_outputs),
        ]
        for text, cb in btns:
            b = Button(text=text, on_release=cb)
            toolbar.add_widget(b)

        root.add_widget(toolbar)

        self.viewport_host = BoxLayout()
        self.image_scatter = ImageScatter(app_ref=self)
        self.viewport_host.add_widget(self.image_scatter)
        root.add_widget(self.viewport_host)

        self.status = Label(text=self._status_message(), size_hint_y=None, height="72dp")
        root.add_widget(self.status)
        return root

    # -------------------- state helpers --------------------
    def calibration_triplets(self):
        pts = self.calibration_points
        return [pts[i:i + 3] for i in range(0, len(pts), 3) if len(pts[i:i + 3]) == 3]

    def total_calibration_points_needed(self):
        return 3 * self.calibration_sets

    def _status_message(self):
        lines = [
            f"Mode: {self.mode}",
            f"Calibration points: {len(self.calibration_points)}/{self.total_calibration_points_needed()} | Polygon points: {len(self.polygon_points)}",
            "Pan/zoom with gestures. Double-tap to add a point in Calibration or Polygon mode.",
        ]
        if self.mm2_per_px2 is not None:
            lines.append(f"Scale: {self.mm2_per_px2:.8f} mm²/pixel²")
        if self.area_cm2 > 0:
            lines.append(f"Area: {self.area_mm2:.3f} mm² = {self.area_cm2:.5f} cm²")
        if self.areal_density_ug_cm2 is not None:
            lines.append(f"Areal thickness: {self.areal_density_ug_cm2:.3f} µg/cm²")
        return "\n".join(lines)

    def update_status(self, extra: Optional[str] = None):
        txt = self._status_message()
        if extra:
            txt += "\n" + extra
        self.status.text = txt
        self.image_scatter.redraw()

    def clear_measurements(self):
        self.refined_mask = None
        self.area_mm2 = 0.0
        self.area_cm2 = 0.0
        self.areal_density_ug_cm2 = None
        self.image_scatter.set_overlay_mask(None)

    # -------------------- popups --------------------
    def open_file_popup(self, *_):
        chooser = FileChooserListView(path="/", filters=["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"])
        box = BoxLayout(orientation="vertical")
        box.add_widget(chooser)
        buttons = BoxLayout(size_hint_y=None, height="48dp")
        popup = Popup(title="Select image", content=box, size_hint=(0.95, 0.95))

        def do_open(*_args):
            if chooser.selection:
                popup.dismiss()
                self.load_image(chooser.selection[0])

        buttons.add_widget(Button(text="Cancel", on_release=lambda *_: popup.dismiss()))
        buttons.add_widget(Button(text="Open", on_release=do_open))
        box.add_widget(buttons)
        popup.open()

    def ask_calibration_sets(self, *_):
        self._ask_text_popup(
            title="Calibration Sets",
            hint="Enter number of calibration sets",
            initial=str(self.calibration_sets),
            on_ok=self._set_calibration_sets,
        )

    def _set_calibration_sets(self, text: str):
        try:
            n = int(text)
            if n < 1:
                raise ValueError
            self.calibration_sets = n
            self.calibration_points = []
            self.calibration_factors = []
            self.mm2_per_px2 = None
            self.update_status("Calibration count updated.")
        except Exception:
            self.show_message("Invalid input", "Enter a whole number >= 1.")

    def ask_mass(self, *_):
        self._ask_text_popup(
            title="Film Mass",
            hint="Enter mass in grams",
            initial="",
            on_ok=self._set_mass,
        )

    def _set_mass(self, text: str):
        try:
            val = float(text)
            if val < 0:
                raise ValueError
            self.mass_g = val
            self.mass_ug = val * 1e6
            self.update_status("Mass recorded.")
        except Exception:
            self.show_message("Invalid mass", "Enter a non-negative numeric value in grams.")

    def _ask_text_popup(self, title: str, hint: str, initial: str, on_ok):
        box = BoxLayout(orientation="vertical", spacing=6, padding=8)
        ti = TextInput(text=initial, multiline=False, hint_text=hint)
        box.add_widget(ti)
        buttons = BoxLayout(size_hint_y=None, height="48dp")
        popup = Popup(title=title, content=box, size_hint=(0.85, 0.35))
        buttons.add_widget(Button(text="Cancel", on_release=lambda *_: popup.dismiss()))

        def ok(*_args):
            popup.dismiss()
            on_ok(ti.text.strip())

        buttons.add_widget(Button(text="OK", on_release=ok))
        box.add_widget(buttons)
        popup.open()

    def show_message(self, title: str, message: str):
        box = BoxLayout(orientation="vertical", padding=10, spacing=8)
        box.add_widget(Label(text=message))
        btn = Button(text="OK", size_hint_y=None, height="48dp")
        popup = Popup(title=title, content=box, size_hint=(0.8, 0.35))
        btn.bind(on_release=lambda *_: popup.dismiss())
        box.add_widget(btn)
        popup.open()

    # -------------------- workflow actions --------------------
    def load_image(self, path: str):
        try:
            pil = PILImage.open(path).convert("RGB")
        except Exception as exc:
            self.show_message("Load failed", str(exc))
            return
        self.image_path = path
        self.image_pil = pil
        self.image_rgb = np.array(pil, dtype=np.uint8)
        self.image_scatter.load_image(path)
        self.calibration_points = []
        self.calibration_factors = []
        self.polygon_points = []
        self.mm2_per_px2 = None
        self.mass_g = None
        self.mass_ug = None
        self.clear_measurements()
        self.mode = "navigate"
        self.update_status(f"Loaded: {os.path.basename(path)}")

    def start_calibration_mode(self, *_):
        if self.image_rgb is None:
            self.show_message("No image", "Load an image first.")
            return
        self.mode = "calibration"
        self.update_status(
            f"Calibration mode: double-tap points in order O, R, D for each set. Need {self.total_calibration_points_needed()} total points."
        )

    def start_polygon_mode(self, *_):
        if self.image_rgb is None:
            self.show_message("No image", "Load an image first.")
            return
        self.mode = "polygon"
        self.update_status("Polygon mode: double-tap around the film boundary.")

    def handle_image_point(self, img_pt: np.ndarray):
        if self.image_rgb is None:
            return
        self.clear_measurements()
        if self.mode == "calibration":
            snapped = snap_to_graph_intersection(self.image_rgb, img_pt, SNAP_RADIUS)
            self.calibration_points.append(snapped)
            if len(self.calibration_points) == self.total_calibration_points_needed():
                self.compute_calibration()
                self.mode = "navigate"
            self.update_status("Calibration point added.")
        elif self.mode == "polygon":
            self.polygon_points.append(img_pt)
            self.update_status("Polygon point added.")

    def compute_calibration(self):
        self.calibration_factors = []
        try:
            for triplet in self.calibration_triplets():
                fac = calibration_factor_mm2_per_px2(triplet[0], triplet[1], triplet[2])
                self.calibration_factors.append(float(fac))
            self.mm2_per_px2 = float(np.median(self.calibration_factors))
            spread = float(np.std(self.calibration_factors, ddof=1)) if len(self.calibration_factors) > 1 else 0.0
            self.show_message(
                "Calibration complete",
                f"Median scale: {self.mm2_per_px2:.8f} mm²/pixel²\nSpread: {spread:.8f}"
            )
        except Exception as exc:
            self.mm2_per_px2 = None
            self.show_message("Calibration failed", str(exc))

    def undo_last(self, *_):
        if self.mode == "calibration" and self.calibration_points:
            self.calibration_points.pop()
            self.calibration_factors = []
            self.mm2_per_px2 = None
            self.update_status("Removed last calibration point.")
        elif self.mode == "polygon" and self.polygon_points:
            self.polygon_points.pop()
            self.clear_measurements()
            self.update_status("Removed last polygon point.")
        else:
            self.update_status("Nothing to undo in current mode.")

    def reset_current_mode(self, *_):
        if self.mode == "calibration":
            self.calibration_points = []
            self.calibration_factors = []
            self.mm2_per_px2 = None
            self.update_status("Calibration points cleared.")
        elif self.mode == "polygon":
            self.polygon_points = []
            self.clear_measurements()
            self.update_status("Polygon cleared.")
        else:
            self.update_status("Switch to Calibration or Polygon mode to reset points.")

    def refine_polygon(self, *_):
        if self.image_rgb is None or len(self.polygon_points) < 3:
            self.show_message("Need polygon", "Draw a rough polygon first.")
            return
        rough = np.array(self.polygon_points, dtype=float)
        self.refined_mask = refine_film_mask(self.image_rgb, rough)
        self.image_scatter.set_overlay_mask(self.refined_mask)
        area_px = float(np.count_nonzero(self.refined_mask))
        self.update_status(f"Refinement complete. Refined mask area = {area_px:.1f} pixels.")

    def measure_all(self, *_):
        if self.image_rgb is None:
            self.show_message("No image", "Load an image first.")
            return
        if self.mm2_per_px2 is None:
            self.show_message("Need calibration", "Complete calibration first.")
            return
        if self.mass_g is None:
            self.show_message("Need mass", "Enter film mass first.")
            return

        if self.refined_mask is not None:
            area_px2 = float(np.count_nonzero(self.refined_mask))
        elif len(self.polygon_points) >= 3:
            area_px2 = polygon_area(np.array(self.polygon_points, dtype=float))
        else:
            self.show_message("Need film boundary", "Draw polygon or refine boundary first.")
            return

        self.area_mm2 = area_px2 * self.mm2_per_px2
        self.area_cm2 = self.area_mm2 / 100.0
        if self.area_cm2 <= 0:
            self.show_message("Invalid area", "Computed area is zero or invalid.")
            return

        self.mass_ug = self.mass_g * 1e6
        self.areal_density_ug_cm2 = self.mass_ug / self.area_cm2
        self.mode = "navigate"
        self.update_status("Measurement complete.")
        self.show_message(
            "Result",
            f"Area = {self.area_mm2:.3f} mm²\n"
            f"Area = {self.area_cm2:.5f} cm²\n"
            f"Mass = {self.mass_g:.8f} g = {self.mass_ug:.3f} µg\n"
            f"Areal thickness = {self.areal_density_ug_cm2:.3f} µg/cm²"
        )

    def save_outputs(self, *_):
        if self.image_path is None:
            self.show_message("No image", "Load and measure an image first.")
            return
        out_dir = self.user_data_dir
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_png = os.path.join(out_dir, f"thinfilm_result_{stamp}.png")
        out_txt = os.path.join(out_dir, f"thinfilm_report_{stamp}.txt")
        try:
            save_annotated_image(self, out_png, out_txt)
        except Exception as exc:
            self.show_message("Save failed", str(exc))
            return
        self.show_message("Saved", f"Saved image and report to:\n{out_dir}")


if __name__ == "__main__":
    ThinFilmApp().run()
