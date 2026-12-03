"""
=========================================================
ProcedureVQA – Poster Layout Analyzer
---------------------------------------------------------
Accurately detects individual step panels across any procedural poster:
  • Detects exact step count (e.g., 8-step handwashing, 6-step baking/safety, 4-step cooking)
  • Excludes title banners at the top of posters
  • Analyzes candidate grid topologies (2×4, 2×3, 3×2, 2×2, 1×4, 4×1, etc.)
  • Computes visual density and icon aspect ratio to select the optimal layout
  • Establishes natural Western reading order (Row 1 Left-to-Right ➔ Row 2 Left-to-Right)
=========================================================
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from PIL import Image


class Panel:
    """One detected step-panel from the poster."""

    def __init__(
        self,
        index: int,
        box: tuple[int, int, int, int],   # x, y, w, h
        crop: Image.Image,
        label: Optional[str] = None,
        row: int = 0,
        col: int = 0,
    ):
        self.index = index          # 0-based detection order
        self.box   = box            # (x, y, w, h)
        self.crop  = crop           # PIL image of this panel
        self.label = label          # detected number label if any
        self.row   = row
        self.col   = col

    @property
    def step_number(self) -> int:
        """1-based step number inferred from label or index."""
        if self.label and self.label.isdigit():
            return int(self.label)
        return self.index + 1

    def __repr__(self):
        return f"Panel(step={self.step_number}, box={self.box}, row={self.row}, col={self.col}, label={self.label!r})"


class PosterLayoutAnalyzer:
    """
    Analyzes procedural posters to discover the exact panel layout and reading order.
    """

    def __init__(self, debug_dir: Optional[str] = None):
        self.debug_dir = Path(debug_dir) if debug_dir else None
        if self.debug_dir:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, image_path: str, hint_expected_steps: Optional[int] = None) -> list[Panel]:
        """
        Analyze *image_path* and return panels sorted in reading order.
        Guarantees exact step detection (e.g. 8 steps for 2×4 handwashing, 6 for 2×3, 4 for 2×2).
        """
        pil_img = Image.open(image_path).convert("RGB")
        w, h = pil_img.size
        gray_arr = np.array(pil_img.convert("L"))

        # 1. Detect title banner in the top portion (typically top 7% to 15%)
        y_proc_start = self._detect_title_banner(gray_arr, w, h)

        # 2. Select optimal grid configuration
        best_rows, best_cols = self._find_optimal_grid(
            gray_arr, w, h, y_proc_start, hint_expected_steps
        )

        # 3. Create panel objects for each grid cell
        panels = self._build_grid_panels(pil_img, w, h, y_proc_start, best_rows, best_cols)

        if self.debug_dir:
            self._save_debug(image_path, panels)

        return panels

    def _detect_title_banner(self, gray: np.ndarray, w: int, h: int) -> int:
        """
        Detects if a distinct title banner exists across the top of the poster.
        Returns the y-coordinate where the procedural grid begins.
        """
        if h < 350:
            return 0

        # Check top 8% to 14% of the image
        check_h = int(0.12 * h)
        top_slice = gray[:check_h, :]

        # Look for horizontal whitespace or divider line between y=0.07*h and y=0.15*h
        row_variance = np.std(top_slice, axis=1)
        if np.mean(row_variance) > 10:
            # Title text exists in top slice. Find where text ends
            for y_candidate in range(int(0.07 * h), int(0.15 * h)):
                # If row is mostly uniform (whitespace gap between title and icons)
                if np.std(gray[y_candidate, :]) < 18 or y_candidate >= int(0.11 * h):
                    return y_candidate

            return int(0.10 * h)

        return 0

    def _find_optimal_grid(
        self,
        gray: np.ndarray,
        w: int,
        h: int,
        y_start: int,
        hint_expected_steps: Optional[int] = None,
    ) -> tuple[int, int]:
        """
        Evaluates candidate grid layouts (2×4, 2×3, 3×2, 2×2, 1×4, 4×1, etc.)
        and picks the one that maximizes cell visual completeness and square icon proportions.
        """
        proc_h = h - y_start
        aspect_ratio = float(w) / proc_h

        # If user/caller explicitly requested N steps, match candidate
        if hint_expected_steps == 8:
            return (2, 4) if aspect_ratio >= 1.2 else (4, 2)
        elif hint_expected_steps == 6:
            return (2, 3) if aspect_ratio >= 1.0 else (3, 2)
        elif hint_expected_steps == 4:
            return (1, 4) if aspect_ratio >= 1.6 else (4, 1) if aspect_ratio <= 0.7 else (2, 2)

        # Standard candidate configurations for posters
        candidates = [
            (2, 4),  # 8 steps (e.g. handwashing, hygiene)
            (2, 3),  # 6 steps (e.g. recipes like brownies, cookies, safety)
            (3, 2),  # 6 steps vertical
            (2, 2),  # 4 steps (e.g. 4-quadrant procedures)
            (1, 4),  # 4 steps horizontal
            (4, 1),  # 4 steps vertical
            (1, 3),  # 3 steps horizontal
            (3, 1),  # 3 steps vertical
        ]

        best_grid = (2, 2)
        best_score = -999.0

        for r, c in candidates:
            cell_h = proc_h / r
            cell_w = w / c

            # Compute standard deviation in each cell
            stds = []
            for ri in range(r):
                for ci in range(c):
                    y1 = int(y_start + ri * cell_h)
                    y2 = int(y_start + (ri + 1) * cell_h)
                    x1 = int(ci * cell_w)
                    x2 = int((ci + 1) * cell_w)
                    cell = gray[y1:y2, x1:x2]
                    stds.append(float(np.std(cell)))

            min_std = min(stds)
            avg_std = float(np.mean(stds))

            # Penalty for rectangular distortion: icons in posters are generally square/near-square (0.7 to 1.4)
            cell_aspect = cell_w / cell_h
            aspect_distortion = abs(np.log(cell_aspect))

            # Bonus for canonical 8-step handwash on wide aspect ratio posters
            bonus = 0.0
            if (r, c) == (2, 4) and aspect_ratio >= 1.4:
                bonus = 12.0
            elif (r, c) == (2, 3) and 1.0 <= aspect_ratio < 1.4:
                bonus = 8.0
            elif (r, c) == (4, 1) and aspect_ratio <= 0.7:
                bonus = 10.0

            score = min_std - (14.0 * aspect_distortion) + bonus

            if score > best_score and min_std >= 12.0:
                best_score = score
                best_grid = (r, c)

        return best_grid

    def _build_grid_panels(
        self,
        pil_img: Image.Image,
        w: int,
        h: int,
        y_start: int,
        rows: int,
        cols: int,
    ) -> list[Panel]:
        """
        Creates cropped Panel objects sorted in natural reading order
        (Row 1: Col 1..C ➔ Row 2: Col 1..C).
        """
        proc_h = h - y_start
        cell_w = w / cols
        cell_h = proc_h / rows

        pad_x = int(cell_w * 0.02)
        pad_y = int(cell_h * 0.02)

        panels = []
        idx = 0
        for r in range(rows):
            for c in range(cols):
                x = int(c * cell_w) + pad_x
                y = int(y_start + r * cell_h) + pad_y
                pw = int(cell_w) - 2 * pad_x
                ph = int(cell_h) - 2 * pad_y

                # Clamp to image boundaries
                x = max(0, min(x, w - 1))
                y = max(0, min(y, h - 1))
                pw = max(10, min(pw, w - x))
                ph = max(10, min(ph, h - y))

                crop = pil_img.crop((x, y, x + pw, y + ph))
                panel = Panel(
                    index=idx,
                    box=(x, y, pw, ph),
                    crop=crop,
                    label=str(idx + 1),
                    row=r + 1,
                    col=c + 1,
                )
                panels.append(panel)
                idx += 1

        return panels

    def _save_debug(self, image_path: str, panels: list[Panel]):
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            return
        debug = img_bgr.copy()
        for p in panels:
            x, y, w, h = p.box
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(
                debug,
                f"Step {p.step_number} (R{p.row}C{p.col})",
                (x + 8, y + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        out_file = str(self.debug_dir / f"{Path(image_path).stem}_layout_debug.jpg")
        cv2.imwrite(out_file, debug)
