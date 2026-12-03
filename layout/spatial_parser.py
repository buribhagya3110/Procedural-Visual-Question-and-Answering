"""
Universal Spatial Parser
------------------------
Groups OCR text blocks into numbered procedural steps using
layout awareness instead of simple distance heuristics.
Supports vertical, horizontal, multi-column, grid, and flow-based posters.
"""

import math
import re

STEP_PATTERNS = [
    r"^step\s*(\d+)[\.:\-\s]*",  # Step 1: ...
    r"^(\d+)[\.:\-\s]+",          # 1. ... or 1 - ...
    r"^(\d+)\s+"                   # 1 Action
]


class SpatialParser:
    def __init__(self):
        pass

    def _normalize_text(self, text):
        return " ".join(text.strip().split())

    def _extract_step_number(self, text):
        clean = text.lower().strip()
        for pattern in STEP_PATTERNS:
            match = re.match(pattern, clean)
            if match:
                return int(match.group(1))
        return None

    def _compute_geometry(self, item):
        box = item["box"]
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        x1 = min(xs)
        y1 = min(ys)
        x2 = max(xs)
        y2 = max(ys)
        width = x2 - x1
        height = y2 - y1
        return {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": width,
            "height": height,
            "x_center": x1 + width / 2,
            "y_center": y1 + height / 2,
        }

    def _merge_boxes(self, blocks):
        if not blocks:
            return []
        x1 = min(block["x1"] for block in blocks)
        y1 = min(block["y1"] for block in blocks)
        x2 = max(block["x2"] for block in blocks)
        y2 = max(block["y2"] for block in blocks)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    def _orientation(self, blocks):
        xs = [block["x_center"] for block in blocks]
        ys = [block["y_center"] for block in blocks]
        if not xs or not ys:
            return "vertical"
        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)
        if x_span > y_span * 1.2:
            return "horizontal"
        return "vertical"

    def _cluster_positions(self, positions, min_gap=80):
        if not positions:
            return []
        positions = sorted(positions)
        clusters = [[positions[0]]]
        for value in positions[1:]:
            if abs(value - clusters[-1][-1]) > min_gap:
                clusters.append([value])
            else:
                clusters[-1].append(value)
        return [sum(cluster) / len(cluster) for cluster in clusters]

    def _estimate_column_boundaries(self, blocks):
        x_centers = [block["x_center"] for block in blocks]
        widths = [block["width"] for block in blocks if block["width"] > 0]
        avg_width = sum(widths) / len(widths) if widths else 100
        return self._cluster_positions(x_centers, min_gap=max(60, avg_width * 1.4))

    def _estimate_row_boundaries(self, blocks):
        y_centers = [block["y_center"] for block in blocks]
        heights = [block["height"] for block in blocks if block["height"] > 0]
        avg_height = sum(heights) / len(heights) if heights else 40
        return self._cluster_positions(y_centers, min_gap=max(40, avg_height * 1.2))

    def _belongs_to_column(self, block, column_centers):
        best = None
        best_distance = None
        for center in column_centers:
            distance = abs(block["x_center"] - center)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best = center
        return best

    def _belongs_to_row(self, block, row_centers):
        best = None
        best_distance = None
        for center in row_centers:
            distance = abs(block["y_center"] - center)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best = center
        return best

    def _overlap_ratio(self, a1, a2, b1, b2):
        overlap = max(0.0, min(a2, b2) - max(a1, b1))
        length = max(1.0, min(a2 - a1, b2 - b1))
        return overlap / length

    def _build_layout_context(self, blocks):
        column_centers = self._estimate_column_boundaries(blocks)
        row_centers = self._estimate_row_boundaries(blocks)
        return column_centers, row_centers

    def _score_assignment(self, anchor, block, orientation, column_centers, row_centers):
        score = 0

        same_column = False
        same_row = False
        if column_centers:
            same_column = self._belongs_to_column(block, column_centers) == self._belongs_to_column(anchor, column_centers)
        if row_centers:
            same_row = self._belongs_to_row(block, row_centers) == self._belongs_to_row(anchor, row_centers)

        if orientation == "vertical":
            if self._overlap_ratio(block["x1"], block["x2"], anchor["x1"], anchor["x2"]) > 0.2:
                score += 3
            if block["y_center"] >= anchor["y_center"]:
                score += 2
            score += 1 if same_column else 0
            score += 1 if same_row else 0
            dy = block["y_center"] - anchor["y_center"]
            score -= (dy / 150.0)
            if dy < -20:
                score -= 2
        else:
            if self._overlap_ratio(block["y1"], block["y2"], anchor["y1"], anchor["y2"]) > 0.2:
                score += 3
            if block["x_center"] >= anchor["x_center"]:
                score += 2
            score += 1 if same_row else 0
            score += 1 if same_column else 0
            dx = block["x_center"] - anchor["x_center"]
            score -= (dx / 150.0)
            if dx < -20:
                score -= 2

        # Prefer blocks that are closer to the anchor.
        distance = abs(block["x_center"] - anchor["x_center"]) + abs(block["y_center"] - anchor["y_center"])
        score -= distance / 300.0
        return score

    def _group_blocks_by_step(self, anchors, blocks, orientation):
        assignments = {anchor["step_number"]: [anchor] for anchor in anchors}
        unassigned = []
        column_centers, row_centers = self._build_layout_context(anchors + blocks)

        for block in blocks:
            best_anchor = None
            best_score = -math.inf
            for anchor in anchors:
                score = self._score_assignment(anchor, block, orientation, column_centers, row_centers)
                if score > best_score:
                    best_score = score
                    best_anchor = anchor
            if best_anchor is not None and best_score > -2:
                assignments[best_anchor["step_number"]].append(block)
            else:
                unassigned.append(block)

        if unassigned:
            sorted_anchors = sorted(anchors, key=lambda a: (a["y_center"], a["x_center"]))
            for block in unassigned:
                closest = min(
                    sorted_anchors,
                    key=lambda anchor: abs(block["y_center"] - anchor["y_center"]) + abs(block["x_center"] - anchor["x_center"])
                )
                assignments[closest["step_number"]].append(block)

        return assignments

    def _merge_action_text(self, blocks):
        blocks = sorted(blocks, key=lambda b: (b["y_center"], b["x_center"]))
        texts = [self._normalize_text(block["text"]) for block in blocks if block["text"]]
        return " ".join(texts).strip()

    def parse(self, ocr_result):
        if not ocr_result:
            return []

        cleaned = []
        for item in ocr_result:
            text = self._normalize_text(item.get("text", ""))
            if not text:
                continue
            geometry = self._compute_geometry(item)
            cleaned.append({**item, **geometry, "text": text})

        if not cleaned:
            return []

        anchors = []
        text_blocks = []

        for item in cleaned:
            step_num = self._extract_step_number(item["text"])
            if step_num is not None:
                anchors.append({**item, "step_number": step_num})
            else:
                text_blocks.append(item)

        if not anchors:
            # Fallback: treat each top-level OCR block as a sequential step when no numbers exist.
            fallback = []
            sequential = sorted(cleaned, key=lambda b: (b["y_center"], b["x_center"]))
            for index, block in enumerate(sequential, start=1):
                fallback.append({
                    "step_number": index,
                    "action": block["text"],
                    "box": block["box"],
                    "confidence": block.get("confidence", 1.0),
                    "x_center": block["x_center"],
                    "y_center": block["y_center"]
                })
            return fallback

        orientation = self._orientation(anchors + text_blocks)

        assignments = self._group_blocks_by_step(anchors, text_blocks, orientation)

        result = []
        for step_number in sorted(assignments.keys()):
            blocks = assignments[step_number]
            if not blocks:
                continue
            action = self._merge_action_text(blocks)
            box = self._merge_boxes(blocks)
            confidence_values = [b.get("confidence", 1.0) for b in blocks if b.get("confidence") is not None]
            confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 1.0
            result.append({
                "step_number": step_number,
                "action": action,
                "box": box,
                "confidence": confidence
            })

        return result


if __name__ == "__main__":
    sample = [
        {"text": "1", "box": [[10, 10], [50, 10], [50, 40], [10, 40]], "confidence": 0.98},
        {"text": "Wash hands", "box": [[60, 15], [220, 15], [220, 45], [60, 45]], "confidence": 0.95},
        {"text": "2", "box": [[10, 80], [50, 80], [50, 110], [10, 110]], "confidence": 0.96},
        {"text": "Rinse with water", "box": [[60, 85], [260, 85], [260, 115], [60, 115]], "confidence": 0.94}
    ]

    parser = SpatialParser()
    steps = parser.parse(sample)
    for step in steps:
        print(step)
