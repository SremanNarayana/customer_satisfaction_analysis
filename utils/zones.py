from typing import Tuple


def normalized_zone_to_pixels(zone: Tuple[float, float, float, float], width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = zone
    return int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)


def bbox_center_inside_zone(bbox: Tuple[int, int, int, int], zone: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    zx1, zy1, zx2, zy2 = zone
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return zx1 <= cx <= zx2 and zy1 <= cy <= zy2
