"""射线与三角形的求交（Möller–Trumbore，双面命中）。

约定：

* 正反面都计入命中（不做背面剔除）；
* 落在边上、顶点上的射线计入命中（重心坐标带容差）；
* 与三角形**共面**（或平行）的射线跳过该面；
* 只取 ``t >= 0`` 的交点；
* 距离并列时按 (node, primitive, triangle) 依次取最小者。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from .types import Hit

# 重心坐标容差（无量纲）
_BARY_EPS = 1e-9
# 判定射线与三角形平面共面/平行的相对容差
_DET_REL_EPS = 1e-9
# t 的容差：原点恰好落在面上时允许微小负值
_T_EPS = 1e-9
# 距离并列的判定容差
_TIE_EPS = 1e-9

Vec3 = Tuple[float, float, float]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def ray_triangle(origin: Vec3, direction: Vec3,
                 v0: Vec3, v1: Vec3, v2: Vec3) -> Optional[float]:
    """返回射线与三角形的交点参数 ``t``，未命中返回 ``None``。

    ``direction`` 需为单位向量（此时 ``t`` 即距离）。双面命中；
    共面/平行的射线返回 ``None``（跳过该面）。
    """
    e1 = _sub(v1, v0)
    e2 = _sub(v2, v0)
    p = _cross(direction, e2)
    det = _dot(e1, p)
    # |det| = |(e1 x e2) . d|，上界约为 |e1|*|e2|（单位方向），
    # 用相对阈值判定共面/平行（含退化三角形）。
    limit = _DET_REL_EPS * math.sqrt(_dot(e1, e1)) * math.sqrt(_dot(e2, e2))
    if abs(det) <= limit:
        return None
    inv = 1.0 / det
    tv = _sub(origin, v0)
    u = _dot(tv, p) * inv
    if u < -_BARY_EPS or u > 1.0 + _BARY_EPS:
        return None
    q = _cross(tv, e1)
    v = _dot(direction, q) * inv
    if v < -_BARY_EPS or u + v > 1.0 + _BARY_EPS:
        return None
    t = _dot(e2, q) * inv
    if t < -_T_EPS:
        return None
    return t if t > 0.0 else 0.0


def raycast_nearest(records: Sequence[Sequence[float]],
                    origin: Vec3, direction: Vec3) -> Optional[Hit]:
    """在工区的三角形记录中找最近命中；未命中返回 ``None``。

    ``records`` 为 :data:`zonepick._format.FlatTriangle` 序列。
    距离并列时按 (node, primitive, triangle) 依次取最小者。
    """
    best_t: Optional[float] = None
    best_key: Optional[Tuple[int, int, int]] = None
    for rec in records:
        t = ray_triangle(origin, direction,
                         (rec[3], rec[4], rec[5]),
                         (rec[6], rec[7], rec[8]),
                         (rec[9], rec[10], rec[11]))
        if t is None:
            continue
        key = (rec[0], rec[1], rec[2])
        if (best_t is None
                or t < best_t - _TIE_EPS
                or (t <= best_t + _TIE_EPS and key < best_key)):
            best_t = t
            best_key = key
    if best_t is None:
        return None
    point = (origin[0] + best_t * direction[0],
             origin[1] + best_t * direction[1],
             origin[2] + best_t * direction[2])
    return Hit(point=point, distance=best_t,
               node=best_key[0], primitive=best_key[1], triangle=best_key[2])
