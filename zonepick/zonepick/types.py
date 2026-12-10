"""查询与传输结果的公共数据类型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# ZoneUnavailable.reason 的取值
# ---------------------------------------------------------------------------

#: 公共包头尚未收齐（或包被拒绝后尚未重新收到合法包头）
REASON_HEADER_INCOMPLETE = "header_incomplete"
#: 指定的工区名不在包头区表里
REASON_UNKNOWN_ZONE = "unknown_zone"
#: 工区数据尚未收齐（missing_ranges 给出缺口）
REASON_INCOMPLETE = "incomplete"
#: 工区数据已收齐但校验失败（内容损坏，等待补发正确字节）
REASON_CORRUPT = "corrupt"


@dataclass(frozen=True)
class Hit:
    """射线命中结果。

    ``point`` 为最近交点的世界坐标；``distance`` 为沿（单位化后）射线方向
    从起点到交点的距离；``node``/``primitive``/``triangle`` 分别是原 GLB
    中的节点编号、该网格内的图元编号、图元内的三角面编号。
    """

    point: Tuple[float, float, float]
    distance: float
    node: int
    primitive: int
    triangle: int


@dataclass(frozen=True)
class ZoneUnavailable:
    """工区暂时不可查询的诊断（与"未命中"的空结果 ``None`` 明确区分）。

    ``missing_ranges`` 是与诊断相关的包内字节范围 ``(offset, length)``：
    工区缺片时为该工区的缺口，包头未收齐时为包头的缺口，数据损坏时为
    该工区整段数据的范围。
    """

    zone: str
    reason: str
    missing_ranges: Tuple[Tuple[int, int], ...] = ()
    detail: str = ""


@dataclass(frozen=True)
class CorruptZone:
    """内容损坏（SHA-256 校验失败）的工区。"""

    zone: str
    offset: int
    length: int
    expected_sha256: str
    actual_sha256: str


@dataclass(frozen=True)
class TransferStatus:
    """``finish()`` 返回的传输状态报告。

    * ``missing_ranges``：仍然截断（未收到）的字节范围，可据此补发；
    * ``corrupt_zones``：已收齐但校验失败的工区；
    * ``ready_zones``：数据完整且已核验、可正常查询的工区；
    * ``complete``：整包收齐且全部核验通过。
    """

    header_complete: bool
    complete: bool
    missing_ranges: Tuple[Tuple[int, int], ...] = ()
    corrupt_zones: Tuple[CorruptZone, ...] = ()
    ready_zones: Tuple[str, ...] = ()
    total_size: Optional[int] = None
