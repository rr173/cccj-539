"""接收端：从任意分片重建拾取包，并对已收齐的工区提供射线拾取。

用法::

    rx = PickPackageReceiver()
    rx.feed(offset, chunk)          # 任意顺序、任意大小、可重复
    ...
    status = rx.finish()            # 本轮传输结束：报告仍截断的范围
    hit = rx.query("工区A", origin, direction)

* 片段可以乱序、大小不一、重复到达；
* 工区数据一旦收齐并通过 SHA-256 核验即锁定，持续可查询；
* 与已核验字节冲突的片段抛出 :class:`FragmentConflict`；
* 公共包头无效（魔数/版本/校验和/记录范围）抛出
  :class:`PackageRejected`，接收器复位后可继续接收合法包；
* 工区数据损坏不影响其他工区，补发正确字节后自动恢复。
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

from . import _format
from .errors import (FragmentConflict, FragmentOutOfBounds, PackageRejected)
from .raycast import raycast_nearest
from .types import (REASON_CORRUPT, REASON_HEADER_INCOMPLETE,
                    REASON_INCOMPLETE, REASON_UNKNOWN_ZONE, CorruptZone, Hit,
                    TransferStatus, ZoneUnavailable)

_DEFAULT_MAX_PACKAGE_SIZE = 1 << 32  # 4 GiB，防止损坏包头声明离谱的总大小


class _SegmentStore:
    """稀疏字节存储：保存已收到的片段，支持覆盖写与区间查询。"""

    __slots__ = ("segs",)

    def __init__(self):
        # 有序、互不重叠、互不相邻的 [start, bytearray] 列表
        self.segs: List[List] = []

    def write(self, offset: int, data: bytes) -> None:
        end = offset + len(data)
        merged_start, merged_end = offset, end
        kept = []
        overlapped = []
        for seg in self.segs:
            s, buf = seg[0], seg[1]
            e = s + len(buf)
            if e < offset or s > end:
                kept.append(seg)
            else:
                merged_start = min(merged_start, s)
                merged_end = max(merged_end, e)
                overlapped.append(seg)
        merged = bytearray(merged_end - merged_start)
        for seg in overlapped:
            s = seg[0]
            merged[s - merged_start: s - merged_start + len(seg[1])] = seg[1]
        merged[offset - merged_start: offset - merged_start + len(data)] = data
        kept.append([merged_start, merged])
        kept.sort(key=lambda seg: seg[0])
        self.segs = kept

    def read(self, offset: int, length: int) -> Optional[bytes]:
        if length == 0:
            return b""
        end = offset + length
        for s, buf in self.segs:
            if s <= offset and s + len(buf) >= end:
                return bytes(buf[offset - s: offset - s + length])
        return None

    def covers(self, offset: int, length: int) -> bool:
        if length == 0:
            return True
        end = offset + length
        for s, buf in self.segs:
            if s <= offset and s + len(buf) >= end:
                return True
        return False

    def gaps(self, offset: int, length: int) -> List[Tuple[int, int]]:
        """返回 [offset, offset+length) 内未收到的区间列表。"""
        end = offset + length
        out: List[Tuple[int, int]] = []
        cur = offset
        for s, buf in self.segs:
            e = s + len(buf)
            if e <= cur:
                continue
            if s >= end:
                break
            if s > cur:
                out.append((cur, min(s, end) - cur))
            cur = max(cur, e)
            if cur >= end:
                break
        if cur < end:
            out.append((cur, end - cur))
        return out


class _ZoneState:
    __slots__ = ("name", "offset", "length", "sha256", "status",
                 "triangles", "actual_sha256")

    def __init__(self, name: str, offset: int, length: int, sha256: bytes):
        self.name = name
        self.offset = offset
        self.length = length
        self.sha256 = sha256
        self.status = "pending"  # pending -> valid | corrupt
        self.triangles: Optional[list] = None
        self.actual_sha256: Optional[bytes] = None


class _HeaderInfo:
    __slots__ = ("header_size", "total_size", "zone_count")

    def __init__(self, header_size: int, total_size: int, zone_count: int):
        self.header_size = header_size
        self.total_size = total_size
        self.zone_count = zone_count


class PickPackageReceiver:
    """拾取包接收器（单包；要接收新包请新建实例或等旧包被拒绝复位）。"""

    def __init__(self, *, max_package_size: int = _DEFAULT_MAX_PACKAGE_SIZE):
        self._max_package_size = max_package_size
        self._reset()

    # ------------------------------------------------------------------
    # 内部状态
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self._store = _SegmentStore()
        self._locked: List[Tuple[int, int]] = []  # 已核验的字节区间
        self._header: Optional[_HeaderInfo] = None
        self._zones: Dict[str, _ZoneState] = {}

    # ------------------------------------------------------------------
    # 片段接收
    # ------------------------------------------------------------------

    def feed(self, offset: int, data) -> None:
        """提交包的一个字节片段（``offset`` 为包内偏移）。

        * 与已核验字节冲突时抛 :class:`FragmentConflict`（不写入任何字节）；
        * 公共包头无效时抛 :class:`PackageRejected`（接收器复位）；
        * 片段超出包总大小时抛 :class:`FragmentOutOfBounds`。
        """
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"非法的片段偏移: {offset!r}")
        data = bytes(data)
        if not data:
            return
        end = offset + len(data)
        if self._header is not None and end > self._header.total_size:
            raise FragmentOutOfBounds(
                f"片段范围 [{offset}, {end}) 超出包头声明的包总大小 "
                f"{self._header.total_size}")
        # 与已核验（锁定）字节的冲突检查：命中即整体拒绝
        for start, stop in self._locked:
            lo, hi = max(start, offset), min(stop, end)
            if lo < hi:
                existing = self._store.read(lo, hi - lo)
                incoming = data[lo - offset: hi - offset]
                if existing != incoming:
                    raise FragmentConflict(
                        f"片段在 [{lo}, {hi}) 与已核验的字节冲突，已拒绝")
        self._store.write(offset, data)
        if self._header is None:
            self._try_parse_header()
        if self._header is not None:
            self._refresh_zones()

    def _reject(self, message: str):
        self._reset()
        raise PackageRejected(message)

    def _try_parse_header(self) -> None:
        magic = self._store.read(0, len(_format.MAGIC))
        if magic is not None and magic != _format.MAGIC:
            self._reject(f"拾取包公共包头无效：魔数错误 {bytes(magic)!r}")
        fixed = self._store.read(0, _format.FIXED_HEADER_SIZE)
        if fixed is None:
            return
        (_magic, version, header_size, total_size,
         zone_count, _crc) = _format.FIXED_HEADER.unpack(fixed)
        if version != _format.VERSION:
            self._reject(f"拾取包公共包头无效：不支持的格式版本 {version}")
        if header_size < _format.FIXED_HEADER_SIZE:
            self._reject(f"拾取包公共包头无效：包头长度 {header_size} 过小")
        if total_size < header_size:
            self._reject("拾取包公共包头无效：包总大小小于包头长度")
        if total_size > self._max_package_size:
            self._reject(f"拾取包公共包头无效：包总大小 {total_size} 超出限制")
        table = self._store.read(_format.FIXED_HEADER_SIZE,
                                 header_size - _format.FIXED_HEADER_SIZE)
        if table is None:
            return  # 区表尚未收齐
        if not _format.header_crc_ok(fixed, table):
            self._reject("拾取包公共包头无效：校验和错误（内容损坏）")

        entries = []
        pos = 0
        for _ in range(zone_count):
            if pos + 2 > len(table):
                self._reject("拾取包公共包头无效：区表被截断")
            (name_len,) = struct.unpack_from("<H", table, pos)
            pos += 2
            if name_len == 0 or pos + name_len + _format.ZONE_ENTRY_TAIL.size > len(table):
                self._reject("拾取包公共包头无效：区表记录被截断")
            try:
                name = table[pos:pos + name_len].decode("utf-8")
            except UnicodeDecodeError:
                self._reject("拾取包公共包头无效：工区名不是合法 UTF-8")
            pos += name_len
            offset, length, sha = _format.ZONE_ENTRY_TAIL.unpack_from(table, pos)
            pos += _format.ZONE_ENTRY_TAIL.size
            entries.append((name, offset, length, sha))
        if pos != len(table):
            self._reject("拾取包公共包头无效：区表长度与记录数不符")

        names = [e[0] for e in entries]
        if len(set(names)) != len(names):
            self._reject("拾取包公共包头无效：工区名重复")
        prev_end = header_size
        for name, offset, length, _sha in sorted(entries, key=lambda e: e[1]):
            if offset < prev_end:
                self._reject(f"拾取包公共包头无效：工区 {name!r} 的记录范围"
                             f"与包头或其他工区重叠")
            if length < _format.ZONE_DATA_HEADER.size or \
                    (length - _format.ZONE_DATA_HEADER.size) % _format.RECORD_SIZE != 0:
                self._reject(f"拾取包公共包头无效：工区 {name!r} 的记录长度 "
                             f"{length} 不合法")
            if offset + length > total_size:
                self._reject(f"拾取包公共包头无效：工区 {name!r} 的记录范围 "
                             f"[{offset}, {offset + length}) 越界（包总大小 "
                             f"{total_size}）")
            prev_end = offset + length

        self._header = _HeaderInfo(header_size, total_size, zone_count)
        self._locked.append((0, header_size))
        for name, offset, length, sha in entries:
            self._zones[name] = _ZoneState(name, offset, length, sha)

    def _refresh_zones(self) -> None:
        """尝试核验每个尚未生效的工区（数据收齐即校验）。"""
        for zone in self._zones.values():
            if zone.status == "valid":
                continue
            data = self._store.read(zone.offset, zone.length)
            if data is None:
                continue
            actual = _format.sha256(data)
            if actual != zone.sha256:
                zone.status = "corrupt"
                zone.triangles = None
                zone.actual_sha256 = actual
                continue
            try:
                triangles = _format.decode_zone_data(data)
            except ValueError:
                zone.status = "corrupt"
                zone.triangles = None
                zone.actual_sha256 = actual
                continue
            zone.status = "valid"
            zone.triangles = triangles
            zone.actual_sha256 = None
            self._locked.append((zone.offset, zone.offset + zone.length))

    # ------------------------------------------------------------------
    # 传输状态
    # ------------------------------------------------------------------

    def _header_gaps(self) -> List[Tuple[int, int]]:
        fixed = self._store.read(0, _format.FIXED_HEADER_SIZE)
        if fixed is None:
            return self._store.gaps(0, _format.FIXED_HEADER_SIZE)
        header_size = _format.FIXED_HEADER.unpack(fixed)[2]
        header_size = max(_format.FIXED_HEADER_SIZE,
                          min(header_size, self._max_package_size))
        return self._store.gaps(0, header_size)

    def finish(self) -> TransferStatus:
        """本轮传输结束：报告仍截断的数据范围（之后仍可继续补发）。"""
        if self._header is None:
            return TransferStatus(
                header_complete=False, complete=False,
                missing_ranges=tuple(self._header_gaps()),
                corrupt_zones=(), ready_zones=(), total_size=None)
        missing = tuple(self._store.gaps(0, self._header.total_size))
        corrupt = tuple(
            CorruptZone(zone=name, offset=z.offset, length=z.length,
                        expected_sha256=z.sha256.hex(),
                        actual_sha256=(z.actual_sha256.hex()
                                       if z.actual_sha256 else ""))
            for name, z in self._zones.items() if z.status == "corrupt")
        ready = tuple(name for name, z in self._zones.items()
                      if z.status == "valid")
        return TransferStatus(
            header_complete=True,
            complete=not missing and not corrupt,
            missing_ranges=missing,
            corrupt_zones=corrupt,
            ready_zones=ready,
            total_size=self._header.total_size)

    def zones(self) -> Dict[str, str]:
        """已知工区及其状态（``pending``/``valid``/``corrupt``）。"""
        return {name: z.status for name, z in self._zones.items()}

    # ------------------------------------------------------------------
    # 射线查询
    # ------------------------------------------------------------------

    def query(self, zone: str, origin, direction):
        """对指定工区做射线拾取。

        :param zone: 工区名；:param origin: 世界坐标射线起点；
        :param direction: 射线方向（单位向量，内部会再做单位化）。
        :return: :class:`Hit`；未命中返回 ``None``；工区不可查询时返回
            :class:`ZoneUnavailable` 诊断（与空结果明确区分）。
        """
        o = _as_vec3(origin, "origin")
        d = _as_vec3(direction, "direction")
        norm = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if norm == 0.0:
            raise ValueError("射线方向不能是零向量")
        d = (d[0] / norm, d[1] / norm, d[2] / norm)

        if self._header is None:
            return ZoneUnavailable(
                zone=zone, reason=REASON_HEADER_INCOMPLETE,
                missing_ranges=tuple(self._header_gaps()),
                detail="公共包头尚未收齐")
        state = self._zones.get(zone)
        if state is None:
            return ZoneUnavailable(
                zone=zone, reason=REASON_UNKNOWN_ZONE,
                detail=f"工区 {zone!r} 不在包头区表中")
        if state.status == "corrupt":
            return ZoneUnavailable(
                zone=zone, reason=REASON_CORRUPT,
                missing_ranges=((state.offset, state.length),),
                detail=f"工区 {zone!r} 数据校验失败（内容损坏），等待补发")
        if state.status != "valid":
            return ZoneUnavailable(
                zone=zone, reason=REASON_INCOMPLETE,
                missing_ranges=tuple(
                    self._store.gaps(state.offset, state.length)),
                detail=f"工区 {zone!r} 数据尚未收齐")
        return raycast_nearest(state.triangles, o, d)


def _as_vec3(value, name: str) -> Tuple[float, float, float]:
    try:
        x, y, z = value
        vec = (float(x), float(y), float(z))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是三个数值组成的序列") from exc
    if not all(math.isfinite(c) for c in vec):
        raise ValueError(f"{name} 的分量必须是有限数值")
    return vec
