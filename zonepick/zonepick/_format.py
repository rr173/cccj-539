"""拾取包的二进制格式定义（全部小端）。

布局::

    ┌─ 固定包头（32 字节）──────────────────────────────┐
    │  0  8s  魔数 MAGIC = b"GLBPICK1"                  │
    │  8  I   格式版本 VERSION = 1                      │
    │ 12  I   header_size：包头总字节数（含区表）       │
    │ 16  Q   total_size：整包字节数                    │
    │ 24  I   zone_count：工区个数                      │
    │ 28  I   header_crc32：包头 CRC32                  │
    │         （对 header[0:28] + b"\\0\\0\\0\\0"       │
    │           + header[32:header_size] 计算）         │
    ├─ 区表（zone_count 个变长记录）───────────────────┤
    │  H        name_len                                │
    │  *        工区名（UTF-8，name_len 字节）          │
    │  Q        data_offset：工区数据在包内的偏移       │
    │  Q        data_length：工区数据字节数             │
    │  32s      工区数据的 SHA-256                      │
    ├─ 工区数据（每个工区一段，互不重叠）──────────────┤
    │  I        tri_count                               │
    │  ×tri_count 条三角形记录（各 48 字节）：          │
    │     I   node：原 GLB 节点编号                     │
    │     I   primitive：网格内图元编号                 │
    │     I   triangle：图元内三角面编号                │
    │     9f  三个顶点的世界坐标 (x,y,z)×3              │
    └───────────────────────────────────────────────────┘

设计要点：公共包头自带 CRC32，每个工区的数据段自带 SHA-256，
因此接收端可以对任意乱序到达的字节片段独立地逐步核验；
工区之间互不影响。
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import Dict, List, Tuple

MAGIC = b"GLBPICK1"
VERSION = 1

FIXED_HEADER_SIZE = 32
FIXED_HEADER = struct.Struct("<8sIIQII")

ZONE_ENTRY_TAIL = struct.Struct("<QQ32s")  # data_offset, data_length, sha256
ZONE_ENTRY_FIXED_SIZE = 2 + ZONE_ENTRY_TAIL.size  # 不含名字字节

RECORD = struct.Struct("<III9f")
RECORD_SIZE = RECORD.size  # 48

ZONE_DATA_HEADER = struct.Struct("<I")  # tri_count

# 三角形记录：(node, primitive, triangle, x0,y0,z0, x1,y1,z1, x2,y2,z2)
FlatTriangle = Tuple[int, int, int, float, float, float,
                     float, float, float, float, float, float]


def encode_zone_data(records) -> bytes:
    """把 [(node, prim, tri, v0, v1, v2), ...] 编码为工区数据段。"""
    parts = [ZONE_DATA_HEADER.pack(len(records))]
    for node, prim, tri, v0, v1, v2 in records:
        parts.append(RECORD.pack(node, prim, tri, *v0, *v1, *v2))
    return b"".join(parts)


def decode_zone_data(data: bytes) -> List[FlatTriangle]:
    """解码工区数据段；结构损坏时抛 ``ValueError``。"""
    if len(data) < ZONE_DATA_HEADER.size:
        raise ValueError("工区数据过短，缺少三角形计数")
    (count,) = ZONE_DATA_HEADER.unpack_from(data, 0)
    expected = ZONE_DATA_HEADER.size + count * RECORD_SIZE
    if len(data) != expected:
        raise ValueError(
            f"工区数据长度 {len(data)} 与三角形计数 {count} 不符（应为 {expected}）"
        )
    return [rec for rec in RECORD.iter_unpack(memoryview(data)[ZONE_DATA_HEADER.size:])]


def build_header(entries, total_size: int) -> bytes:
    """构造公共包头。

    ``entries`` 为 ``(zone_name, data_offset, data_length, sha256_bytes)``
    的列表，顺序即区表顺序。
    """
    table = bytearray()
    for name, offset, length, sha in entries:
        name_bytes = name.encode("utf-8")
        if not name_bytes:
            raise ValueError("工区名不能为空")
        if len(name_bytes) > 0xFFFF:
            raise ValueError(f"工区名过长：{name!r}")
        if len(sha) != 32:
            raise ValueError("SHA-256 摘要必须为 32 字节")
        table += struct.pack("<H", len(name_bytes))
        table += name_bytes
        table += ZONE_ENTRY_TAIL.pack(offset, length, sha)
    header_size = FIXED_HEADER_SIZE + len(table)
    fixed_zero = FIXED_HEADER.pack(MAGIC, VERSION, header_size, total_size,
                                   len(entries), 0)
    crc = zlib.crc32(bytes(table), zlib.crc32(fixed_zero)) & 0xFFFFFFFF
    fixed = FIXED_HEADER.pack(MAGIC, VERSION, header_size, total_size,
                              len(entries), crc)
    return fixed + bytes(table)


def header_crc_ok(fixed: bytes, table: bytes) -> bool:
    """校验包头 CRC32（``fixed`` 为前 32 字节，``table`` 为区表）。"""
    if len(fixed) != FIXED_HEADER_SIZE:
        return False
    expected = FIXED_HEADER.unpack(fixed)[5]
    zeroed = fixed[:28] + b"\x00\x00\x00\x00"
    actual = zlib.crc32(table, zlib.crc32(zeroed)) & 0xFFFFFFFF
    return actual == expected


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def inspect_package(package: bytes) -> Dict:
    """解析完整包（发送端/调试/测试用），返回头部与区表信息。"""
    if len(package) < FIXED_HEADER_SIZE:
        raise ValueError("不是完整的拾取包：不足固定包头长度")
    magic, version, header_size, total_size, zone_count, _crc = FIXED_HEADER.unpack_from(package, 0)
    if magic != MAGIC:
        raise ValueError("魔数错误")
    if total_size != len(package):
        raise ValueError(f"包大小 {len(package)} 与包头声明 {total_size} 不符")
    table = package[FIXED_HEADER_SIZE:header_size]
    zones = []
    pos = 0
    for _ in range(zone_count):
        (nlen,) = struct.unpack_from("<H", table, pos)
        pos += 2
        name = table[pos:pos + nlen].decode("utf-8")
        pos += nlen
        offset, length, sha = ZONE_ENTRY_TAIL.unpack_from(table, pos)
        pos += ZONE_ENTRY_TAIL.size
        zones.append({"name": name, "offset": offset, "length": length,
                      "sha256": sha})
    return {"version": version, "header_size": header_size,
            "total_size": total_size, "zones": zones}
