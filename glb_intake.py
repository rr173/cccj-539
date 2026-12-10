#!/usr/bin/env python3
"""ZIP 交接 GLB 的逐成员验收入口。

公开入口 :func:`accept_package` 接收一个 ZIP 路径与一个（空的）入库目录，
流式解压每个成员，先把字节落到入库目录内的临时文件（CRC/解压错误在此阶段
暴露），再对 GLB 容器与几何数据做 *流式* 校验：BIN 通过 ``os.pread``
按小块读取，整个过程不会把 160~192 MiB 的缓冲区读进内存。

仅校验通过的成员会以原名原子改名入库，字节与 ZIP 解压结果逐字节一致；
坏件只返回诊断，临时文件立即删除，不影响同包其他成员，也不影响同一进程
后续批次。

仅依赖标准库，适配 ``python3 -I``。
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# ---------------------------------------------------------------------------
# 常量（glTF 2.0 规范）
# ---------------------------------------------------------------------------

GLB_MAGIC = 0x46546C67          # "glTF"
GLB_VERSION = 2
GLB_HEADER_SIZE = 12
CHUNK_HEADER_SIZE = 8
JSON_CHUNK_TYPE = 0x4E4F534A    # "JSON"
BIN_CHUNK_TYPE = 0x004E4942     # "BIN\0"

# componentType -> (struct 格式字符, 字节大小, 是否无符号)
COMPONENT_INFO = {
    5120: ("b", 1, False),
    5121: ("B", 1, True),
    5122: ("h", 2, False),
    5123: ("H", 2, True),
    5125: ("I", 4, True),
    5126: ("f", 4, False),
}
TYPE_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
UNSIGNED_INT_TYPES = (5121, 5123, 5125)
FLOAT = 5126
MODE_TRIANGLES = 4

# 校验时单块读取的字节数（远小于 64 MiB 的 RSS 预算）
READ_BLOCK = 1 << 18            # 256 KiB
# JSON 块的合理上限（题目约束 JSON 至多 1 MiB，留出余量防御恶意文件）
MAX_JSON_CHUNK = 8 << 20
# 流式解压的写盘块大小
COPY_BLOCK = 1 << 20            # 1 MiB
TEMP_PREFIX = ".glb-intake-"


class PackageRejected(Exception):
    """ZIP 目录无法读取（不是合法 ZIP 等），整包拒收。"""


@dataclass
class MemberResult:
    """单个 ZIP 成员的接收结果。"""

    name: str
    accepted: bool
    error: Optional[str] = None
    stored_path: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.accepted


# ---------------------------------------------------------------------------
# 内部异常：携带中文诊断
# ---------------------------------------------------------------------------


class _ValidationError(Exception):
    """GLB 容器/几何校验失败（消息已含成员名与定位信息）。"""


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _pread(fd: int, size: int, offset: int) -> bytes:
    """精确读取 size 字节，短读即视为截断。"""
    chunks: List[bytes] = []
    remaining = size
    while remaining:
        part = os.pread(fd, remaining, offset)
        if not part:
            raise _ValidationError("块内容截断：文件在数据读取完毕前结束")
        chunks.append(part)
        offset += len(part)
        remaining -= len(part)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _is_safe_member_name(name: str) -> bool:
    return (
        bool(name)
        and not name.endswith("/")
        and "/" not in name
        and "\\" not in name
        and name not in (".", "..")
        and name.lower().endswith(".glb")
    )


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------


def accept_package(zip_path: str | os.PathLike[str],
                   intake_dir: str | os.PathLike[str]) -> List[MemberResult]:
    """验收一个 ZIP 交接包，把合格成员写入 ``intake_dir``。

    参数:
        zip_path: 交接 ZIP 文件路径（成员可存储或 Deflate 压缩，无子目录）。
        intake_dir: 入库目录；不存在会创建。坏件不会在此留下任何文件。

    返回:
        与 ZIP 成员顺序一致的 :class:`MemberResult` 列表（目录条目除外）。

    异常:
        PackageRejected: ZIP 目录无法读取时拒收整包。
    """
    intake = Path(intake_dir)
    intake.mkdir(parents=True, exist_ok=True)

    try:
        archive = zipfile.ZipFile(Path(zip_path), allowZip64=True)
    except (zipfile.BadZipFile, OSError) as exc:
        raise PackageRejected(f"ZIP 目录无法读取，整包拒收: {exc}") from exc

    results: List[MemberResult] = []
    with archive:
        try:
            infos = archive.infolist()
        except (zipfile.BadZipFile, OSError, zlib.error) as exc:  # pragma: no cover
            raise PackageRejected(f"ZIP 目录无法读取，整包拒收: {exc}") from exc

        seen: set[str] = set()
        for info in infos:
            if info.is_dir():
                continue
            name = info.filename
            if name in seen:
                results.append(MemberResult(
                    name=name, accepted=False,
                    error=f"成员 {name!r}: 归档错误：ZIP 内出现重名成员"))
                continue
            seen.add(name)
            results.append(_process_member(archive, info, intake))
    return results


def _process_member(archive: zipfile.ZipFile,
                    info: zipfile.ZipInfo,
                    intake: Path) -> MemberResult:
    name = info.filename

    if not _is_safe_member_name(name):
        return MemberResult(
            name=name, accepted=False,
            error=(f"成员 {name!r}: 归档错误：仅接收无子目录、扩展名为 .glb 的成员"))

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=TEMP_PREFIX, dir=str(intake))
    tmp_path = Path(tmp_name)
    try:
        # ---- 阶段 1：流式解压落盘。CRC 不符 / Deflate 错误在此暴露 ----
        try:
            with archive.open(info, "r") as src, os.fdopen(tmp_fd, "wb") as dst:
                tmp_fd = -1
                while True:
                    chunk = src.read(COPY_BLOCK)
                    if not chunk:
                        break
                    dst.write(chunk)
        except (zlib.error, zipfile.BadZipFile, EOFError, OSError, RuntimeError) as exc:
            return MemberResult(
                name=name, accepted=False,
                error=f"成员 {name!r}: 归档错误：解压失败或 CRC 校验不符（{type(exc).__name__}: {exc}）")
        finally:
            if tmp_fd >= 0:
                os.close(tmp_fd)

        # ---- 阶段 2：容器与几何校验（全程流式，不整体载入 BIN） ----
        fd = os.open(tmp_path, os.O_RDONLY)
        try:
            _validate_glb(fd, name)
        except _ValidationError as exc:
            return MemberResult(name=name, accepted=False, error=str(exc))
        except OSError as exc:
            return MemberResult(
                name=name, accepted=False,
                error=f"成员 {name!r}: 归档错误：临时文件读取失败（{exc}）")
        finally:
            os.close(fd)

        final_path = intake / name
        os.replace(tmp_path, final_path)
        tmp_path = None
        return MemberResult(name=name, accepted=True,
                            stored_path=str(final_path))
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# GLB 容器解析
# ---------------------------------------------------------------------------


def _parse_container(fd: int, name: str) -> tuple[bytes, int, int]:
    """解析 GLB 头与块。返回 (JSON 字节, BIN 块绝对偏移, BIN 长度)。"""
    file_size = os.fstat(fd).st_size
    if file_size < GLB_HEADER_SIZE:
        raise _ValidationError(f"成员 {name!r}: GLB 头部无效：文件不足 12 字节")

    magic, version, total = struct.unpack(
        "<III", _pread(fd, GLB_HEADER_SIZE, 0))
    if magic != GLB_MAGIC:
        raise _ValidationError(f"成员 {name!r}: GLB 头部无效：魔数不是 glTF")
    if version != GLB_VERSION:
        raise _ValidationError(
            f"成员 {name!r}: GLB 头部无效：仅支持版本 2.0，实际版本 {version}")
    if total != file_size:
        raise _ValidationError(
            f"成员 {name!r}: GLB 头部无效：声明总长度 {total} 与实际文件大小 {file_size} 不符")

    json_bytes: Optional[bytes] = None
    bin_offset = bin_length = -1
    offset = GLB_HEADER_SIZE
    chunk_index = 0
    while offset < total:
        if total - offset < CHUNK_HEADER_SIZE:
            raise _ValidationError(
                f"成员 {name!r}: 块 {chunk_index} 头部截断：剩余字节不足 8")
        chunk_len, chunk_type = struct.unpack(
            "<II", _pread(fd, CHUNK_HEADER_SIZE, offset))
        data_start = offset + CHUNK_HEADER_SIZE
        if chunk_len % 4 != 0:
            raise _ValidationError(
                f"成员 {name!r}: 块 {chunk_index} 长度不符：块长度须 4 字节对齐，实际 {chunk_len}")
        if data_start + chunk_len > total:
            raise _ValidationError(
                f"成员 {name!r}: 块 {chunk_index} 内容截断：声明 {chunk_len} 字节，"
                f"超出文件尾部 {data_start + chunk_len - total} 字节")

        if chunk_type == JSON_CHUNK_TYPE:
            if json_bytes is not None:
                raise _ValidationError(f"成员 {name!r}: 块 {chunk_index} 无效：出现第二个 JSON 块")
            if chunk_index != 0:
                raise _ValidationError(f"成员 {name!r}: 块 {chunk_index} 无效：JSON 块必须是第一个块")
            if chunk_len > MAX_JSON_CHUNK:
                raise _ValidationError(
                    f"成员 {name!r}: 块 {chunk_index} 长度不符：JSON 块过大（{chunk_len} 字节）")
            json_bytes = _pread(fd, chunk_len, data_start)
            if any(b < 0x20 and b not in (0x09, 0x0A, 0x0D) for b in json_bytes):
                raise _ValidationError(
                    f"成员 {name!r}: 块 {chunk_index} 无效：JSON 块填充必须是空格 (0x20)")
        elif chunk_type == BIN_CHUNK_TYPE:
            if json_bytes is None:
                raise _ValidationError(f"成员 {name!r}: 块 {chunk_index} 无效：BIN 块前缺少 JSON 块")
            if bin_offset >= 0:
                raise _ValidationError(f"成员 {name!r}: 块 {chunk_index} 无效：出现第二个 BIN 块")
            bin_offset, bin_length = data_start, chunk_len
        else:
            raise _ValidationError(
                f"成员 {name!r}: 块 {chunk_index} 无效：未知块类型 0x{chunk_type:08X}，"
                "本入口仅接受 JSON + 单个 BIN")

        offset = data_start + chunk_len
        chunk_index += 1

    if json_bytes is None:
        raise _ValidationError(f"成员 {name!r}: GLB 头部无效：缺少 JSON 块")
    return json_bytes, bin_offset, bin_length


# ---------------------------------------------------------------------------
# glTF 结构与几何校验
# ---------------------------------------------------------------------------


def _validate_glb(fd: int, name: str) -> None:
    json_bytes, bin_offset, bin_length = _parse_container(fd, name)
    try:
        gltf = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _ValidationError(f"成员 {name!r}: JSON 块无效：{exc}") from exc
    if not isinstance(gltf, dict):
        raise _ValidationError(f"成员 {name!r}: JSON 块无效：根节点不是对象")

    _check_structure(gltf, name, bin_length)
    views = gltf.get("bufferViews") or []
    accessors = gltf.get("accessors") or []
    if not isinstance(views, list) or not isinstance(accessors, list):
        raise _ValidationError(f"成员 {name!r}: bufferViews/accessors 必须是数组")

    # 所有访问器的通用边界检查 + 稀疏下标流式检查
    for i, acc in enumerate(accessors):
        _check_accessor_bounds(gltf, acc, i, name)
        sparse = acc.get("sparse") if isinstance(acc, dict) else None
        if sparse is not None:
            _check_sparse_indices(fd, gltf, sparse, i, name, bin_offset)

    # 网格几何检查。POSITION 检查可按访问器缓存（内容相同）；索引的合法
    # 范围取决于图元自己的 POSITION 顶点数，因此逐图元检查。
    checked_positions: set = set()
    for mi, mesh in enumerate(gltf.get("meshes") or []):
        if not isinstance(mesh, dict):
            raise _ValidationError(f"成员 {name!r}: 网格 {mi} 无效：不是对象")
        primitives = mesh.get("primitives")
        if not isinstance(primitives, list) or not primitives:
            raise _ValidationError(
                f"成员 {name!r}: 网格 {mi} 无效：缺少 primitives 列表")
        for pi, prim in enumerate(primitives):
            _check_primitive(fd, gltf, prim, mi, pi, name, bin_offset,
                             checked_positions)


def _check_structure(gltf: dict, name: str, bin_length: int) -> None:
    asset = gltf.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        raise _ValidationError(f"成员 {name!r}: glTF 头部无效：asset.version 必须为 2.0")
    if gltf.get("extensionsUsed") or gltf.get("extensionsRequired"):
        raise _ValidationError(f"成员 {name!r}: 本入口不接收任何扩展")

    buffers = gltf.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1:
        raise _ValidationError(f"成员 {name!r}: 仅接受恰好一个内嵌缓冲区")
    buf = buffers[0]
    if not isinstance(buf, dict) or "byteLength" not in buf:
        raise _ValidationError(f"成员 {name!r}: 缓冲区 0 无效：缺少 byteLength")
    if not isinstance(buf["byteLength"], int) or buf["byteLength"] < 0:
        raise _ValidationError(f"成员 {name!r}: 缓冲区 0 无效：byteLength 必须是非负整数")
    if "uri" in buf:
        raise _ValidationError(f"成员 {name!r}: 缓冲区 0 必须内嵌于 BIN 块，不允许 uri")
    if bin_length < 0:
        raise _ValidationError(f"成员 {name!r}: 声明了缓冲区但 GLB 缺少 BIN 块")
    if buf["byteLength"] != bin_length:
        raise _ValidationError(
            f"成员 {name!r}: 缓冲区 byteLength {buf['byteLength']} 与 BIN 块长度 {bin_length} 不符")

    for key in ("bufferViews", "accessors", "meshes"):
        value = gltf.get(key, [])
        if key in gltf and not isinstance(value, list):
            raise _ValidationError(f"成员 {name!r}: {key} 必须是数组")

    for vi, view in enumerate(gltf.get("bufferViews", [])):
        if not isinstance(view, dict):
            raise _ValidationError(f"成员 {name!r}: 缓冲视图 {vi} 无效：不是对象")
        if view.get("buffer") != 0:
            raise _ValidationError(f"成员 {name!r}: 缓冲视图 {vi} 无效：仅允许引用缓冲区 0")
        vlen = view.get("byteLength")
        voff = view.get("byteOffset", 0)
        stride = view.get("byteStride")
        if not isinstance(vlen, int) or vlen <= 0:
            raise _ValidationError(f"成员 {name!r}: 缓冲视图 {vi} 无效：byteLength 必须为正整数")
        if not isinstance(voff, int) or voff < 0 or voff % 4 != 0:
            raise _ValidationError(
                f"成员 {name!r}: 缓冲视图 {vi} 无效：byteOffset 必须是 4 字节对齐的非负整数")
        if voff + vlen > bin_length:
            raise _ValidationError(
                f"成员 {name!r}: 缓冲视图 {vi} 越界：区间 [{voff}, {voff + vlen}) "
                f"超出缓冲区长度 {bin_length}")
        if stride is not None:
            if not isinstance(stride, int) or not (4 <= stride <= 252) or stride % 4 != 0:
                raise _ValidationError(
                    f"成员 {name!r}: 缓冲视图 {vi} 无效：byteStride 须为 4~252 间的 4 的倍数")
            if stride < vlen and vlen % stride != 0:
                raise _ValidationError(
                    f"成员 {name!r}: 缓冲视图 {vi} 无效：byteLength {vlen} 不是 byteStride {stride} 的整数倍")


def _acc_span(acc: dict) -> int:
    comp_size = COMPONENT_INFO[acc["componentType"]][1]
    return comp_size * TYPE_COMPONENTS[acc["type"]]


def _check_accessor_bounds(gltf: dict, acc: dict, ai: int, name: str) -> None:
    label = f"访问器 {ai}"
    if not isinstance(acc, dict):
        raise _ValidationError(f"成员 {name!r}: {label} 无效：不是对象")
    ct = acc.get("componentType")
    atype = acc.get("type")
    count = acc.get("count")
    if ct not in COMPONENT_INFO:
        raise _ValidationError(f"成员 {name!r}: {label} 无效：componentType {ct!r} 不受支持")
    if atype not in TYPE_COMPONENTS:
        raise _ValidationError(f"成员 {name!r}: {label} 无效：type {atype!r} 不受支持")
    if not isinstance(count, int) or count <= 0:
        raise _ValidationError(f"成员 {name!r}: {label} 无效：count 必须为正整数")

    aoff = acc.get("byteOffset", 0)
    if not isinstance(aoff, int) or aoff < 0:
        raise _ValidationError(f"成员 {name!r}: {label} 无效：byteOffset 必须是非负整数")

    views = gltf.get("bufferViews") or []
    bv_index = acc.get("bufferView")
    sparse = acc.get("sparse")
    if bv_index is None:
        if sparse is None:
            raise _ValidationError(
                f"成员 {name!r}: {label} 无效：既无 bufferView 也无 sparse 覆盖")
        base_end = 0
    else:
        if not isinstance(bv_index, int) or not (0 <= bv_index < len(views)):
            raise _ValidationError(f"成员 {name!r}: {label} 越界：bufferView 索引 {bv_index!r} 不存在")
        view = views[bv_index]
        stride = view.get("byteStride")
        span = _acc_span(acc)
        if stride is None:
            stride = span
        if span > stride:
            raise _ValidationError(
                f"成员 {name!r}: {label} 越界：元素宽度 {span} 超过视图 {bv_index} 的 byteStride {stride}")
        base_end = aoff + stride * (count - 1) + span
        view_end = view["byteOffset"] + view["byteLength"]
        if base_end > view_end:
            raise _ValidationError(
                f"成员 {name!r}: {label} 越界：需要 {base_end} 字节，"
                f"视图 {bv_index} 内仅 {view_end - view.get('byteOffset', 0)} 字节可用")

    if sparse is not None:
        if not isinstance(sparse, dict):
            raise _ValidationError(f"成员 {name!r}: {label} 的 sparse 无效：不是对象")
        scount = sparse.get("count")
        if not isinstance(scount, int) or not (0 < scount <= count):
            raise _ValidationError(
                f"成员 {name!r}: {label} 的 sparse 无效：count 须在 1..{count} 之间")
        s_indices = sparse.get("indices")
        s_values = sparse.get("values")
        if not isinstance(s_indices, dict) or not isinstance(s_values, dict):
            raise _ValidationError(f"成员 {name!r}: {label} 的 sparse 无效：缺少 indices/values")
        ict = s_indices.get("componentType")
        if ict not in UNSIGNED_INT_TYPES:
            raise _ValidationError(
                f"成员 {name!r}: {label} 的 sparse 下标无效：componentType 须为无符号整数")
        ibo = s_indices.get("byteOffset", 0)
        vbo = s_values.get("byteOffset", 0)
        if not isinstance(ibo, int) or ibo < 0 or not isinstance(vbo, int) or vbo < 0:
            raise _ValidationError(f"成员 {name!r}: {label} 的 sparse 无效：byteOffset 非法")
        for sub, sub_off, sub_len in (
            ("indices", ibo, COMPONENT_INFO[ict][1] * scount),
            ("values", vbo, _acc_span(acc) * scount),
        ):
            bv = s_indices["bufferView"] if sub == "indices" else s_values["bufferView"]
            if not isinstance(bv, int) or not (0 <= bv < len(views)):
                raise _ValidationError(
                    f"成员 {name!r}: {label} 的 sparse.{sub} 越界：bufferView 索引不存在")
            view = views[bv]
            if view.get("byteOffset", 0) + sub_off + sub_len > view["byteOffset"] + view["byteLength"]:
                raise _ValidationError(
                    f"成员 {name!r}: {label} 的 sparse.{sub} 越界：超出所属视图 {bv}")


def _view_absolute_span(gltf: dict, bv_index: int, acc_byte_offset: int,
                        span: int, count: int, stride: Optional[int]) -> tuple[int, int, int]:
    """返回 (BIN 绝对起始偏移, 每元素步长, 总字节数)。"""
    view = gltf["bufferViews"][bv_index]
    stride = stride if stride is not None else span
    start = view.get("byteOffset", 0) + acc_byte_offset
    return start, stride, stride * (count - 1) + span


def _iter_scalar_blocks(fd: int, start: int, comp_size: int, count: int,
                        bin_offset: int):
    """按块生成无符号整数标量序列（GLB 为小端，struct 直接解码），每次 yield 一个 list。"""
    need = comp_size * count
    fmt_char = {1: "B", 2: "H", 4: "I"}[comp_size]
    pos = 0
    while pos < need:
        size = min(READ_BLOCK, need - pos)
        raw = _pread(fd, size, bin_offset + start + pos)
        yield list(struct.unpack(f"<{size // comp_size}{fmt_char}", raw))
        pos += size


def _check_sparse_indices(fd: int, gltf: dict, sparse: dict, ai: int,
                          name: str, bin_offset: int) -> None:
    label = f"访问器 {ai} 的 sparse 下标"
    views = gltf.get("bufferViews") or []
    s_indices = sparse["indices"]
    bv = views[s_indices["bufferView"]]
    comp_size = COMPONENT_INFO[s_indices["componentType"]][1]
    start = bv.get("byteOffset", 0) + s_indices.get("byteOffset", 0)
    count = sparse["count"]
    limit = gltf["accessors"][ai]["count"]
    previous = -1
    for block in _iter_scalar_blocks(fd, start, comp_size, count, bin_offset):
        for value in block:
            if value <= previous:
                raise _ValidationError(
                    f"成员 {name!r}: {label} 无效：下标须严格递增，"
                    f"出现 {value} 紧随 {previous}")
            if value >= limit:
                raise _ValidationError(
                    f"成员 {name!r}: {label} 越界：下标 {value} 超出访问器元素数 {limit}")
            previous = value


# ---------------------------------------------------------------------------
# 网格图元
# ---------------------------------------------------------------------------


def _get_accessor_index(prim: dict, key: str, mi: int, pi: int,
                        name: str, accessors: list) -> int:
    value = prim.get(key)
    if not isinstance(value, int) or not (0 <= value < len(accessors)):
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：{key} 访问器索引 {value!r} 不存在")
    return value


def _check_primitive(fd: int, gltf: dict, prim: dict, mi: int, pi: int,
                     name: str, bin_offset: int,
                     checked_positions: set) -> None:
    if not isinstance(prim, dict):
        raise _ValidationError(f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：不是对象")
    mode = prim.get("mode", MODE_TRIANGLES)
    if mode != MODE_TRIANGLES:
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：仅支持三角形列表 (mode=4)，实际 mode={mode}")

    accessors = gltf.get("accessors") or []
    attrs = prim.get("attributes")
    if not isinstance(attrs, dict) or "POSITION" not in attrs:
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：缺少 POSITION 属性")
    pos_idx = _get_accessor_index(attrs, "POSITION", mi, pi, name, accessors)
    pos_acc = accessors[pos_idx]
    if pos_acc["componentType"] != FLOAT or pos_acc["type"] != "VEC3":
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 的 POSITION（访问器 {pos_idx}）"
            "必须是 FLOAT VEC3")
    vertex_count = pos_acc["count"]

    if pos_idx not in checked_positions:
        _check_position(fd, gltf, pos_acc, pos_idx, name, bin_offset)
        checked_positions.add(pos_idx)

    index_idx = prim.get("indices")
    if index_idx is None:
        if vertex_count % 3 != 0:
            raise _ValidationError(
                f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：无索引图元的顶点数 "
                f"{vertex_count} 不能被 3 整除，无法构成三角形")
        return

    if not isinstance(index_idx, int) or not (0 <= index_idx < len(accessors)):
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：索引访问器 {index_idx!r} 不存在")
    idx_acc = accessors[index_idx]
    if idx_acc["type"] != "SCALAR" or idx_acc["componentType"] not in UNSIGNED_INT_TYPES:
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 的索引（访问器 {index_idx}）"
            "必须是紧密排列的无符号整数标量 (UNSIGNED_BYTE/SHORT/INT)")
    if "sparse" in idx_acc:
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 的索引（访问器 {index_idx}）不允许稀疏覆盖")
    if "byteStride" in gltf["bufferViews"][idx_acc["bufferView"]]:
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 的索引（访问器 {index_idx}）必须紧密排列")
    index_count = idx_acc["count"]
    if index_count % 3 != 0:
        raise _ValidationError(
            f"成员 {name!r}: 网格 {mi} 图元 {pi} 无效：索引数 {index_count} 不能被 3 整除")

    _check_indices(fd, gltf, idx_acc, index_idx, vertex_count,
                   name, bin_offset, mi, pi)


def _check_position(fd: int, gltf: dict, acc: dict, ai: int,
                    name: str, bin_offset: int) -> None:
    label = f"POSITION 访问器 {ai}"
    count = acc["count"]
    bv_index = acc.get("bufferView")
    if bv_index is None:
        # 纯稀疏 POSITION：基值全部为零（有限），只需确认稀疏值块有限。
        sparse = acc["sparse"]
        view = gltf["bufferViews"][sparse["values"]["bufferView"]]
        start = view.get("byteOffset", 0) + sparse["values"].get("byteOffset", 0)
        _scan_floats(fd, start, 12, sparse["count"], bin_offset,
                     label, name, dense=True)
        return

    view = gltf["bufferViews"][bv_index]
    span = 12
    start, stride, _total = _view_absolute_span(
        gltf, bv_index, acc.get("byteOffset", 0), span, count,
        view.get("byteStride"))
    _scan_floats(fd, start, stride, count, bin_offset, label, name, dense=(stride == span))

    if "sparse" in acc:
        sparse = acc["sparse"]
        sview = gltf["bufferViews"][sparse["values"]["bufferView"]]
        sstart = sview.get("byteOffset", 0) + sparse["values"].get("byteOffset", 0)
        _scan_floats(fd, sstart, span, sparse["count"], bin_offset,
                     f"{label} 的 sparse 值", name, dense=True)


def _scan_floats(fd: int, start: int, stride: int, count: int,
                 bin_offset: int, label: str, name: str, dense: bool) -> None:
    """分块读取 VEC3 FLOAT 并检查有限性。dense 时可整块 unpack。"""
    if dense:
        need = stride * count
        pos = 0
        element_base = 0
        while pos < need:
            size = min(READ_BLOCK, need - pos)
            raw = _pread(fd, size, bin_offset + start + pos)
            values = struct.unpack(f"<{size // 4}f", raw)
            for j, value in enumerate(values):
                if value != value or value in (float("inf"), float("-inf")):
                    vertex = element_base + j // 3
                    raise _ValidationError(
                        f"成员 {name!r}: {label} 无效：顶点 {vertex} 含非有限坐标 {value}")
            element_base += size // 12
            pos += size
        return
    # 交错布局：按覆盖多个元素的大块读入，仅取每个元素的前 12 字节，
    # 避免逐元素系统调用
    element = 0
    while element < count:
        block_start = element * stride
        block_elems = max(1, READ_BLOCK // stride)
        block_elems = min(block_elems, count - element)
        size = (block_elems - 1) * stride + 12
        raw = _pread(fd, size, bin_offset + start + block_start)
        for k in range(block_elems):
            x, y, z = struct.unpack_from("<3f", raw, k * stride)
            vertex = element + k
            for axis, value in zip("xyz", (x, y, z)):
                if value != value or value in (float("inf"), float("-inf")):
                    raise _ValidationError(
                        f"成员 {name!r}: {label} 无效：顶点 {vertex} 的 "
                        f"{axis} 分量为非有限值 {value}")
        element += block_elems


def _check_indices(fd: int, gltf: dict, acc: dict, ai: int, vertex_count: int,
                   name: str, bin_offset: int, mi: int, pi: int) -> None:
    label = f"网格 {mi} 图元 {pi} 的索引访问器 {ai}"
    comp_size = COMPONENT_INFO[acc["componentType"]][1]
    view = gltf["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    offset = 0
    for block in _iter_scalar_blocks(fd, start, comp_size, count, bin_offset):
        bad = max(block)
        if bad >= vertex_count:
            # 定位第一个越界索引，给出成员级诊断
            for k, value in enumerate(block):
                if value >= vertex_count:
                    raise _ValidationError(
                        f"成员 {name!r}: {label} 越界：第 {offset + k} 个索引 {value} "
                        f"超出本图元 POSITION 范围 [0, {vertex_count})")
        offset += len(block)


# ---------------------------------------------------------------------------
# 命令行入口（便于手工验收）
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="逐成员验收 ZIP 交接包中的 GLB 2.0 文件")
    parser.add_argument("zip_path", help="交接 ZIP 文件路径")
    parser.add_argument("intake_dir", help="空的入库目录（不存在会创建）")
    args = parser.parse_args(argv)
    try:
        results = accept_package(args.zip_path, args.intake_dir)
    except PackageRejected as exc:
        print(f"REJECTED PACKAGE: {exc}")
        return 2
    for result in results:
        if result.accepted:
            print(f"OK    {result.name} -> {result.stored_path}")
        else:
            print(f"FAIL  {result.error}")
    return 0 if all(r.accepted for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
