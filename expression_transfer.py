#!/usr/bin/env python3
"""Transfer named morph-weight animation tracks between GLB 2.0 files.

The implementation is intentionally standard-library only and streams the
recipient's large BIN chunk.  Only the selected animation's time and weight
accessors are decoded and copied into the destination buffer.

Public entry point:

    transfer_expression_animation(donor_glb, recipient_glb,
                                  animation_name, output_glb)

The function is re-entrant: it keeps no module-level mutable state and uses
temporary files plus ``os.replace`` so a failed request never modifies an
existing destination.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator

GLB_MAGIC = b"glTF"
GLB_CONTAINER_VERSION = 2
CHUNK_TYPE_JSON = b"JSON"
CHUNK_TYPE_BIN = b"BIN\x00"

# glTF accessor.componentType values -> packed scalar byte size.
COMPONENT_SIZE: dict[int, int] = {
    5120: 1,  # BYTE
    5121: 1,  # UNSIGNED_BYTE
    5122: 2,  # SHORT
    5123: 2,  # UNSIGNED_SHORT
    5125: 4,  # UNSIGNED_INT
    5126: 4,  # FLOAT
}

# Sparse index component types.
SPARSE_INDEX_SIZE: dict[int, int] = {
    5121: 1,
    5123: 2,
    5125: 4,
}
SPARSE_INDEX_FORMAT: dict[int, str] = {
    5121: "<B",
    5123: "<H",
    5125: "<I",
}

FLOAT_COMPONENT_TYPE = 5126
INTERPOLATIONS = ("LINEAR", "STEP", "CUBICSPLINE")
_CHUNK_COPY_SIZE = 1024 * 1024


class ExpressionTransferError(ValueError):
    """A deterministic, context-rich transfer failure.

    The message always identifies the relevant file and, where possible, the
    GLB container chunk or accessor/bufferView.
    """

    def __init__(
        self,
        message: str,
        *,
        file: str | os.PathLike[str] | None = None,
        block: str | None = None,
        accessor: int | None = None,
        buffer_view: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.file = str(file) if file is not None else None
        self.block = block
        self.accessor = accessor
        self.buffer_view = buffer_view

    def __str__(self) -> str:
        context: list[str] = []
        if self.file is not None:
            context.append(f"文件 {self.file}")
        if self.block is not None:
            context.append(f"容器块/位置 {self.block}")
        if self.accessor is not None:
            context.append(f"访问器 #{self.accessor}")
        if self.buffer_view is not None:
            context.append(f"bufferView #{self.buffer_view}")
        if context:
            return "[" + "；".join(context) + "] " + self.message
        return self.message


@dataclass(frozen=True)
class PlannedWeightTrack:
    """One selected donor weights channel after name/permutation resolution."""

    channel_index: int
    sampler_index: int
    donor_node_index: int
    recipient_node_index: int
    node_name: str
    donor_mesh_index: int
    recipient_mesh_index: int
    donor_target_names: tuple[str, ...]
    recipient_target_names: tuple[str, ...]
    donor_to_recipient: tuple[int, ...]
    interpolation: str
    frame_count: int
    weight_count: int
    component_type: int
    normalized: bool
    time_min: float
    time_max: float
    time_payload: bytes
    weight_payload: bytes


@dataclass(frozen=True)
class TransferResult:
    output_path: str
    animation_name: str
    animation_index: int
    tracks: tuple[PlannedWeightTrack, ...]
    output_bytes: int

    def summary(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "animation_name": self.animation_name,
            "animation_index": self.animation_index,
            "track_count": len(self.tracks),
            "output_bytes": self.output_bytes,
            "tracks": [
                {
                    "node_name": track.node_name,
                    "recipient_node_index": track.recipient_node_index,
                    "interpolation": track.interpolation,
                    "frame_count": track.frame_count,
                    "morph_count": len(track.recipient_target_names),
                    "mapping": {
                        donor_name: track.recipient_target_names[
                            track.donor_to_recipient[j]
                        ]
                        for j, donor_name in enumerate(track.donor_target_names)
                    },
                }
                for track in self.tracks
            ],
        }


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _non_negative_int(value: Any, description: str, *, context: ExpressionTransferError) -> int:
    if not _is_real_int(value) or value < 0:
        raise ExpressionTransferError(
            f"{description} 必须是非负整数，实际为 {value!r}",
            file=context.file,
            block=context.block,
            accessor=context.accessor,
            buffer_view=context.buffer_view,
        )
    return value


def _positive_int(value: Any, description: str, *, context: ExpressionTransferError) -> int:
    if not _is_real_int(value) or value <= 0:
        raise ExpressionTransferError(
            f"{description} 必须是正整数，实际为 {value!r}",
            file=context.file,
            block=context.block,
            accessor=context.accessor,
            buffer_view=context.buffer_view,
        )
    return value


def _indexed_object(
    items: Any,
    index: Any,
    kind: str,
    *,
    file: str,
    accessor: int | None = None,
    buffer_view: int | None = None,
) -> dict[str, Any]:
    if not isinstance(items, list):
        raise ExpressionTransferError(
            f"glTF JSON 中缺少 {kind} 数组或其类型不是数组",
            file=file,
            block="JSON chunk",
            accessor=accessor,
            buffer_view=buffer_view,
        )
    if not _is_real_int(index) or index < 0 or index >= len(items):
        raise ExpressionTransferError(
            f"{kind} 索引 {index!r} 越界；数组长度为 {len(items)}",
            file=file,
            block="JSON references",
            accessor=accessor,
            buffer_view=buffer_view,
        )
    item = items[index]
    if not isinstance(item, dict):
        raise ExpressionTransferError(
            f"{kind}[{index}] 不是 JSON 对象",
            file=file,
            block="JSON chunk",
            accessor=accessor,
            buffer_view=buffer_view,
        )
    return item


def _contains_nonempty_extensions(value: Any) -> bool:
    if isinstance(value, dict):
        ext = value.get("extensions")
        if ext:
            return True
        return any(_contains_nonempty_extensions(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_nonempty_extensions(item) for item in value)
    return False


class GlbContainer:
    """A parsed GLB 2.0 container with the large BIN chunk left on disk."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.fh: BinaryIO | None = None
        self.json: dict[str, Any] | None = None
        self.bin_data_offset = 0
        self.bin_chunk_length = 0
        self.buffer_length = 0
        self.file_size = 0

    def close(self) -> None:
        if self.fh is not None:
            try:
                self.fh.close()
            finally:
                self.fh = None

    def __enter__(self) -> "GlbContainer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def read_exact(self, size: int, block: str, offset: int | None = None) -> bytes:
        if self.fh is None:
            raise RuntimeError("GlbContainer is not open")
        if offset is not None:
            self.fh.seek(offset)
        pieces = bytearray()
        remaining = size
        while remaining > 0:
            chunk = self.fh.read(remaining)
            if not chunk:
                raise ExpressionTransferError(
                    f"二进制块截断：请求 {size} 字节，仅能读到 {size - len(pieces)} 字节",
                    file=self.path,
                    block=block,
                )
            pieces.extend(chunk)
            remaining -= len(chunk)
        return bytes(pieces)

    def read_at(self, offset: int, size: int, block: str) -> bytes:
        if offset < 0 or size < 0:
            raise ExpressionTransferError(
                f"非法二进制读取范围 offset={offset}, size={size}",
                file=self.path,
                block=block,
            )
        return self.read_exact(size, block, offset)

    def _validate_json_descriptor(self) -> None:
        assert self.json is not None
        gltf = self.json
        asset = gltf.get("asset")
        if not isinstance(asset, dict) or asset.get("version") != "2.0":
            raise ExpressionTransferError(
                "仅支持 glTF/GLB 2.0；JSON asset.version 必须是字符串 \"2.0\"",
                file=self.path,
                block="JSON chunk / asset.version",
            )

        buffers = gltf.get("buffers")
        if not isinstance(buffers, list) or len(buffers) != 1:
            raise ExpressionTransferError(
                f"仅支持恰好一个内嵌 GLB 缓冲区的资产；当前 buffers={buffers!r}",
                file=self.path,
                block="JSON chunk / buffers",
            )
        buffer0 = buffers[0]
        if not isinstance(buffer0, dict):
            raise ExpressionTransferError(
                "buffers[0] 必须是 JSON 对象", file=self.path, block="JSON chunk / buffers[0]"
            )
        if buffer0.get("uri") is not None:
            raise ExpressionTransferError(
                "仅支持无外链、无 data URI 的单个内嵌 BIN 缓冲区；"
                f"buffers[0].uri={buffer0.get('uri')!r}",
                file=self.path,
                block="JSON chunk / buffers[0].uri",
            )
        byte_length = buffer0.get("byteLength")
        if not _is_real_int(byte_length) or byte_length < 0:
            raise ExpressionTransferError(
                f"buffers[0].byteLength 必须是非负整数，实际为 {byte_length!r}",
                file=self.path,
                block="JSON chunk / buffers[0].byteLength",
            )
        if byte_length > self.bin_chunk_length:
            raise ExpressionTransferError(
                f"buffers[0].byteLength={byte_length} 超过 BIN 块长度 "
                f"{self.bin_chunk_length}",
                file=self.path,
                block="BIN chunk / buffers[0].byteLength",
            )
        self.buffer_length = byte_length

        used = gltf.get("extensionsUsed")
        required = gltf.get("extensionsRequired")
        if used or required or _contains_nonempty_extensions(gltf):
            raise ExpressionTransferError(
                "仅支持不含扩展的 GLB 2.0 资产（extensionsUsed/extensionsRequired/extensions 非空）",
                file=self.path,
                block="JSON chunk / extensions",
            )

        buffer_views = gltf.get("bufferViews", [])
        if buffer_views is not None:
            if not isinstance(buffer_views, list):
                raise ExpressionTransferError(
                    "bufferViews 必须是数组", file=self.path, block="JSON / bufferViews"
                )
            for bv_index, bv in enumerate(buffer_views):
                if not isinstance(bv, dict):
                    raise ExpressionTransferError(
                        f"bufferViews[{bv_index}] 必须是对象",
                        file=self.path,
                        block=f"JSON / bufferViews[{bv_index}]",
                        buffer_view=bv_index,
                    )
                bv_offset = bv.get("byteOffset", 0)
                bv_length = bv.get("byteLength")
                if not _is_real_int(bv_offset) or bv_offset < 0:
                    raise ExpressionTransferError(
                        f"bufferViews[{bv_index}].byteOffset 必须是非负整数",
                        file=self.path,
                        block=f"bufferViews[{bv_index}].byteOffset",
                        buffer_view=bv_index,
                    )
                if not _is_real_int(bv_length) or bv_length <= 0:
                    raise ExpressionTransferError(
                        f"bufferViews[{bv_index}].byteLength 必须是正整数",
                        file=self.path,
                        block=f"bufferViews[{bv_index}].byteLength",
                        buffer_view=bv_index,
                    )
                if bv.get("buffer", 0) != 0:
                    raise ExpressionTransferError(
                        "仅支持单个内嵌 buffer 0；发现引用其他 buffer 的 bufferView",
                        file=self.path,
                        block=f"bufferViews[{bv_index}].buffer",
                        buffer_view=bv_index,
                    )
                if bv_offset + bv_length > self.buffer_length:
                    raise ExpressionTransferError(
                        f"bufferViews[{bv_index}] 范围 [{bv_offset}, {bv_offset + bv_length}) "
                        f"超出 buffer.byteLength={self.buffer_length}",
                        file=self.path,
                        block=f"bufferViews[{bv_index}] range",
                        buffer_view=bv_index,
                    )

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> "GlbContainer":
        container = cls(path)
        try:
            container.fh = open(container.path, "rb")
        except OSError as exc:
            raise ExpressionTransferError(
                f"无法打开 GLB 文件：{exc}", file=container.path, block="文件打开"
            ) from exc

        try:
            container.file_size = os.fstat(container.fh.fileno()).st_size
            header = container.read_exact(12, "GLB 12 字节文件头", 0)

            if header[:4] != GLB_MAGIC:
                raise ExpressionTransferError(
                    f"坏魔数：前 4 字节为 {header[:4]!r} (0x{struct.unpack('<I', header[:4])[0]:08X})，"
                    "应为 b'glTF' (0x46546C67)",
                    file=container.path,
                    block="GLB header magic",
                )
            version, declared_total = struct.unpack_from("<II", header, 4)
            if version != GLB_CONTAINER_VERSION:
                raise ExpressionTransferError(
                    f"不支持的 GLB 容器版本 {version}；仅支持版本 2",
                    file=container.path,
                    block="GLB header version",
                )
            if declared_total != container.file_size:
                raise ExpressionTransferError(
                    f"GLB 头声明总长度 {declared_total} 与实际文件大小 "
                    f"{container.file_size} 不一致",
                    file=container.path,
                    block="GLB header length",
                )

            position = 12
            chunk_number = 0
            have_json = False
            have_bin = False

            while position < container.file_size:
                if container.file_size - position < 8:
                    raise ExpressionTransferError(
                        f"块头截断：偏移 {position} 处剩余 {container.file_size - position} 字节，"
                        "不足 8 字节块头",
                        file=container.path,
                        block=f"chunk header #{chunk_number} @ {position}",
                    )

                chunk_header = container.read_exact(
                    8, f"chunk header #{chunk_number} @ {position}", position
                )
                chunk_length, chunk_type = struct.unpack("<I4s", chunk_header)
                data_start = position + 8
                data_end = data_start + chunk_length

                if data_end > container.file_size:
                    raise ExpressionTransferError(
                        f"块截断：chunk #{chunk_number} 类型 {chunk_type!r} 声明长度 "
                        f"{chunk_length}，数据范围 [{data_start}, {data_end}) 超出文件末尾 "
                        f"{container.file_size}",
                        file=container.path,
                        block=f"chunk #{chunk_number} {chunk_type.decode('ascii', 'replace')}",
                    )
                if chunk_length % 4 != 0:
                    raise ExpressionTransferError(
                        f"chunk #{chunk_number} 类型 {chunk_type!r} 的 chunkLength="
                        f"{chunk_length} 不是 4 的倍数",
                        file=container.path,
                        block=f"chunk #{chunk_number} {chunk_type!r} length",
                    )

                if chunk_number == 0 and chunk_type == CHUNK_TYPE_JSON:
                    if have_json:
                        raise ExpressionTransferError(
                            "存在多个 JSON 块", file=container.path, block="JSON chunk"
                        )
                    raw_json = container.read_exact(
                        chunk_length,
                        f"JSON chunk #{chunk_number} @ {data_start}, length={chunk_length}",
                        data_start,
                    )
                    try:
                        text = raw_json.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ExpressionTransferError(
                            f"JSON 块不是合法 UTF-8：{exc}",
                            file=container.path,
                            block=f"JSON chunk @ {data_start}",
                        ) from exc
                    try:
                        gltf_json = json.loads(
                            text,
                            parse_constant=_reject_json_constant,
                            object_pairs_hook=_no_duplicate_json_keys,
                        )
                    except (json.JSONDecodeError, ValueError) as exc:
                        raise ExpressionTransferError(
                            f"JSON 块畸形，无法解析：{exc}",
                            file=container.path,
                            block=f"JSON chunk @ {data_start}",
                        ) from exc
                    if not isinstance(gltf_json, dict):
                        raise ExpressionTransferError(
                            "GLB JSON 根必须是对象",
                            file=container.path,
                            block="JSON chunk root",
                        )
                    container.json = gltf_json
                    have_json = True

                elif chunk_number == 1 and chunk_type == CHUNK_TYPE_BIN:
                    if have_bin:
                        raise ExpressionTransferError(
                            "存在多个 BIN 块", file=container.path, block="BIN chunk"
                        )
                    container.bin_data_offset = data_start
                    container.bin_chunk_length = chunk_length
                    have_bin = True

                else:
                    raise ExpressionTransferError(
                        "本接口仅支持标准 GLB 2.0 的第一个 JSON 块和第二个 BIN 块；"
                        f"在 chunk #{chunk_number} 遇到类型 {chunk_type!r}",
                        file=container.path,
                        block=f"chunk #{chunk_number} {chunk_type!r}",
                    )

                position = data_end
                chunk_number += 1

            if not have_json:
                raise ExpressionTransferError(
                    "GLB 缺少第一个 JSON 块", file=container.path, block="chunks"
                )
            if not have_bin:
                raise ExpressionTransferError(
                    "GLB 缺少第二个 BIN 块", file=container.path, block="BIN chunk"
                )

            container._validate_json_descriptor()
            return container

        except ExpressionTransferError:
            container.close()
            raise
        except OSError as exc:
            container.close()
            raise ExpressionTransferError(
                f"读取 GLB 容器时发生 I/O 错误：{exc}",
                file=container.path,
                block="container I/O",
            ) from exc
        except Exception as exc:  # Defensive boundary: API always raises TransferError.
            container.close()
            raise ExpressionTransferError(
                f"GLB 容器解析失败：{type(exc).__name__}: {exc}",
                file=container.path,
                block="container",
            ) from exc


def _resolve_buffer_view(
    glb: GlbContainer,
    buffer_view_index: Any,
    *,
    accessor_index: int | None,
    block_label: str,
    require_tight_animation_view: bool = False,
) -> tuple[dict[str, Any], int, int, int]:
    assert glb.json is not None
    bv = _indexed_object(
        glb.json.get("bufferViews"),
        buffer_view_index,
        "bufferView",
        file=str(glb.path),
        accessor=accessor_index,
    )
    context = ExpressionTransferError(
        block_label,
        file=glb.path,
        accessor=accessor_index,
        buffer_view=buffer_view_index if _is_real_int(buffer_view_index) else None,
    )
    buffer_index = bv.get("buffer", 0)
    if buffer_index != 0:
        raise ExpressionTransferError(
            f"仅支持单个内嵌 buffer 0，但 bufferView 引用了 buffer {buffer_index!r}",
            file=glb.path,
            block=block_label,
            accessor=accessor_index,
            buffer_view=buffer_view_index if _is_real_int(buffer_view_index) else None,
        )

    byte_offset = _non_negative_int(
        bv.get("byteOffset", 0), "bufferView.byteOffset", context=context
    )
    byte_length = _non_negative_int(
        bv.get("byteLength"), "bufferView.byteLength", context=context
    )
    if byte_length == 0:
        raise ExpressionTransferError(
            "bufferView.byteLength 必须大于 0",
            file=glb.path,
            block=block_label,
            accessor=accessor_index,
            buffer_view=buffer_view_index,
        )
    if byte_offset + byte_length > glb.buffer_length:
        raise ExpressionTransferError(
            f"bufferView 范围 [{byte_offset}, {byte_offset + byte_length}) 超出 "
            f"buffer.byteLength={glb.buffer_length}",
            file=glb.path,
            block=block_label,
            accessor=accessor_index,
            buffer_view=buffer_view_index,
        )

    if require_tight_animation_view:
        if bv.get("byteStride") is not None:
            raise ExpressionTransferError(
                "所选动画访问器直接引用的 bufferView 不允许定义 byteStride",
                file=glb.path,
                block=block_label,
                accessor=accessor_index,
                buffer_view=buffer_view_index,
            )
        if bv.get("target") is not None:
            raise ExpressionTransferError(
                "所选动画访问器直接引用的 bufferView 不允许定义 target",
                file=glb.path,
                block=block_label,
                accessor=accessor_index,
                buffer_view=buffer_view_index,
            )

    absolute_start = glb.bin_data_offset + byte_offset
    return bv, byte_offset, byte_length, absolute_start


def _read_tightly_packed(
    glb: GlbContainer,
    buffer_view_index: Any,
    byte_offset: Any,
    element_count: int,
    element_size: int,
    *,
    accessor_index: int | None,
    block_label: str,
    alignment_size: int | None = None,
) -> bytes:
    bv, bv_offset, bv_length, absolute_bv_start = _resolve_buffer_view(
        glb,
        buffer_view_index,
        accessor_index=accessor_index,
        block_label=block_label,
        require_tight_animation_view=True,
    )
    offset = _non_negative_int(
        byte_offset,
        f"{block_label}.byteOffset",
        context=ExpressionTransferError(
            block_label, file=glb.path, accessor=accessor_index
        ),
    )
    length = element_count * element_size
    end_in_bv = offset + length
    if end_in_bv > bv_length:
        raise ExpressionTransferError(
            f"访问范围越界：需要读取 [{offset}, {end_in_bv})，但 bufferView "
            f"#{buffer_view_index} 的 byteLength={bv_length}",
            file=glb.path,
            block=block_label,
            accessor=accessor_index,
            buffer_view=buffer_view_index if _is_real_int(buffer_view_index) else None,
        )
    align = alignment_size or element_size
    if bv_offset % align != 0 or offset % align != 0:
        raise ExpressionTransferError(
            f"二进制偏移未按组件大小 {align} 对齐：bufferView.byteOffset={bv_offset}, "
            f"accessor/子对象 byteOffset={offset}",
            file=glb.path,
            block=block_label,
            accessor=accessor_index,
            buffer_view=buffer_view_index if _is_real_int(buffer_view_index) else None,
        )
    return glb.read_at(
        absolute_bv_start + offset,
        length,
        f"{block_label} @ file offset {absolute_bv_start + offset}, {length} bytes",
    )


def _iter_unsigned(raw: bytes, component_type: int) -> Iterator[int]:
    fmt = SPARSE_INDEX_FORMAT[component_type]
    for (value,) in struct.iter_unpack(fmt, raw):
        yield value


def _read_scalar_accessor_dense(
    glb: GlbContainer, accessor_index: int, role: str
) -> tuple[bytes, int, bool, int]:
    """Return the fully expanded packed scalar samples for one SCALAR accessor."""
    assert glb.json is not None
    accessor = _indexed_object(
        glb.json.get("accessors"),
        accessor_index,
        "accessor",
        file=str(glb.path),
    )
    if accessor.get("type") != "SCALAR":
        raise ExpressionTransferError(
            f"{role} 轨道形状不符：accessor.type={accessor.get('type')!r}，"
            "表情权重/时间轨道必须是 SCALAR",
            file=glb.path,
            block=f"{role} accessor shape",
            accessor=accessor_index,
        )

    component_type = accessor.get("componentType")
    if component_type not in COMPONENT_SIZE:
        raise ExpressionTransferError(
            f"{role} 使用了不支持的 componentType={component_type!r}",
            file=glb.path,
            block=f"{role} accessor componentType",
            accessor=accessor_index,
        )
    component_size = COMPONENT_SIZE[component_type]
    count = _positive_int(
        accessor.get("count"),
        f"{role} accessor.count",
        context=ExpressionTransferError(
            f"{role} accessor", file=glb.path, accessor=accessor_index
        ),
    )

    sparse = accessor.get("sparse")
    if sparse is None:
        bv_index = accessor.get("bufferView")
        if bv_index is None:
            raise ExpressionTransferError(
                "普通访问器缺少 bufferView",
                file=glb.path,
                block=f"{role} accessor.bufferView",
                accessor=accessor_index,
            )
        raw = _read_tightly_packed(
            glb,
            bv_index,
            accessor.get("byteOffset", 0),
            count,
            component_size,
            accessor_index=accessor_index,
            block_label=f"{role} 普通访问器",
            alignment_size=component_size,
        )
        return raw, component_type, bool(accessor.get("normalized", False)), count

    if not isinstance(sparse, dict):
        raise ExpressionTransferError(
            "accessor.sparse 必须是对象",
            file=glb.path,
            block=f"{role} sparse",
            accessor=accessor_index,
        )

    dense = bytearray(count * component_size)

    # A sparse accessor may omit its own bufferView; absent base data is zero.
    if accessor.get("bufferView") is not None:
        base = _read_tightly_packed(
            glb,
            accessor.get("bufferView"),
            accessor.get("byteOffset", 0),
            count,
            component_size,
            accessor_index=accessor_index,
            block_label=f"{role} sparse 基础数据",
            alignment_size=component_size,
        )
        dense[:] = base
    elif accessor.get("byteOffset") is not None:
        raise ExpressionTransferError(
            "accessor 未引用 bufferView 时不得定义 byteOffset",
            file=glb.path,
            block=f"{role} accessor.byteOffset",
            accessor=accessor_index,
        )

    sparse_count = _positive_int(
        sparse.get("count"),
        "sparse.count",
        context=ExpressionTransferError(
            f"{role} sparse", file=glb.path, accessor=accessor_index
        ),
    )
    if sparse_count > count:
        raise ExpressionTransferError(
            f"稀疏下标数量 sparse.count={sparse_count} 超过 accessor.count={count}",
            file=glb.path,
            block=f"{role} sparse.count",
            accessor=accessor_index,
        )

    indices_obj = sparse.get("indices")
    values_obj = sparse.get("values")
    if not isinstance(indices_obj, dict) or not isinstance(values_obj, dict):
        raise ExpressionTransferError(
            "sparse.indices 和 sparse.values 必须都是对象",
            file=glb.path,
            block=f"{role} sparse structure",
            accessor=accessor_index,
        )

    index_component_type = indices_obj.get("componentType")
    if index_component_type not in SPARSE_INDEX_SIZE:
        raise ExpressionTransferError(
            f"稀疏下标 componentType={index_component_type!r} 不受支持；"
            "只允许 5121/5123/5125",
            file=glb.path,
            block=f"{role} sparse.indices.componentType",
            accessor=accessor_index,
        )
    index_size = SPARSE_INDEX_SIZE[index_component_type]
    index_raw = _read_tightly_packed(
        glb,
        indices_obj.get("bufferView"),
        indices_obj.get("byteOffset", 0),
        sparse_count,
        index_size,
        accessor_index=accessor_index,
        block_label=f"{role} sparse.indices",
        alignment_size=index_size,
    )

    previous_index = -1
    for position, index in enumerate(_iter_unsigned(index_raw, index_component_type)):
        if index >= count:
            raise ExpressionTransferError(
                f"稀疏下标越界：第 {position} 个下标={index}，"
                f"但 accessor.count={count}",
                file=glb.path,
                block=f"{role} sparse.indices @ entry {position}",
                accessor=accessor_index,
            )
        if position > 0 and index <= previous_index:
            raise ExpressionTransferError(
                f"稀疏下标重复或未严格递增：第 {position - 1} 个={previous_index}，"
                f"第 {position} 个={index}",
                file=glb.path,
                block=f"{role} sparse.indices @ entry {position}",
                accessor=accessor_index,
            )
        previous_index = index

    value_raw = _read_tightly_packed(
        glb,
        values_obj.get("bufferView"),
        values_obj.get("byteOffset", 0),
        sparse_count,
        component_size,
        accessor_index=accessor_index,
        block_label=f"{role} sparse.values",
        alignment_size=component_size,
    )

    for position, index in enumerate(_iter_unsigned(index_raw, index_component_type)):
        destination = index * component_size
        source = position * component_size
        dense[destination : destination + component_size] = value_raw[
            source : source + component_size
        ]

    return bytes(dense), component_type, bool(accessor.get("normalized", False)), count


def _ensure_finite_float_samples(raw: bytes, *, file: str, accessor_index: int, role: str) -> None:
    if len(raw) % 4 != 0:
        raise ExpressionTransferError(
            f"{role} FLOAT 样本字节长度 {len(raw)} 不是 4 的倍数",
            file=file,
            block=f"{role} accessor #{accessor_index} data",
            accessor=accessor_index,
        )
    for sample_index, (value,) in enumerate(struct.iter_unpack("<f", raw)):
        if not math.isfinite(value):
            raise ExpressionTransferError(
                f"{role} 样本含非有限值（NaN/Infinity）：sample={sample_index}, value={value!r}",
                file=file,
                block=f"{role} accessor #{accessor_index} data",
                accessor=accessor_index,
            )


def _validate_time_axis(
    time_raw: bytes, *, file: str, accessor_index: int
) -> tuple[float, float]:
    if len(time_raw) % 4 != 0:
        raise ExpressionTransferError(
            f"时间访问器字节长度 {len(time_raw)} 不是 float32 的倍数",
            file=file,
            block=f"time accessor #{accessor_index} data",
            accessor=accessor_index,
        )
    first: float | None = None
    last: float | None = None
    previous: float | None = None
    for sample_index, (timestamp,) in enumerate(struct.iter_unpack("<f", time_raw)):
        if not math.isfinite(timestamp):
            raise ExpressionTransferError(
                f"时间轴含非有限值：time[{sample_index}]={timestamp!r}",
                file=file,
                block=f"time accessor #{accessor_index} data",
                accessor=accessor_index,
            )
        if timestamp < 0.0:
            raise ExpressionTransferError(
                f"时间轴含负值：time[{sample_index}]={timestamp!r}",
                file=file,
                block=f"time accessor #{accessor_index} data",
                accessor=accessor_index,
            )
        if previous is not None and timestamp <= previous:
            raise ExpressionTransferError(
                "时间轴未严格递增："
                f"time[{sample_index - 1}]={previous!r}, time[{sample_index}]={timestamp!r}",
                file=file,
                block=f"time accessor #{accessor_index} data",
                accessor=accessor_index,
            )
        if first is None:
            first = timestamp
        last = timestamp
        previous = timestamp
    assert first is not None and last is not None
    return first, last


def _target_names(mesh: dict[str, Any], *, file: str, mesh_index: int, node_name: str) -> list[str]:
    extras = mesh.get("extras")
    if not isinstance(extras, dict) or "targetNames" not in extras:
        raise ExpressionTransferError(
            f"部位节点 {node_name!r} 的网格 mesh[{mesh_index}] 缺少 "
            "extras.targetNames，无法按形变名匹配",
            file=file,
            block=f"nodes/meshes/mesh[{mesh_index}].extras.targetNames",
        )
    names = extras.get("targetNames")
    if not isinstance(names, list) or not names:
        raise ExpressionTransferError(
            f"mesh[{mesh_index}].extras.targetNames 必须是非空字符串数组",
            file=file,
            block=f"mesh[{mesh_index}].extras.targetNames",
        )
    seen: set[str] = set()
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name:
            raise ExpressionTransferError(
                f"mesh[{mesh_index}].targetNames[{index}] 缺名或不是非空字符串：{name!r}",
                file=file,
                block=f"mesh[{mesh_index}].extras.targetNames[{index}]",
            )
        if name in seen:
            raise ExpressionTransferError(
                f"mesh[{mesh_index}].extras.targetNames 存在重名形变 {name!r} "
                f"(index {index})",
                file=file,
                block=f"mesh[{mesh_index}].extras.targetNames",
            )
        seen.add(name)
    return names


def _node_name_map(nodes: Any, *, file: str) -> dict[str, list[int]]:
    if not isinstance(nodes, list):
        raise ExpressionTransferError("glTF JSON 缺少 nodes 数组", file=file, block="JSON / nodes")
    mapping: dict[str, list[int]] = {}
    for index, node in enumerate(nodes):
        if isinstance(node, dict) and isinstance(node.get("name"), str) and node["name"]:
            mapping.setdefault(node["name"], []).append(index)
    return mapping


def _validate_mesh_target_count(
    mesh: dict[str, Any], target_count: int, *, file: str, mesh_index: int
) -> None:
    primitives = mesh.get("primitives")
    if not isinstance(primitives, list):
        raise ExpressionTransferError(
            f"mesh[{mesh_index}] 缺少 primitives 数组", file=file, block=f"mesh[{mesh_index}].primitives"
        )
    for primitive_index, primitive in enumerate(primitives):
        if not isinstance(primitive, dict):
            continue
        targets = primitive.get("targets")
        if isinstance(targets, list) and targets and len(targets) != target_count:
            raise ExpressionTransferError(
                f"mesh[{mesh_index}].primitives[{primitive_index}].targets 数量 "
                f"{len(targets)} 与 extras.targetNames 数量 {target_count} 不符",
                file=file,
                block=f"mesh[{mesh_index}].primitives[{primitive_index}].targets",
            )


def _permute_weight_payload(
    raw: bytes,
    *,
    component_size: int,
    frame_count: int,
    morph_count: int,
    interpolation: str,
    donor_to_recipient: Sequence[int],
) -> bytearray:
    """Permute every donor morph block into recipient target-name order."""
    if interpolation == "CUBICSPLINE":
        segment_count = 3
        expected_count = frame_count * segment_count * morph_count
    else:
        segment_count = 1
        expected_count = frame_count * morph_count
    if len(raw) != expected_count * component_size:
        raise ExpressionTransferError(
            f"内部错误/形状校验失败：展开权重字节数 {len(raw)} 与预期 "
            f"{expected_count * component_size} 不符",
            block="weight permutation",
        )

    output = bytearray(len(raw))
    block_morph_stride = morph_count
    for frame in range(frame_count):
        for segment in range(segment_count):
            base = frame * (segment_count * morph_count) + segment * morph_count
            for donor_component in range(morph_count):
                recipient_component = donor_to_recipient[donor_component]
                old_element = base + donor_component
                new_element = base + recipient_component
                old_start = old_element * component_size
                new_start = new_element * component_size
                output[new_start : new_start + component_size] = raw[
                    old_start : old_start + component_size
                ]
    return output


def _plan_tracks(
    donor: GlbContainer,
    recipient: GlbContainer,
    animation_name: str,
) -> tuple[int, list[PlannedWeightTrack]]:
    assert donor.json is not None and recipient.json is not None
    d_json = donor.json
    r_json = recipient.json
    donor_file = str(donor.path)
    recipient_file = str(recipient.path)

    donor_animations = d_json.get("animations")
    if not isinstance(donor_animations, list):
        raise ExpressionTransferError(
            "供体 GLB 缺少 animations 数组", file=donor_file, block="JSON / animations"
        )
    donor_matches = [
        index
        for index, animation in enumerate(donor_animations)
        if isinstance(animation, dict) and animation.get("name") == animation_name
    ]
    if not donor_matches:
        available = [
            animation.get("name")
            for animation in donor_animations
            if isinstance(animation, dict) and isinstance(animation.get("name"), str)
        ]
        raise ExpressionTransferError(
            f"供体模型中找不到名为 {animation_name!r} 的动作；可用动作: {available!r}",
            file=donor_file,
            block="JSON / animations",
        )
    if len(donor_matches) > 1:
        raise ExpressionTransferError(
            f"供体模型中存在 {len(donor_matches)} 个名为 {animation_name!r} 的动作，"
            "无法唯一选择",
            file=donor_file,
            block="JSON / animations",
        )
    donor_animation_index = donor_matches[0]
    donor_animation = donor_animations[donor_animation_index]

    recipient_animations = r_json.get("animations")
    if recipient_animations is not None and not isinstance(recipient_animations, list):
        raise ExpressionTransferError(
            "接收模型 animations 字段类型不是数组",
            file=recipient_file,
            block="JSON / animations",
        )
    if isinstance(recipient_animations, list):
        for index, animation in enumerate(recipient_animations):
            if isinstance(animation, dict) and animation.get("name") == animation_name:
                raise ExpressionTransferError(
                    f"接收模型已存在同名动作 {animation_name!r} (animations[{index}])；"
                    "为避免覆盖或产生歧义，接口拒绝继续",
                    file=recipient_file,
                    block=f"JSON / animations[{index}].name",
                )

    channels = donor_animation.get("channels")
    if not isinstance(channels, list) or not channels:
        raise ExpressionTransferError(
            f"供体动作 {animation_name!r} 没有 channels，因而没有 weights 轨道",
            file=donor_file,
            block=f"animations[{donor_animation_index}].channels",
        )

    weight_channel_entries: list[tuple[int, dict[str, Any]]] = []
    for channel_index, channel in enumerate(channels):
        if not isinstance(channel, dict):
            continue
        target = channel.get("target")
        if isinstance(target, dict) and target.get("path") == "weights":
            weight_channel_entries.append((channel_index, channel))

    if not weight_channel_entries:
        raise ExpressionTransferError(
            f"供体动作 {animation_name!r} 所选动作没有 weights 轨道"
            "（其他 translation/rotation/scale 轨道不会移植）",
            file=donor_file,
            block=f"animations[{donor_animation_index}].channels",
        )

    donor_node_names = _node_name_map(d_json.get("nodes"), file=donor_file)
    recipient_node_names = _node_name_map(r_json.get("nodes"), file=recipient_file)
    donor_meshes = d_json.get("meshes")
    recipient_meshes = r_json.get("meshes")

    planned: list[PlannedWeightTrack] = []
    seen_donor_targets: set[tuple[int, str]] = set()

    for channel_index, channel in weight_channel_entries:
        target = channel["target"]
        assert isinstance(target, dict)
        donor_node_index = target.get("node")
        donor_node = _indexed_object(
            d_json.get("nodes"), donor_node_index, "node", file=donor_file
        )

        node_name = donor_node.get("name")
        if not isinstance(node_name, str) or not node_name:
            raise ExpressionTransferError(
                f"供体 weights 通道 channel[{channel_index}] 目标节点缺少非空 name，"
                "无法按节点名匹配接收部位",
                file=donor_file,
                block=f"animations[{donor_animation_index}].channels[{channel_index}]"
                ".target.node / nodes",
            )

        donor_name_indices = donor_node_names.get(node_name, [])
        if len(donor_name_indices) != 1 or donor_name_indices[0] != donor_node_index:
            raise ExpressionTransferError(
                f"供体节点名 {node_name!r} 不唯一或与通道目标不一致；匹配要求参与节点名唯一",
                file=donor_file,
                block=f"nodes / name={node_name!r}",
            )

        recipient_indices = recipient_node_names.get(node_name, [])
        if not recipient_indices:
            raise ExpressionTransferError(
                f"找不到对应部位：接收模型中没有名为 {node_name!r} 的节点"
                f"（供体 channel[{channel_index}] -> node[{donor_node_index}]）",
                file=recipient_file,
                block=f"nodes / name={node_name!r}",
            )
        if len(recipient_indices) > 1:
            raise ExpressionTransferError(
                f"接收模型中部位节点名 {node_name!r} 重名，对应节点索引为 "
                f"{recipient_indices}；按名称匹配要求唯一",
                file=recipient_file,
                block=f"nodes / name={node_name!r}",
            )
        recipient_node_index = recipient_indices[0]
        recipient_node = _indexed_object(
            r_json.get("nodes"), recipient_node_index, "node", file=recipient_file
        )

        donor_mesh_index = donor_node.get("mesh")
        recipient_mesh_index = recipient_node.get("mesh")
        donor_mesh = _indexed_object(
            donor_meshes, donor_mesh_index, "mesh", file=donor_file
        )
        recipient_mesh = _indexed_object(
            recipient_meshes, recipient_mesh_index, "mesh", file=recipient_file
        )

        donor_names = _target_names(
            donor_mesh,
            file=donor_file,
            mesh_index=donor_mesh_index if _is_real_int(donor_mesh_index) else -1,
            node_name=node_name,
        )
        recipient_names = _target_names(
            recipient_mesh,
            file=recipient_file,
            mesh_index=recipient_mesh_index if _is_real_int(recipient_mesh_index) else -1,
            node_name=node_name,
        )
        donor_set = set(donor_names)
        recipient_set = set(recipient_names)
        if donor_set != recipient_set:
            only_donor = [name for name in donor_names if name not in recipient_set]
            only_recipient = [name for name in recipient_names if name not in donor_set]
            raise ExpressionTransferError(
                f"部位 {node_name!r} 的形变名称集合不同：供体独有={only_donor!r}，"
                f"接收独有={only_recipient!r}；两边集合必须相同且仅排列可不同",
                file=donor_file,
                block=f"mesh[{donor_mesh_index}].extras.targetNames vs "
                f"recipient mesh[{recipient_mesh_index}]",
            )

        recipient_position = {name: i for i, name in enumerate(recipient_names)}
        donor_to_recipient = tuple(recipient_position[name] for name in donor_names)

        _validate_mesh_target_count(
            donor_mesh, len(donor_names), file=donor_file,
            mesh_index=donor_mesh_index if _is_real_int(donor_mesh_index) else -1,
        )
        _validate_mesh_target_count(
            recipient_mesh, len(recipient_names), file=recipient_file,
            mesh_index=recipient_mesh_index if _is_real_int(recipient_mesh_index) else -1,
        )

        target_key = (donor_node_index, "weights")
        if target_key in seen_donor_targets:
            raise ExpressionTransferError(
                f"供体动作中节点 {donor_node_index} ({node_name!r}) 的 weights 目标重复；"
                "一个动画内同一属性只能有一个通道",
                file=donor_file,
                block=f"animations[{donor_animation_index}].channels[{channel_index}]",
            )
        seen_donor_targets.add(target_key)

        sampler_index = channel.get("sampler")
        samplers = donor_animation.get("samplers")
        sampler = _indexed_object(
            samplers,
            sampler_index,
            f"animations[{donor_animation_index}].samplers",
            file=donor_file,
        )
        interpolation = sampler.get("interpolation", "LINEAR")
        if interpolation not in INTERPOLATIONS:
            raise ExpressionTransferError(
                f"不支持的插值 {interpolation!r}；仅保留 LINEAR/STEP/CUBICSPLINE",
                file=donor_file,
                block=f"animations[{donor_animation_index}].samplers[{sampler_index}]"
                ".interpolation",
            )

        input_accessor_index = sampler.get("input")
        output_accessor_index = sampler.get("output")
        time_raw, time_ct, _, frame_count = _read_scalar_accessor_dense(
            donor, input_accessor_index, "时间轴(input)"
        )
        if time_ct != FLOAT_COMPONENT_TYPE:
            raise ExpressionTransferError(
                "动画时间输入访问器 componentType 必须是 FLOAT(5126)",
                file=donor_file,
                block="time input accessor.componentType",
                accessor=input_accessor_index if _is_real_int(input_accessor_index) else None,
            )
        time_min, time_max = _validate_time_axis(
            time_raw,
            file=donor_file,
            accessor_index=input_accessor_index if _is_real_int(input_accessor_index) else -1,
        )

        morph_count = len(donor_names)
        if interpolation == "CUBICSPLINE":
            expected_weight_count = frame_count * 3 * morph_count
        else:
            expected_weight_count = frame_count * morph_count

        output_accessor_for_shape = _indexed_object(
            d_json.get("accessors"),
            output_accessor_index,
            "accessor",
            file=donor_file,
        )
        output_accessor_index_value = (
            output_accessor_index if _is_real_int(output_accessor_index) else None
        )
        if output_accessor_for_shape.get("type") != "SCALAR":
            raise ExpressionTransferError(
                "所选轨道样本数与轨道形状不符：表情权重 accessor.type="
                f"{output_accessor_for_shape.get('type')!r}，期望 SCALAR",
                file=donor_file,
                block="weight output accessor.type",
                accessor=output_accessor_index_value,
            )
        declared_weight_count = output_accessor_for_shape.get("count")
        if (
            not _is_real_int(declared_weight_count)
            or declared_weight_count <= 0
            or declared_weight_count != expected_weight_count
        ):
            raise ExpressionTransferError(
                "所选轨道样本数与轨道形状不符："
                f"interpolation={interpolation}, frames={frame_count}, morphs={morph_count}；"
                f"权重 accessor.count={declared_weight_count!r}，期望 {expected_weight_count}"
                "（CUBICSPLINE 每个关键帧含入切线/值/出切线三块）",
                file=donor_file,
                block="weight output accessor.count",
                accessor=output_accessor_index_value,
            )

        weight_raw, weight_ct, normalized, weight_count = _read_scalar_accessor_dense(
            donor, output_accessor_index, "表情权重(output)"
        )
        if weight_ct == FLOAT_COMPONENT_TYPE:
            _ensure_finite_float_samples(
                weight_raw,
                file=donor_file,
                accessor_index=output_accessor_index_value if output_accessor_index_value is not None else -1,
                role="表情权重(output)",
            )

        if weight_count != expected_weight_count:
            raise ExpressionTransferError(
                "所选轨道展开样本数与轨道形状不符："
                f"interpolation={interpolation}, frames={frame_count}, morphs={morph_count}；"
                f"权重 accessor.count={weight_count}，期望 {expected_weight_count}",
                file=donor_file,
                block="weight output accessor.count",
                accessor=output_accessor_index_value,
            )

        component_size = COMPONENT_SIZE[weight_ct]
        permuted = _permute_weight_payload(
            weight_raw,
            component_size=component_size,
            frame_count=frame_count,
            morph_count=morph_count,
            interpolation=interpolation,
            donor_to_recipient=donor_to_recipient,
        )

        planned.append(
            PlannedWeightTrack(
                channel_index=channel_index,
                sampler_index=sampler_index if _is_real_int(sampler_index) else -1,
                donor_node_index=donor_node_index if _is_real_int(donor_node_index) else -1,
                recipient_node_index=recipient_node_index,
                node_name=node_name,
                donor_mesh_index=donor_mesh_index if _is_real_int(donor_mesh_index) else -1,
                recipient_mesh_index=recipient_mesh_index
                if _is_real_int(recipient_mesh_index) else -1,
                donor_target_names=tuple(donor_names),
                recipient_target_names=tuple(recipient_names),
                donor_to_recipient=donor_to_recipient,
                interpolation=interpolation,
                frame_count=frame_count,
                weight_count=weight_count,
                component_type=weight_ct,
                normalized=normalized,
                time_min=time_min,
                time_max=time_max,
                time_payload=time_raw,
                weight_payload=bytes(permuted),
            )
        )

    return donor_animation_index, planned


def _build_output_glb(
    recipient: GlbContainer,
    animation_name: str,
    donor_animation_index: int,
    tracks: Sequence[PlannedWeightTrack],
    output_path: Path,
    verify: bool,
) -> int:
    assert recipient.json is not None
    gltf = recipient.json

    accessors = gltf.setdefault("accessors", [])
    buffer_views = gltf.setdefault("bufferViews", [])
    animations = gltf.setdefault("animations", [])
    if not isinstance(accessors, list) or not isinstance(buffer_views, list) or not isinstance(animations, list):
        raise ExpressionTransferError(
            "接收模型的 accessors/bufferViews/animations 必须是数组",
            file=recipient.path,
            block="JSON root arrays",
        )
    buffers = gltf.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1 or not isinstance(buffers[0], dict):
        raise ExpressionTransferError(
            "接收模型必须有且仅有一个内嵌 buffers[0]",
            file=recipient.path,
            block="JSON / buffers",
        )
    buffer0 = buffers[0]
    old_buffer_length = recipient.buffer_length

    tail = bytearray()

    def append_payload(payload: bytes) -> int:
        absolute_offset = old_buffer_length + len(tail)
        aligned_offset = (absolute_offset + 3) & ~3
        padding = aligned_offset - absolute_offset
        if padding:
            tail.extend(b"\0" * padding)
        offset = old_buffer_length + len(tail)
        tail.extend(payload)
        return offset

    new_samplers: list[dict[str, Any]] = []
    new_channels: list[dict[str, Any]] = []
    track_metadata_for_verify: list[tuple[PlannedWeightTrack, int, int, int, int]] = []

    for track in tracks:
        time_offset = append_payload(track.time_payload)
        weight_offset = append_payload(track.weight_payload)

        time_bv_index = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": time_offset,
                "byteLength": len(track.time_payload),
                "name": f"{animation_name}::{track.node_name}::time",
            }
        )
        weight_bv_index = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": weight_offset,
                "byteLength": len(track.weight_payload),
                "name": f"{animation_name}::{track.node_name}::weights",
            }
        )

        time_accessor_index = len(accessors)
        time_accessor = {
            "bufferView": time_bv_index,
            "byteOffset": 0,
            "componentType": FLOAT_COMPONENT_TYPE,
            "count": track.frame_count,
            "type": "SCALAR",
            "min": [track.time_min],
            "max": [track.time_max],
            "name": f"{animation_name}::{track.node_name}::time",
        }
        accessors.append(time_accessor)

        weight_accessor_index = len(accessors)
        weight_accessor: dict[str, Any] = {
            "bufferView": weight_bv_index,
            "byteOffset": 0,
            "componentType": track.component_type,
            "count": track.weight_count,
            "type": "SCALAR",
            "name": f"{animation_name}::{track.node_name}::weights",
        }
        if track.normalized:
            weight_accessor["normalized"] = True
        accessors.append(weight_accessor)

        sampler_index = len(new_samplers)
        new_samplers.append(
            {
                "input": time_accessor_index,
                "output": weight_accessor_index,
                "interpolation": track.interpolation,
            }
        )
        new_channels.append(
            {
                "sampler": sampler_index,
                "target": {"node": track.recipient_node_index, "path": "weights"},
            }
        )
        track_metadata_for_verify.append(
            (track, time_accessor_index, weight_accessor_index, time_bv_index, weight_bv_index)
        )

    # Align the complete BIN chunk to four bytes and make buffer.byteLength
    # equal to the complete embedded buffer/chunk payload.
    final_buffer_length = old_buffer_length + len(tail)
    final_aligned_length = (final_buffer_length + 3) & ~3
    tail.extend(b"\0" * (final_aligned_length - final_buffer_length))
    new_buffer_length = old_buffer_length + len(tail)
    buffer0["byteLength"] = new_buffer_length

    new_animation_index = len(animations)
    new_animation = {
        "name": animation_name,
        "samplers": new_samplers,
        "channels": new_channels,
    }
    animations.append(new_animation)

    try:
        json_bytes = json.dumps(
            gltf,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ExpressionTransferError(
            f"生成输出 JSON 失败（元数据含不可序列化或非有限值）：{exc}",
            file=recipient.path,
            block="output JSON serialization",
        ) from exc

    json_padding = (-len(json_bytes)) % 4
    json_chunk_data = json_bytes + b" " * json_padding
    bin_chunk_data_length = len(tail) + old_buffer_length

    total_length = (
        12
        + 8 + len(json_chunk_data)
        + 8 + bin_chunk_data_length
    )

    output_parent = output_path.parent
    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{output_path.name}.", suffix=".tmp", dir=output_parent
        )
    except OSError as exc:
        raise ExpressionTransferError(
            f"无法在成品目录创建临时文件：{exc}",
            file=output_path,
            block="temporary output",
        ) from exc

    temporary_path = Path(temporary_name)
    replaced = False
    try:
        with os.fdopen(fd, "wb", buffering=_CHUNK_COPY_SIZE) as out_f:
            out_f.write(
                struct.pack(
                    "<4sII",
                    GLB_MAGIC,
                    GLB_CONTAINER_VERSION,
                    total_length,
                )
            )
            out_f.write(struct.pack("<I4s", len(json_chunk_data), CHUNK_TYPE_JSON))
            out_f.write(json_chunk_data)
            out_f.write(struct.pack("<I4s", bin_chunk_data_length, CHUNK_TYPE_BIN))

            # Stream the recipient's original logical buffer prefix.  Normally
            # this is the whole BIN chunk; a GLB BIN chunk may contain trailing
            # container padding after buffers[0].byteLength.
            recipient.fh.seek(recipient.bin_data_offset)
            remaining = old_buffer_length
            while remaining > 0:
                chunk = recipient.fh.read(min(_CHUNK_COPY_SIZE, remaining))
                if not chunk:
                    raise ExpressionTransferError(
                        "复制接收模型 BIN 数据时遇到意外 EOF（接收 BIN 块截断）",
                        file=recipient.path,
                        block="BIN chunk copy",
                    )
                out_f.write(chunk)
                remaining -= len(chunk)

            out_f.write(tail)
            out_f.flush()
            os.fsync(out_f.fileno())

        if verify:
            _verify_temporary_output(
                temporary_path,
                animation_name=animation_name,
                expected_animation_index=new_animation_index,
                track_metadata=track_metadata_for_verify,
            )

        try:
            os.chmod(temporary_path, 0o644)
        except OSError:
            pass
        os.replace(temporary_path, output_path)
        replaced = True

        # Best-effort directory fsync; the atomic rename is the main guarantee.
        try:
            dir_fd = os.open(output_parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

        return total_length

    finally:
        if not replaced:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _verify_temporary_output(
    temporary_path: Path,
    *,
    animation_name: str,
    expected_animation_index: int,
    track_metadata: Sequence[tuple[PlannedWeightTrack, int, int, int, int]],
) -> None:
    """Reopen the completed temporary GLB and check the newly written tracks."""
    with GlbContainer.open(temporary_path) as out:
        assert out.json is not None
        animations = out.json.get("animations")
        if not isinstance(animations, list):
            raise ExpressionTransferError(
                "校验输出失败：缺少 animations", file=temporary_path, block="JSON"
            )
        matches = [
            i for i, animation in enumerate(animations)
            if isinstance(animation, dict) and animation.get("name") == animation_name
        ]
        if len(matches) != 1 or matches[0] != expected_animation_index:
            raise ExpressionTransferError(
                f"校验输出失败：动作 {animation_name!r} 索引/数量异常 matches={matches}, "
                f"expected={expected_animation_index}",
                file=temporary_path,
                block="JSON / animations",
            )
        animation = animations[expected_animation_index]
        channels = animation.get("channels")
        samplers = animation.get("samplers")
        if not isinstance(channels, list) or not isinstance(samplers, list):
            raise ExpressionTransferError(
                "校验输出失败：新动作缺少 channels/samplers",
                file=temporary_path,
                block=f"animations[{expected_animation_index}]",
            )

        for track, time_acc_idx, weight_acc_idx, time_bv_idx, weight_bv_idx in track_metadata:
            # The writer's payloads are the canonical expected bytes.  Re-read
            # through the public accessor expansion path to ensure ranges and
            # sparse/ordinary decoding remain valid in the finished container.
            time_raw, time_ct, _, time_count = _read_scalar_accessor_dense(
                out, time_acc_idx, "输出时间轴校验"
            )
            if time_ct != FLOAT_COMPONENT_TYPE or time_count != track.frame_count:
                raise ExpressionTransferError(
                    "输出校验失败：时间访问器形状/类型错误",
                    file=temporary_path,
                    accessor=time_acc_idx,
                )
            if time_raw != track.time_payload:
                raise ExpressionTransferError(
                    "输出校验失败：时间曲线字节与计划载荷不一致",
                    file=temporary_path,
                    accessor=time_acc_idx,
                )

            weight_raw, weight_ct, normalized, weight_count = _read_scalar_accessor_dense(
                out, weight_acc_idx, "输出权重校验"
            )
            if (
                weight_ct != track.component_type
                or normalized != track.normalized
                or weight_count != track.weight_count
                or weight_raw != track.weight_payload
            ):
                raise ExpressionTransferError(
                    "输出校验失败：权重轨道编码/排列/字节与计划不一致",
                    file=temporary_path,
                    accessor=weight_acc_idx,
                )

            # Confirm the channel points at the remapped recipient node and the
            # local sampler/accessor indices created for this track.
            matching_channels = [
                channel
                for channel in channels
                if isinstance(channel, dict)
                and isinstance(channel.get("target"), dict)
                and channel["target"].get("path") == "weights"
                and channel["target"].get("node") == track.recipient_node_index
            ]
            if len(matching_channels) != 1:
                raise ExpressionTransferError(
                    f"输出校验失败：节点 {track.node_name!r} 的 weights 通道数量异常",
                    file=temporary_path,
                    block=f"animations[{expected_animation_index}].channels",
                )
            channel = matching_channels[0]
            sampler_index = channel.get("sampler")
            sampler = _indexed_object(
                samplers,
                sampler_index,
                "output animation samplers",
                file=str(temporary_path),
            )
            if sampler.get("input") != time_acc_idx or sampler.get("output") != weight_acc_idx:
                raise ExpressionTransferError(
                    "输出校验失败：sampler 访问器引用不正确",
                    file=temporary_path,
                    block=f"animations[{expected_animation_index}].samplers",
                )
            if sampler.get("interpolation", "LINEAR") != track.interpolation:
                raise ExpressionTransferError(
                    "输出校验失败：插值模式未保留",
                    file=temporary_path,
                    block="animation sampler.interpolation",
                )


def transfer_expression_animation(
    donor_glb: str | os.PathLike[str],
    recipient_glb: str | os.PathLike[str],
    animation_name: str,
    output_glb: str | os.PathLike[str],
    *,
    verify_output: bool = True,
) -> TransferResult:
    """Append the named donor weights action to ``recipient_glb``.

    Parameters
    ----------
    donor_glb:
        Source GLB 2.0 with the requested animation and named morph targets.
    recipient_glb:
        Destination GLB whose geometry/materials/nodes/existing animations are
        preserved.
    animation_name:
        Exact ``animations[*].name`` in the donor.
    output_glb:
        New independent GLB path.  Existing files at this path are replaced
        atomically only after the complete output has been validated.
    verify_output:
        Reopen the temporary output and check the new tracks before rename.

    Returns
    -------
    TransferResult
        Path, animation index, per-node mappings and curve metadata.

    Raises
    ------
    ExpressionTransferError
        For every rejected semantic condition or malformed container/track.
        The exception is a ``ValueError`` subclass.
    """
    if not isinstance(animation_name, str) or not animation_name:
        raise ExpressionTransferError("animation_name 必须是非空字符串")
    if output_glb is None or not str(output_glb):
        raise ExpressionTransferError("output_glb 成品路径不能为空")

    donor_path = Path(donor_glb)
    recipient_path = Path(recipient_glb)
    output_path = Path(output_glb)
    if not donor_path.is_file():
        raise ExpressionTransferError(f"供体 GLB 不存在或不是文件：{donor_path}", file=donor_path)
    if not recipient_path.is_file():
        raise ExpressionTransferError(
            f"接收 GLB 不存在或不是文件：{recipient_path}", file=recipient_path
        )

    try:
        with GlbContainer.open(donor_path) as donor, GlbContainer.open(recipient_path) as recipient:
            donor_animation_index, tracks = _plan_tracks(
                donor, recipient, animation_name
            )
            if not tracks:  # Defensive; _plan_tracks rejects this.
                raise ExpressionTransferError("没有可移植的 weights 轨道")
            output_bytes = _build_output_glb(
                recipient,
                animation_name,
                donor_animation_index,
                tracks,
                output_path,
                verify_output,
            )
            recipient_json = recipient.json

        return TransferResult(
            output_path=str(output_path),
            animation_name=animation_name,
            animation_index=len(recipient_json.get("animations", [])) - 1
            if recipient_json is not None
            else -1,
            tracks=tuple(tracks),
            output_bytes=output_bytes,
        )
    except ExpressionTransferError:
        raise
    except Exception as exc:
        raise ExpressionTransferError(
            f"处理 {donor_path} -> {recipient_path} 的动作 {animation_name!r} 时发生未分类错误："
            f"{type(exc).__name__}: {exc}",
            file=donor_path,
            block="transfer request",
        ) from exc


# Convenience aliases for callers preferring shorter names.
transfer_expression = transfer_expression_animation
port_expression_animation = transfer_expression_animation
copy_expression_animation = transfer_expression_animation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="expression_transfer",
        description=(
            "按节点名和 extras.targetNames 移植供体 GLB 的指定表情权重动作，"
            "保留接收模型并输出独立 GLB。"
        ),
    )
    parser.add_argument("donor_glb", help="供体 GLB 路径")
    parser.add_argument("recipient_glb", help="接收模型 GLB 路径")
    parser.add_argument("animation_name", help="供体动作名称（精确匹配）")
    parser.add_argument("output_glb", help="成品 GLB 路径")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="跳过写盘后的临时成品重开校验（默认启用）",
    )
    args = parser.parse_args(argv)

    try:
        result = transfer_expression_animation(
            args.donor_glb,
            args.recipient_glb,
            args.animation_name,
            args.output_glb,
            verify_output=not args.no_verify,
        )
    except ExpressionTransferError as exc:
        print(f"移植失败：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("移植中断", file=sys.stderr)
        return 130

    print(
        f"已生成 {result.output_path}：动作 {result.animation_name!r} "
        f"位于 animations[{result.animation_index}]，"
        f"包含 {len(result.tracks)} 条表情权重轨道，"
        f"GLB 总字节 {result.output_bytes}。"
    )
    for track in result.tracks:
        mapping = ", ".join(
            f"{donor_name}->{track.recipient_target_names[track.donor_to_recipient[j]]}"
            for j, donor_name in enumerate(track.donor_target_names)
        )
        print(
            f"  - 节点 {track.node_name} -> recipient node[{track.recipient_node_index}], "
            f"{track.interpolation}, frames={track.frame_count}, morphs={len(track.recipient_target_names)}, "
            f"映射 {mapping}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
