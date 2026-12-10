#!/usr/bin/env python3
"""把多场景 GLB 2.0 中的单个场景发布为可独立打开的 GLB。

美术把可交付样机与内部备选方案放在同一份 GLB 的不同场景里。仅把默认场景
改为样机另存，收件人仍能切换到备选场景；即使场景列表只留样机，备选网格
的二进制数据仍留在共用缓冲区里。本模块生成真正的单场景成品：

* 场景列表只含所选场景，并设为默认场景（打开即显示）；
* 保留该场景的节点层级、变换、网格及形变、材质和内嵌图片、相机及蒙皮；
* 动画只保留指向该场景节点的通道（插值与采样值不变），同一动作里指向
  其他场景专有节点的通道不发布，通道被删光的动作也不发布；
* 成品只包含该场景及保留通道用到的资源，与其他场景共用的资源保留；
  仅供未发布场景或已删通道使用的资源不出现在成品字节中——即使它们与
  样机资源位于同一个 bufferView 的不同字段（逐访问器抽取，交错布局会
  解交错为紧密排列，解码值不变）；
* 成品 BIN 中除访问器的实际分量、稀疏下标及覆盖值、内嵌图片的编码数据
  外，其余位置全部为零。

仅支持无扩展的 GLB 2.0：二进制资源都在同一内嵌缓冲区，访问器可以是
普通、交错（byteStride）或稀疏（sparse）的。

发布范围决定哪些坏数据会挡住导出：容器头无效或块截断时拒收并指出出错的
块；容器完整时，发布所需的访问器若步幅非法、元素超出所属 bufferView、
稀疏下标重复或越界，则定位到出错的访问器并拒收；只服务于未发布内容的
坏访问器不妨碍交付。拒收时不触碰发布路径（已有文件保留，没有文件也不留
成品）：全部校验在内存中完成后，先写临时文件再原子改名。模块不保存任何
跨调用状态，同一进程随后仍可发布合法资产。

公开接口::

    from scene_publish import publish_scene, ScenePublishError

    publish_scene("asset.glb", 0, "asset-prototype.glb")

命令行::

    python3 scene_publish.py asset.glb 0 asset-prototype.glb
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["ScenePublishError", "PublishResult", "publish_scene", "main"]

GLB_MAGIC = b"glTF"
GLB_CONTAINER_VERSION = 2
CHUNK_TYPE_JSON = b"JSON"
CHUNK_TYPE_BIN = b"BIN\x00"

# accessor.componentType -> 每个分量字节数
COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
# accessor.type -> 每元素分量数
TYPE_COMPONENTS = {
    "SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
    "MAT2": 4, "MAT3": 9, "MAT4": 16,
}
# 稀疏下标允许的 componentType -> unpack 格式
SPARSE_INDEX_FORMAT = {5121: "<B", 5123: "<H", 5125: "<I"}
MAX_BYTE_STRIDE = 252  # glTF 2.0 规定的 byteStride 上限


class ScenePublishError(ValueError):
    """发布被拒绝：容器损坏、发布所需数据非法或请求无法完成。

    属性:
        file:     出错的源文件路径。
        block:    出错的容器块/位置描述（如 ``块 1 (BIN)``、``头部``）。
        accessor: 出错的访问器在源文件中的编号（访问器级错误），否则为 None。
    """

    def __init__(
        self,
        message: str,
        *,
        file: "str | os.PathLike[str] | None" = None,
        block: Optional[str] = None,
        accessor: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.file = str(file) if file is not None else None
        self.block = block
        self.accessor = accessor

    def __str__(self) -> str:
        context = []
        if self.file is not None:
            context.append(f"文件 {self.file}")
        if self.block is not None:
            context.append(f"位置 {self.block}")
        if self.accessor is not None:
            context.append(f"访问器 #{self.accessor}")
        if context:
            return "[" + "；".join(context) + "] " + self.message
        return self.message


@dataclass(frozen=True)
class PublishResult:
    """一次成功发布的统计信息。"""

    source: str
    output: str
    scene_index: int
    nodes: int
    meshes: int
    materials: int
    images: int
    accessors: int
    buffer_views: int
    animations: int
    animations_removed: int
    channels_kept: int
    channels_removed: int
    bytes_written: int


# ---------------------------------------------------------------------------
# GLB 容器解析
# ---------------------------------------------------------------------------


@dataclass
class _Container:
    gltf: dict
    bin_data: bytes


def _chunk_label(index: int, chunk_type: bytes) -> str:
    if chunk_type == CHUNK_TYPE_JSON:
        return f"块 {index} (JSON)"
    if chunk_type == CHUNK_TYPE_BIN:
        return f"块 {index} (BIN)"
    return f"块 {index} (类型 {chunk_type!r})"


def _raise_truncated(data: bytes, *, file: str) -> None:
    """文件短于头部声明的总长：逐块扫描，指出第一个不完整的块。"""
    pos = 12
    index = 0
    size = len(data)
    while pos + 8 <= size:
        (chunk_length,) = struct.unpack_from("<I", data, pos)
        chunk_type = data[pos + 4:pos + 8]
        if pos + 8 + chunk_length > size:
            raise ScenePublishError(
                f"块截断：声明 {chunk_length} 字节，文件内仅剩 {size - pos - 8} 字节",
                file=file, block=_chunk_label(index, chunk_type))
        pos += 8 + chunk_length
        index += 1
    raise ScenePublishError(
        f"块头不完整：块 {index} 需要 8 字节块头，文件内仅剩 {size - pos} 字节",
        file=file, block=f"块 {index}")


def _parse_container(data: bytes, *, file: str) -> _Container:
    """解析并校验 GLB 容器框架；头无效或块截断时拒收并指出出错的块。"""
    if len(data) < 12:
        raise ScenePublishError(
            f"GLB 头不完整：需要 12 字节，实际 {len(data)} 字节", file=file, block="头部")
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ScenePublishError(
            f"GLB 头无效：magic {magic!r} 不是 b'glTF'", file=file, block="头部")
    if version != GLB_CONTAINER_VERSION:
        raise ScenePublishError(
            f"GLB 头无效：容器版本 {version}，仅支持 {GLB_CONTAINER_VERSION}", file=file, block="头部")
    if total_length != len(data):
        if len(data) > total_length:
            raise ScenePublishError(
                f"GLB 头无效：声明总长 {total_length} 字节，"
                f"文件实际 {len(data)} 字节（尾部多出数据）",
                file=file, block="头部")
        _raise_truncated(data, file=file)
    chunks = []
    pos = 12
    index = 0
    while pos < total_length:
        if pos + 8 > total_length:
            raise ScenePublishError(
                f"块头不完整：块 {index} 需要 8 字节块头，容器内仅剩 {total_length - pos} 字节",
                file=file, block=f"块 {index}")
        (chunk_length,) = struct.unpack_from("<I", data, pos)
        chunk_type = data[pos + 4:pos + 8]
        if pos + 8 + chunk_length > total_length:
            raise ScenePublishError(
                f"块截断：声明 {chunk_length} 字节，容器内仅剩 {total_length - pos - 8} 字节",
                file=file, block=_chunk_label(index, chunk_type))
        chunks.append((chunk_type, pos + 8, chunk_length))
        pos += 8 + chunk_length
        index += 1
    if not chunks or chunks[0][0] != CHUNK_TYPE_JSON:
        raise ScenePublishError("第一个块必须是 JSON 块", file=file, block="块 0")
    json_offset, json_length = chunks[0][1], chunks[0][2]
    try:
        gltf = json.loads(data[json_offset:json_offset + json_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScenePublishError(f"JSON 解析失败：{exc}", file=file, block="块 0 (JSON)") from exc
    if not isinstance(gltf, dict):
        raise ScenePublishError("JSON 顶层必须是对象", file=file, block="块 0 (JSON)")
    bin_data = b""
    for chunk_type, offset, chunk_length in chunks[1:]:
        if chunk_type == CHUNK_TYPE_BIN:
            bin_data = data[offset:offset + chunk_length]
            break
    return _Container(gltf=gltf, bin_data=bin_data)


# ---------------------------------------------------------------------------
# JSON 结构辅助
# ---------------------------------------------------------------------------


def _array(gltf: dict, key: str, *, file: str) -> list:
    value = gltf.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ScenePublishError(f"JSON 无效：{key} 必须是数组", file=file)
    return value


def _entry(seq: list, index: Any, what: str, *, file: str) -> Any:
    """返回 seq[index]；编号非法时拒收。"""
    if (not isinstance(index, int) or isinstance(index, bool)
            or not (0 <= index < len(seq))):
        raise ScenePublishError(f"{what} #{index} 不存在（共 {len(seq)} 项）", file=file)
    return seq[index]


def _material_texture_infos(material: dict):
    """产出材质中全部 textureInfo 字典（无扩展的核心字段）。"""
    pbr = material.get("pbrMetallicRoughness")
    if isinstance(pbr, dict):
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            info = pbr.get(key)
            if isinstance(info, dict) and "index" in info:
                yield info
    for key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
        info = material.get(key)
        if isinstance(info, dict) and "index" in info:
            yield info


# ---------------------------------------------------------------------------
# 发布范围收集
# ---------------------------------------------------------------------------


@dataclass
class _Usage:
    nodes: set = field(default_factory=set)
    meshes: set = field(default_factory=set)
    cameras: set = field(default_factory=set)
    skins: set = field(default_factory=set)
    materials: set = field(default_factory=set)
    textures: set = field(default_factory=set)
    images: set = field(default_factory=set)
    texture_samplers: set = field(default_factory=set)
    accessors: set = field(default_factory=set)
    animations: list = field(default_factory=list)  # (动画字典, [保留的通道编号])


def _add_accessor(usage: _Usage, index: Any, *, file: str) -> None:
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ScenePublishError(f"访问器编号 {index!r} 非法", file=file)
    usage.accessors.add(index)


def _collect_usage(gltf: dict, scene_index: int, *, file: str) -> _Usage:
    """确定所选场景（及保留动画通道）实际用到的全部资源编号。"""
    scenes = _array(gltf, "scenes", file=file)
    nodes = _array(gltf, "nodes", file=file)
    meshes = _array(gltf, "meshes", file=file)
    skins = _array(gltf, "skins", file=file)
    materials = _array(gltf, "materials", file=file)
    textures = _array(gltf, "textures", file=file)
    images = _array(gltf, "images", file=file)
    samplers = _array(gltf, "samplers", file=file)
    cameras = _array(gltf, "cameras", file=file)
    animations = _array(gltf, "animations", file=file)

    usage = _Usage()
    scene = _entry(scenes, scene_index, "场景", file=file)
    if not isinstance(scene, dict):
        raise ScenePublishError(f"场景 #{scene_index} 无效：必须是对象", file=file)

    # 节点闭包：场景根的全部后代，外加蒙皮的关节与骨架（关节必须在成品中可用）。
    stack = list(scene.get("nodes") or [])
    while stack:
        node_index = stack.pop()
        if node_index in usage.nodes:
            continue
        node = _entry(nodes, node_index, "节点", file=file)
        if not isinstance(node, dict):
            raise ScenePublishError(f"节点 #{node_index} 无效：必须是对象", file=file)
        usage.nodes.add(node_index)
        stack.extend(node.get("children") or [])
        if "skin" in node:
            skin_index = node["skin"]
            skin = _entry(skins, skin_index, "蒙皮", file=file)
            usage.skins.add(skin_index)
            if skin.get("skeleton") is not None:
                stack.append(skin["skeleton"])
            stack.extend(skin.get("joints") or [])

    for node_index in usage.nodes:
        node = nodes[node_index]
        if "mesh" in node:
            _entry(meshes, node["mesh"], "网格", file=file)
            usage.meshes.add(node["mesh"])
        if "camera" in node:
            _entry(cameras, node["camera"], "相机", file=file)
            usage.cameras.add(node["camera"])

    for mesh_index in usage.meshes:
        mesh = meshes[mesh_index]
        for primitive in mesh.get("primitives") or []:
            for accessor_index in (primitive.get("attributes") or {}).values():
                _add_accessor(usage, accessor_index, file=file)
            if "indices" in primitive:
                _add_accessor(usage, primitive["indices"], file=file)
            for target in primitive.get("targets") or []:
                for accessor_index in target.values():
                    _add_accessor(usage, accessor_index, file=file)
            if "material" in primitive:
                _entry(materials, primitive["material"], "材质", file=file)
                usage.materials.add(primitive["material"])

    for skin_index in usage.skins:
        skin = skins[skin_index]
        if "inverseBindMatrices" in skin:
            _add_accessor(usage, skin["inverseBindMatrices"], file=file)

    for material_index in usage.materials:
        for info in _material_texture_infos(materials[material_index]):
            _entry(textures, info["index"], "纹理", file=file)
            usage.textures.add(info["index"])

    for texture_index in usage.textures:
        texture = textures[texture_index]
        if "source" in texture:
            _entry(images, texture["source"], "图片", file=file)
            usage.images.add(texture["source"])
        if "sampler" in texture:
            _entry(samplers, texture["sampler"], "纹理采样器", file=file)
            usage.texture_samplers.add(texture["sampler"])

    # 动画：只保留指向该场景节点的通道；通道删光的动作不发布。
    for animation in animations:
        channels = animation.get("channels") or []
        animation_samplers = animation.get("samplers") or []
        kept = []
        for channel_index, channel in enumerate(channels):
            target = channel.get("target") or {}
            node_index = target.get("node")
            if node_index is None or node_index not in usage.nodes:
                continue  # 指向其他场景专有节点（或无节点）的通道不发布
            sampler_index = channel.get("sampler")
            sampler = _entry(animation_samplers, sampler_index, "动画采样器", file=file)
            for key in ("input", "output"):
                if key not in sampler:
                    raise ScenePublishError(f"动画采样器 #{sampler_index} 缺少 {key}", file=file)
                _add_accessor(usage, sampler[key], file=file)
            kept.append(channel_index)
        if kept:
            usage.animations.append((animation, kept))
    return usage


# ---------------------------------------------------------------------------
# 访问器校验与抽取
# ---------------------------------------------------------------------------


def _buffer_view_span(gltf: dict, bin_data: bytes, view_index: Any, *, file: str,
                      accessor: Optional[int] = None, block: Optional[str] = None):
    """返回 (bufferView 字典, 起始偏移, 长度)；范围越出 BIN 块时拒收。"""
    views = _array(gltf, "bufferViews", file=file)
    view = _entry(views, view_index, "bufferView", file=file)
    if not isinstance(view, dict):
        raise ScenePublishError(f"bufferView #{view_index} 无效：必须是对象",
                                file=file, accessor=accessor, block=block)
    if view.get("buffer", 0) != 0:
        raise ScenePublishError(
            f"bufferView #{view_index} 引用了 buffer {view.get('buffer')}：仅支持单一内嵌缓冲区",
            file=file, accessor=accessor, block=block)
    offset = view.get("byteOffset", 0)
    length = view.get("byteLength")
    if (not isinstance(offset, int) or offset < 0
            or not isinstance(length, int) or length < 0
            or offset + length > len(bin_data)):
        raise ScenePublishError(
            f"bufferView #{view_index} 范围越出 BIN 块（{len(bin_data)} 字节）",
            file=file, accessor=accessor, block=block)
    return view, offset, length


@dataclass
class _ExtractedSparse:
    count: int
    component_type: int
    indices: bytes
    values: bytes


@dataclass
class _ExtractedAccessor:
    base: Optional[bytes]      # 紧密排列的元素字节；无 bufferView 时为 None
    target: Optional[int]      # 源 bufferView 的 target 提示
    sparse: Optional[_ExtractedSparse]


def _extract_sparse(gltf: dict, bin_data: bytes, index: int, desc: Any,
                    count: int, element_size: int, *, file: str) -> _ExtractedSparse:
    if not isinstance(desc, dict):
        raise ScenePublishError("sparse 必须是对象", file=file, accessor=index)
    sparse_count = desc.get("count")
    if not isinstance(sparse_count, int) or isinstance(sparse_count, bool) or sparse_count < 1:
        raise ScenePublishError(f"稀疏 count={sparse_count!r} 非法", file=file, accessor=index)
    indices_desc = desc.get("indices")
    values_desc = desc.get("values")
    if not isinstance(indices_desc, dict) or not isinstance(values_desc, dict):
        raise ScenePublishError("稀疏 indices/values 缺失或无效", file=file, accessor=index)
    index_type = indices_desc.get("componentType")
    index_format = SPARSE_INDEX_FORMAT.get(index_type)
    if index_format is None:
        raise ScenePublishError(
            f"稀疏下标 componentType={index_type!r} 非法", file=file, accessor=index)
    index_size = COMPONENT_SIZE[index_type]

    indices_view_index = indices_desc.get("bufferView")
    _, indices_view_offset, indices_view_length = _buffer_view_span(
        gltf, bin_data, indices_view_index, file=file, accessor=index)
    indices_offset = indices_desc.get("byteOffset", 0)
    if (not isinstance(indices_offset, int) or indices_offset < 0
            or indices_offset + sparse_count * index_size > indices_view_length):
        raise ScenePublishError(
            f"稀疏下标越出所属 bufferView #{indices_view_index}", file=file, accessor=index)
    start = indices_view_offset + indices_offset
    raw_indices = bytes(bin_data[start:start + sparse_count * index_size])
    seen = set()
    for k in range(sparse_count):
        (value,) = struct.unpack_from(index_format, raw_indices, k * index_size)
        if value >= count:
            raise ScenePublishError(
                f"稀疏下标 {value} 越界（访问器 count={count}）", file=file, accessor=index)
        if value in seen:
            raise ScenePublishError(f"稀疏下标 {value} 重复", file=file, accessor=index)
        seen.add(value)

    values_view_index = values_desc.get("bufferView")
    _, values_view_offset, values_view_length = _buffer_view_span(
        gltf, bin_data, values_view_index, file=file, accessor=index)
    values_offset = values_desc.get("byteOffset", 0)
    if (not isinstance(values_offset, int) or values_offset < 0
            or values_offset + sparse_count * element_size > values_view_length):
        raise ScenePublishError(
            f"稀疏覆盖值越出所属 bufferView #{values_view_index}", file=file, accessor=index)
    start = values_view_offset + values_offset
    raw_values = bytes(bin_data[start:start + sparse_count * element_size])
    return _ExtractedSparse(count=sparse_count, component_type=index_type,
                            indices=raw_indices, values=raw_values)


def _extract_accessor(gltf: dict, bin_data: bytes, index: int, *, file: str) -> _ExtractedAccessor:
    """校验并抽取一个发布所需的访问器；非法时定位到该访问器并拒收。"""
    accessors = _array(gltf, "accessors", file=file)
    accessor = _entry(accessors, index, "访问器", file=file)
    if not isinstance(accessor, dict):
        raise ScenePublishError("访问器必须是对象", file=file, accessor=index)
    component_type = accessor.get("componentType")
    accessor_type = accessor.get("type")
    if component_type not in COMPONENT_SIZE or accessor_type not in TYPE_COMPONENTS:
        raise ScenePublishError(
            f"componentType={component_type!r} 或 type={accessor_type!r} 非法",
            file=file, accessor=index)
    count = accessor.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ScenePublishError(f"count={count!r} 非法", file=file, accessor=index)
    element_size = COMPONENT_SIZE[component_type] * TYPE_COMPONENTS[accessor_type]

    base = None
    target = None
    view_index = accessor.get("bufferView")
    if view_index is not None:
        view, view_offset, view_length = _buffer_view_span(
            gltf, bin_data, view_index, file=file, accessor=index)
        byte_offset = accessor.get("byteOffset", 0)
        if not isinstance(byte_offset, int) or byte_offset < 0:
            raise ScenePublishError(f"byteOffset={byte_offset!r} 非法", file=file, accessor=index)
        stride = view.get("byteStride")
        if stride is None:
            stride = element_size
        elif (not isinstance(stride, int) or isinstance(stride, bool)
                or stride < element_size or stride % 4 != 0 or stride > MAX_BYTE_STRIDE):
            raise ScenePublishError(
                f"步幅非法：byteStride={stride!r}（元素 {element_size} 字节，"
                f"要求为 4 的倍数且不超过 {MAX_BYTE_STRIDE}）",
                file=file, accessor=index)
        if count:
            last_element_end = byte_offset + (count - 1) * stride + element_size
            if last_element_end > view_length:
                raise ScenePublishError(
                    f"元素越界：末元素结束于偏移 {last_element_end}，"
                    f"所属 bufferView #{view_index} 仅 {view_length} 字节",
                    file=file, accessor=index)
        start = view_offset + byte_offset
        if stride == element_size:
            base = bytes(bin_data[start:start + count * element_size])
        else:
            # 交错布局：逐元素抽取，只保留本访问器的分量，其他字段不进入成品。
            packed = bytearray(count * element_size)
            for i in range(count):
                element_start = start + i * stride
                packed[i * element_size:(i + 1) * element_size] = \
                    bin_data[element_start:element_start + element_size]
            base = bytes(packed)
        target = view.get("target")

    sparse = None
    if accessor.get("sparse") is not None:
        sparse = _extract_sparse(gltf, bin_data, index, accessor["sparse"],
                                 count, element_size, file=file)
    return _ExtractedAccessor(base=base, target=target, sparse=sparse)


# ---------------------------------------------------------------------------
# 成品组装
# ---------------------------------------------------------------------------


class _BinBuilder:
    """拼接成品 BIN：只含用到的数据段，段间补零到 4 字节对齐。"""

    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list = []

    def add(self, payload: bytes, *, target: Optional[int] = None) -> int:
        padding = (-len(self.data)) % 4
        if padding:
            self.data += b"\x00" * padding
        offset = len(self.data)
        self.data += payload
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        return len(self.views) - 1


def _assemble(gltf: dict, bin_data: bytes, scene_index: int, usage: _Usage, *, file: str):
    """构建成品 JSON 文档与 BIN；返回 (document, bin_chunk, 统计信息)。"""
    accessors = _array(gltf, "accessors", file=file)
    nodes = _array(gltf, "nodes", file=file)
    meshes = _array(gltf, "meshes", file=file)
    skins = _array(gltf, "skins", file=file)
    materials = _array(gltf, "materials", file=file)
    textures = _array(gltf, "textures", file=file)
    images = _array(gltf, "images", file=file)
    samplers = _array(gltf, "samplers", file=file)
    cameras = _array(gltf, "cameras", file=file)
    scenes = _array(gltf, "scenes", file=file)

    # 只校验并抽取发布所需的访问器；未发布内容的坏数据不阻挡导出。
    extracted = {}
    for accessor_index in sorted(usage.accessors):
        extracted[accessor_index] = _extract_accessor(gltf, bin_data, accessor_index, file=file)

    image_blobs = {}
    for image_index in sorted(usage.images):
        image = images[image_index]
        if "bufferView" in image:
            view_index = image["bufferView"]
            _, offset, length = _buffer_view_span(
                gltf, bin_data, view_index, file=file, block=f"图片 #{image_index}")
            image_blobs[image_index] = bytes(bin_data[offset:offset + length])

    builder = _BinBuilder()

    accessor_map = {old: new for new, old in enumerate(sorted(usage.accessors))}
    new_accessors = []
    for old_index in sorted(usage.accessors):
        item = extracted[old_index]
        new_accessor = copy.deepcopy(accessors[old_index])
        if item.base:
            # 每个访问器独占新 bufferView，紧密排列（交错布局已解交错），解码值不变。
            new_accessor["bufferView"] = builder.add(item.base, target=item.target)
            new_accessor.pop("byteOffset", None)
        else:
            new_accessor.pop("bufferView", None)
            new_accessor.pop("byteOffset", None)
        if item.sparse is not None:
            indices_view = builder.add(item.sparse.indices)
            values_view = builder.add(item.sparse.values)
            new_accessor["sparse"] = {
                "count": item.sparse.count,
                "indices": {"bufferView": indices_view, "componentType": item.sparse.component_type},
                "values": {"bufferView": values_view},
            }
        new_accessors.append(new_accessor)

    image_map = {old: new for new, old in enumerate(sorted(usage.images))}
    new_images = []
    for old_index in sorted(usage.images):
        image = dict(images[old_index])
        if old_index in image_blobs:
            image["bufferView"] = builder.add(image_blobs[old_index])
        new_images.append(image)

    node_map = {old: new for new, old in enumerate(sorted(usage.nodes))}
    mesh_map = {old: new for new, old in enumerate(sorted(usage.meshes))}
    camera_map = {old: new for new, old in enumerate(sorted(usage.cameras))}
    skin_map = {old: new for new, old in enumerate(sorted(usage.skins))}
    material_map = {old: new for new, old in enumerate(sorted(usage.materials))}
    texture_map = {old: new for new, old in enumerate(sorted(usage.textures))}
    texture_sampler_map = {old: new for new, old in enumerate(sorted(usage.texture_samplers))}

    new_nodes = []
    for old_index in sorted(usage.nodes):
        node = dict(nodes[old_index])
        if "children" in node:
            children = [node_map[c] for c in node["children"] if c in node_map]
            if children:
                node["children"] = children
            else:
                node.pop("children")
        if "mesh" in node:
            node["mesh"] = mesh_map[node["mesh"]]
        if "camera" in node:
            node["camera"] = camera_map[node["camera"]]
        if "skin" in node:
            node["skin"] = skin_map[node["skin"]]
        new_nodes.append(node)

    new_meshes = []
    for old_index in sorted(usage.meshes):
        mesh = dict(meshes[old_index])
        primitives = []
        for primitive in mesh.get("primitives") or []:
            new_primitive = dict(primitive)
            new_primitive["attributes"] = {
                key: accessor_map[value]
                for key, value in (primitive.get("attributes") or {}).items()
            }
            if "indices" in new_primitive:
                new_primitive["indices"] = accessor_map[new_primitive["indices"]]
            if "targets" in new_primitive:
                new_primitive["targets"] = [
                    {key: accessor_map[value] for key, value in target.items()}
                    for target in new_primitive["targets"]
                ]
            if "material" in new_primitive:
                new_primitive["material"] = material_map[new_primitive["material"]]
            primitives.append(new_primitive)
        mesh["primitives"] = primitives
        new_meshes.append(mesh)

    new_materials = []
    for old_index in sorted(usage.materials):
        material = copy.deepcopy(materials[old_index])
        for info in _material_texture_infos(material):
            info["index"] = texture_map[info["index"]]
        new_materials.append(material)

    new_textures = []
    for old_index in sorted(usage.textures):
        texture = dict(textures[old_index])
        if "source" in texture:
            texture["source"] = image_map[texture["source"]]
        if "sampler" in texture:
            texture["sampler"] = texture_sampler_map[texture["sampler"]]
        new_textures.append(texture)

    new_texture_samplers = [dict(samplers[i]) for i in sorted(usage.texture_samplers)]
    new_cameras = [dict(cameras[i]) for i in sorted(usage.cameras)]

    new_skins = []
    for old_index in sorted(usage.skins):
        skin = dict(skins[old_index])
        skin["joints"] = [node_map[j] for j in skin.get("joints") or [] if j in node_map]
        if "skeleton" in skin:
            if skin["skeleton"] in node_map:
                skin["skeleton"] = node_map[skin["skeleton"]]
            else:
                del skin["skeleton"]
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = accessor_map[skin["inverseBindMatrices"]]
        new_skins.append(skin)

    new_animations = []
    channels_kept = 0
    total_channels = sum(len(animation.get("channels") or [])
                         for animation in _array(gltf, "animations", file=file))
    for animation, kept in usage.animations:
        channels = animation.get("channels") or []
        animation_samplers = animation.get("samplers") or []
        sampler_map = {}
        new_channels = []
        for channel_index in kept:
            channel = channels[channel_index]
            sampler_index = channel["sampler"]
            if sampler_index not in sampler_map:
                sampler_map[sampler_index] = len(sampler_map)
            new_channel = dict(channel)
            new_channel["sampler"] = sampler_map[sampler_index]
            target = dict(channel.get("target") or {})
            target["node"] = node_map[target["node"]]
            new_channel["target"] = target
            new_channels.append(new_channel)
        new_animation_samplers = []
        for old_sampler in sorted(sampler_map, key=sampler_map.get):
            sampler = dict(animation_samplers[old_sampler])
            sampler["input"] = accessor_map[sampler["input"]]
            sampler["output"] = accessor_map[sampler["output"]]
            new_animation_samplers.append(sampler)
        new_animation = {key: value for key, value in animation.items()
                         if key not in ("channels", "samplers")}
        new_animation["channels"] = new_channels
        new_animation["samplers"] = new_animation_samplers
        new_animations.append(new_animation)
        channels_kept += len(kept)
    channels_removed = total_channels - channels_kept

    source_scene = scenes[scene_index]
    new_scene = dict(source_scene)
    roots = [node_map[n] for n in source_scene.get("nodes") or [] if n in node_map]
    if roots:
        new_scene["nodes"] = roots
    else:
        new_scene.pop("nodes", None)

    document: dict = {}
    asset = dict(gltf.get("asset") or {})
    asset["version"] = "2.0"
    document["asset"] = asset
    document["scene"] = 0  # 唯一的场景即默认场景，打开直接显示
    document["scenes"] = [new_scene]
    if new_nodes:
        document["nodes"] = new_nodes
    if new_meshes:
        document["meshes"] = new_meshes
    if new_materials:
        document["materials"] = new_materials
    if new_textures:
        document["textures"] = new_textures
    if new_texture_samplers:
        document["samplers"] = new_texture_samplers
    if new_images:
        document["images"] = new_images
    if new_cameras:
        document["cameras"] = new_cameras
    if new_skins:
        document["skins"] = new_skins
    if new_animations:
        document["animations"] = new_animations
    if new_accessors:
        document["accessors"] = new_accessors

    bin_chunk = bytes(builder.data)
    bin_chunk += b"\x00" * ((-len(bin_chunk)) % 4)
    if builder.views:
        document["bufferViews"] = builder.views
        document["buffers"] = [{"byteLength": len(bin_chunk)}]
    if "extras" in gltf:
        document["extras"] = gltf["extras"]

    stats = {
        "nodes": len(new_nodes),
        "meshes": len(new_meshes),
        "materials": len(new_materials),
        "images": len(new_images),
        "accessors": len(new_accessors),
        "buffer_views": len(builder.views),
        "animations": len(new_animations),
        "animations_removed": len(_array(gltf, "animations", file=file)) - len(new_animations),
        "channels_kept": channels_kept,
        "channels_removed": channels_removed,
    }
    return document, bin_chunk, stats


def _serialize(document: dict, bin_chunk: bytes) -> bytes:
    json_chunk = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    chunks = [struct.pack("<I4s", len(json_chunk), CHUNK_TYPE_JSON) + json_chunk]
    if bin_chunk:
        chunks.append(struct.pack("<I4s", len(bin_chunk), CHUNK_TYPE_BIN) + bin_chunk)
    total_length = 12 + sum(len(chunk) for chunk in chunks)
    return struct.pack("<4sII", GLB_MAGIC, GLB_CONTAINER_VERSION, total_length) + b"".join(chunks)


def _atomic_write(path: str, payload: bytes) -> None:
    """先写同目录临时文件再原子改名；失败时不触碰目标路径。"""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(prefix=".scene-publish-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------


def publish_scene(source_glb, scene_index: int, output_glb) -> PublishResult:
    """把 source_glb 中的第 scene_index 个场景发布为独立 GLB 写到 output_glb。

    成功返回 PublishResult；资产损坏或无法发布时抛出 ScenePublishError，
    且 output_glb 路径保持原状（已有文件保留，没有文件也不留成品）。
    """
    source = os.fspath(source_glb)
    output = os.fspath(output_glb)
    with open(source, "rb") as handle:
        data = handle.read()
    container = _parse_container(data, file=source)
    try:
        usage = _collect_usage(container.gltf, scene_index, file=source)
        document, bin_chunk, stats = _assemble(
            container.gltf, container.bin_data, scene_index, usage, file=source)
    except ScenePublishError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, struct.error) as exc:
        raise ScenePublishError(f"资产内容无效：{exc!r}", file=source) from exc
    payload = _serialize(document, bin_chunk)
    _atomic_write(output, payload)
    return PublishResult(
        source=source,
        output=output,
        scene_index=scene_index,
        bytes_written=len(payload),
        **stats,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="把多场景 GLB 2.0 中的单个场景发布为可独立打开的 GLB。")
    parser.add_argument("source_glb", help="源 GLB 路径")
    parser.add_argument("scene_index", type=int, help="要发布的场景编号")
    parser.add_argument("output_glb", help="发布路径")
    args = parser.parse_args(argv)
    try:
        result = publish_scene(args.source_glb, args.scene_index, args.output_glb)
    except ScenePublishError as exc:
        print(f"发布被拒：{exc}", file=sys.stderr)
        return 1
    print(f"已发布场景 #{result.scene_index} -> {result.output}："
          f"节点 {result.nodes}，网格 {result.meshes}，访问器 {result.accessors}，"
          f"动画 {result.animations}（删除动作 {result.animations_removed}、"
          f"通道 {result.channels_removed}），共 {result.bytes_written} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
