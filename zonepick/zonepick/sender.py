"""发送端：把一份静态 GLB 和指定的工区打成二进制拾取包。

每个工区由 ``名字 -> 根节点`` 指定，根节点可以用默认场景中的节点名
（字符串）或节点编号（整数）标识；根节点子树内的所有网格都属于该工区。
网格实例会被烘焙到世界坐标，因此接收端无需源 GLB 即可做射线拾取。

输入约定：GLB 2.0、单个内嵌 BIN 块、普通三角形列表（TRIANGLES 图元，
可有索引或非索引）。pygltflib 仅在本模块内按需导入，接收端不需要它。
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Mapping, Sequence, Tuple, Union

from . import _format

# ---------------------------------------------------------------------------
# 4x4 矩阵（行主序，长度为 16 的元组）
# ---------------------------------------------------------------------------

_IDENTITY = (1.0, 0.0, 0.0, 0.0,
             0.0, 1.0, 0.0, 0.0,
             0.0, 0.0, 1.0, 0.0,
             0.0, 0.0, 0.0, 1.0)


def _mat_mul(a, b):
    out = [0.0] * 16
    for r in range(4):
        for c in range(4):
            out[r * 4 + c] = (a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c]
                              + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c])
    return tuple(out)


def _mat_from_trs(t, q, s):
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("节点 rotation 四元数为零")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    sx, sy, sz = s
    return (r00 * sx, r01 * sy, r02 * sz, float(t[0]),
            r10 * sx, r11 * sy, r12 * sz, float(t[1]),
            r20 * sx, r21 * sy, r22 * sz, float(t[2]),
            0.0, 0.0, 0.0, 1.0)


def _node_local_matrix(node):
    if node.matrix:
        m = list(node.matrix)
        if len(m) != 16:
            raise ValueError("节点 matrix 必须有 16 个元素")
        # glTF 的 matrix 是列主序，转成行主序
        return tuple(float(m[c * 4 + r]) for r in range(4) for c in range(4))
    t = node.translation or (0.0, 0.0, 0.0)
    q = node.rotation or (0.0, 0.0, 0.0, 1.0)
    s = node.scale or (1.0, 1.0, 1.0)
    return _mat_from_trs(t, q, s)


def _mat_apply(m, p):
    x, y, z = p
    return (m[0] * x + m[1] * y + m[2] * z + m[3],
            m[4] * x + m[5] * y + m[6] * z + m[7],
            m[8] * x + m[9] * y + m[10] * z + m[11])


# ---------------------------------------------------------------------------
# 访问器读取
# ---------------------------------------------------------------------------

_COMPONENT_FORMAT = {
    5120: ("b", 1),   # BYTE
    5121: ("B", 1),   # UNSIGNED_BYTE
    5122: ("h", 2),   # SHORT
    5123: ("H", 2),   # UNSIGNED_SHORT
    5125: ("I", 4),   # UNSIGNED_INT
    5126: ("f", 4),   # FLOAT
}

_TYPE_COMPONENTS = {
    "SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
    "MAT2": 4, "MAT3": 9, "MAT4": 16,
}


def _read_accessor(gltf, blob: bytes, accessor_index: int):
    """把访问器读成 Python 列表（标量或元组）。"""
    acc = gltf.accessors[accessor_index]
    if acc.bufferView is None:
        raise ValueError(f"访问器 {accessor_index} 没有 bufferView（不支持稀疏访问器）")
    view = gltf.bufferViews[acc.bufferView]
    buffer = gltf.buffers[view.buffer or 0]
    if buffer.uri is not None:
        raise ValueError("只支持内嵌 BIN 块的 GLB，不接受外部 buffer")
    try:
        fmt, comp_size = _COMPONENT_FORMAT[acc.componentType]
    except KeyError:
        raise ValueError(f"访问器 {accessor_index} 的 componentType 不受支持: "
                         f"{acc.componentType}") from None
    n_comp = _TYPE_COMPONENTS.get(acc.type)
    if n_comp is None:
        raise ValueError(f"访问器 {accessor_index} 的 type 不受支持: {acc.type!r}")
    base = (view.byteOffset or 0) + (acc.byteOffset or 0)
    stride = view.byteStride or comp_size * n_comp
    unpack = struct.Struct("<" + fmt * n_comp).unpack_from
    out = []
    for i in range(acc.count or 0):
        values = unpack(blob, base + i * stride)
        out.append(values[0] if n_comp == 1 else values)
    return out


# ---------------------------------------------------------------------------
# GLB 加载与场景遍历
# ---------------------------------------------------------------------------

def _load_gltf(source):
    """从路径 / 字节 / GLTF2 对象得到 GLTF2，并取出内嵌 BIN。"""
    from pygltflib import GLTF2  # 按需导入：接收端不需要 pygltflib

    if isinstance(source, GLTF2):
        gltf = source
    elif isinstance(source, (bytes, bytearray, memoryview)):
        gltf = GLTF2.load_from_bytes(bytes(source))
    else:
        gltf = GLTF2.load(str(source))
    blob = gltf.binary_blob()
    if blob is None:
        raise ValueError("输入不是带内嵌 BIN 块的 GLB（未找到二进制数据）")
    return gltf, bytes(blob)


def _default_scene_index(gltf) -> int:
    if not gltf.scenes:
        raise ValueError("GLB 中没有任何场景")
    if gltf.scene is None:
        return 0
    if not 0 <= gltf.scene < len(gltf.scenes):
        raise ValueError(f"默认场景编号越界: {gltf.scene}")
    return gltf.scene


def _compute_world_transforms(gltf, scene_index: int) -> Dict[int, tuple]:
    """从默认场景根节点 DFS，返回 {节点编号: 世界矩阵}。"""
    world: Dict[int, tuple] = {}

    def visit(index: int, parent):
        node = gltf.nodes[index]
        m = _mat_mul(parent, _node_local_matrix(node))
        world[index] = m
        for child in node.children or []:
            visit(child, m)

    for root in gltf.scenes[scene_index].nodes or []:
        visit(root, _IDENTITY)
    return world


def _resolve_zone_root(gltf, world: Dict[int, tuple], ref) -> int:
    """把工区根节点标识（名字或编号）解析为节点编号。"""
    if isinstance(ref, bool):
        raise ValueError(f"非法的工区根节点标识: {ref!r}")
    if isinstance(ref, int):
        if ref not in world:
            raise ValueError(f"工区根节点编号 {ref} 不在默认场景中")
        return ref
    if isinstance(ref, str):
        matches = [i for i in world
                   if gltf.nodes[i].name == ref]
        if not matches:
            raise ValueError(f"默认场景中找不到名为 {ref!r} 的工区根节点")
        if len(matches) > 1:
            raise ValueError(f"默认场景中存在多个名为 {ref!r} 的节点，请改用节点编号")
        return matches[0]
    raise ValueError(f"非法的工区根节点标识: {ref!r}")


def _collect_zone_records(gltf, blob: bytes, world: Dict[int, tuple],
                          root_index: int) -> List[tuple]:
    """收集根节点子树内所有三角形（世界坐标）。"""
    records: List[tuple] = []

    def visit(index: int):
        node = gltf.nodes[index]
        if node.mesh is not None:
            mesh = gltf.meshes[node.mesh]
            m = world[index]
            for prim_index, prim in enumerate(mesh.primitives or []):
                mode = prim.mode if prim.mode is not None else 4  # TRIANGLES
                if mode != 4:
                    continue  # 输入约定为普通三角形列表，跳过其他图元
                position = getattr(prim.attributes, "POSITION", None)
                if position is None:
                    raise ValueError(
                        f"节点 {index} 的图元 {prim_index} 缺少 POSITION 属性")
                positions = _read_accessor(gltf, blob, position)
                if prim.indices is not None:
                    indices = _read_accessor(gltf, blob, prim.indices)
                else:
                    indices = list(range(len(positions)))
                for tri_index in range(len(indices) // 3):
                    i0, i1, i2 = (indices[3 * tri_index],
                                  indices[3 * tri_index + 1],
                                  indices[3 * tri_index + 2])
                    records.append((index, prim_index, tri_index,
                                    _mat_apply(m, positions[i0]),
                                    _mat_apply(m, positions[i1]),
                                    _mat_apply(m, positions[i2])))
        for child in node.children or []:
            visit(child)

    visit(root_index)
    return records


# ---------------------------------------------------------------------------
# 公开入口
# ---------------------------------------------------------------------------

def build_pick_package(source, zones) -> bytes:
    """把一份静态 GLB 和指定工区打成二进制拾取包。

    :param source: GLB 文件路径、GLB 字节串，或已加载的 ``GLTF2`` 对象。
    :param zones:  ``{工区名: 根节点}`` 映射（或 ``[(名字, 根节点), ...]``），
        根节点用默认场景中的节点名（str）或节点编号（int）标识；
        根节点子树内的所有网格都属于该工区。
    :return: 拾取包字节串，可分片交给 :class:`PickPackageReceiver`。
    """
    if isinstance(zones, Mapping):
        zone_items = list(zones.items())
    else:
        zone_items = list(zones)
    if not zone_items:
        raise ValueError("至少需要一个工区")
    seen = set()
    for name, _root in zone_items:
        if not isinstance(name, str) or not name:
            raise ValueError(f"工区名必须是非空字符串: {name!r}")
        if name in seen:
            raise ValueError(f"工区名重复: {name!r}")
        seen.add(name)

    gltf, blob = _load_gltf(source)
    world = _compute_world_transforms(gltf, _default_scene_index(gltf))

    zone_blobs: List[Tuple[str, bytes, bytes]] = []
    for name, root_ref in zone_items:
        root_index = _resolve_zone_root(gltf, world, root_ref)
        records = _collect_zone_records(gltf, blob, world, root_index)
        data = _format.encode_zone_data(records)
        zone_blobs.append((name, data, _format.sha256(data)))

    header_size = _format.FIXED_HEADER_SIZE + sum(
        _format.ZONE_ENTRY_FIXED_SIZE + len(name.encode("utf-8"))
        for name, _data, _sha in zone_blobs)
    total_size = header_size + sum(len(data) for _n, data, _s in zone_blobs)

    entries = []
    payload = bytearray()
    offset = header_size
    for name, data, sha in zone_blobs:
        entries.append((name, offset, len(data), sha))
        payload += data
        offset += len(data)

    return _format.build_header(entries, total_size) + bytes(payload)
