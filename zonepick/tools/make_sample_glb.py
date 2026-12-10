"""构造测试/演示用的样例 GLB（两个工区、共享网格、独有设备）。

场景结构（默认场景）::

    AlphaRoot        平移 (10, 0, 0)                     —— 工区 alpha 的根
    ├─ AlphaPanel    共享网格 Panel，绕 X 轴旋转 90°（四元数 TRS）
    └─ AlphaDev      独有设备 DevA（非索引三角形），node.matrix = T(0,5,0)·S(2)
    BetaRoot         平移 (-10, 0, 0)                    —— 工区 beta 的根
    ├─ BetaPanel     共享网格 Panel，平移 (0,0,3) + 缩放 2
    └─ BetaDev       独有设备 DevB，绕 Y 轴旋转 180°

:func:`expected_triangles` 返回手工推算的世界坐标三角形，作为测试基准。
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

# 允许以 `python3 -I tools/make_sample_glb.py out.glb` 方式直接运行
_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "vendor"), "/workspace"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 节点在 gltf.nodes 中的编号（构造顺序固定）
NODE_ALPHA_ROOT = 0
NODE_ALPHA_PANEL = 1
NODE_ALPHA_DEV = 2
NODE_BETA_ROOT = 3
NODE_BETA_PANEL = 4
NODE_BETA_DEV = 5
NODE_BETA_PROP = 6  # 不挂网格的空节点（用于空工区测试）

# 工区名 -> 根节点名
ZONES = {"alpha": "AlphaRoot", "beta": "BetaRoot"}

# 网格
_PANEL_POS = [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0),
              (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)]
_PANEL_IDX = [0, 1, 2, 0, 2, 3]
_DEVA_POS = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]  # 非索引
_DEVB_POS = [(0.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0)]
_DEVB_IDX = [0, 1, 2]


def expected_triangles():
    """手工推算的世界坐标三角形：{工区: [(node, prim, tri, v0, v1, v2)]}。"""
    return {
        "alpha": [
            # AlphaPanel：Panel 绕 X 轴 +90°（(x,y,z)->(x,-z,y)）后平移 (10,0,0)
            (NODE_ALPHA_PANEL, 0, 0,
             (9.0, 0.0, -1.0), (11.0, 0.0, -1.0), (11.0, 0.0, 1.0)),
            (NODE_ALPHA_PANEL, 0, 1,
             (9.0, 0.0, -1.0), (11.0, 0.0, 1.0), (9.0, 0.0, 1.0)),
            # AlphaDev：DevA 缩放 2 后平移 (0,5,0)，再随根平移 (10,0,0)
            (NODE_ALPHA_DEV, 0, 0,
             (10.0, 5.0, 0.0), (14.0, 5.0, 0.0), (10.0, 9.0, 0.0)),
        ],
        "beta": [
            # BetaPanel：Panel 缩放 2、平移 (0,0,3)，再随根平移 (-10,0,0)
            (NODE_BETA_PANEL, 0, 0,
             (-12.0, -2.0, 3.0), (-8.0, -2.0, 3.0), (-8.0, 2.0, 3.0)),
            (NODE_BETA_PANEL, 0, 1,
             (-12.0, -2.0, 3.0), (-8.0, 2.0, 3.0), (-12.0, 2.0, 3.0)),
            # BetaDev：DevB 绕 Y 轴 180°（(x,y,z)->(-x,y,-z)）后随根平移
            (NODE_BETA_DEV, 0, 0,
             (-10.0, 0.0, 0.0), (-10.0, 3.0, 0.0), (-10.0, 0.0, -3.0)),
        ],
    }


def _pack_floats(vectors):
    return b"".join(struct.pack("<3f", *v) for v in vectors)


def _pack_u16(values):
    return struct.pack("<" + "H" * len(values), *values)


def build_sample(path) -> None:
    """把样例 GLB 写入 ``path``。"""
    from pygltflib import (GLTF2, Accessor, Asset, Attributes, Buffer,
                           BufferView, Mesh, Node, Primitive, Scene)

    chunks = []
    views = []
    accessors = []
    blob = bytearray()

    def add_positions(vectors):
        offset = len(blob)
        data = _pack_floats(vectors)
        blob.extend(data)
        views.append(BufferView(buffer=0, byteOffset=offset,
                                byteLength=len(data), target=34962))
        accessors.append(Accessor(
            bufferView=len(views) - 1, byteOffset=0, componentType=5126,
            count=len(vectors), type="VEC3",
            max=[max(v[i] for v in vectors) for i in range(3)],
            min=[min(v[i] for v in vectors) for i in range(3)]))
        return len(accessors) - 1

    def add_indices(values):
        offset = len(blob)
        data = _pack_u16(values)
        blob.extend(data)
        views.append(BufferView(buffer=0, byteOffset=offset,
                                byteLength=len(data), target=34963))
        accessors.append(Accessor(
            bufferView=len(views) - 1, byteOffset=0, componentType=5123,
            count=len(values), type="SCALAR"))
        return len(accessors) - 1

    acc_panel_pos = add_positions(_PANEL_POS)
    acc_panel_idx = add_indices(_PANEL_IDX)
    acc_deva_pos = add_positions(_DEVA_POS)          # 非索引图元
    acc_devb_pos = add_positions(_DEVB_POS)
    acc_devb_idx = add_indices(_DEVB_IDX)

    meshes = [
        Mesh(name="Panel", primitives=[Primitive(
            attributes=Attributes(POSITION=acc_panel_pos),
            indices=acc_panel_idx, mode=4)]),
        Mesh(name="DevA", primitives=[Primitive(
            attributes=Attributes(POSITION=acc_deva_pos), mode=4)]),
        Mesh(name="DevB", primitives=[Primitive(
            attributes=Attributes(POSITION=acc_devb_pos),
            indices=acc_devb_idx, mode=4)]),
    ]

    cos45 = math.cos(math.pi / 4)
    nodes = [
        Node(name="AlphaRoot", translation=[10.0, 0.0, 0.0],
             children=[NODE_ALPHA_PANEL, NODE_ALPHA_DEV]),
        Node(name="AlphaPanel", mesh=0, rotation=[cos45, 0.0, 0.0, cos45]),
        # node.matrix（列主序）：T(0,5,0) · S(2)
        Node(name="AlphaDev", mesh=1,
             matrix=[2.0, 0.0, 0.0, 0.0,
                     0.0, 2.0, 0.0, 0.0,
                     0.0, 0.0, 2.0, 0.0,
                     0.0, 5.0, 0.0, 1.0]),
        Node(name="BetaRoot", translation=[-10.0, 0.0, 0.0],
             children=[NODE_BETA_PANEL, NODE_BETA_DEV, NODE_BETA_PROP]),
        Node(name="BetaPanel", mesh=0,
             translation=[0.0, 0.0, 3.0], scale=[2.0, 2.0, 2.0]),
        Node(name="BetaDev", mesh=2, rotation=[0.0, 1.0, 0.0, 0.0]),
        Node(name="BetaProp", translation=[1.0, 1.0, 1.0]),  # 无网格
    ]

    gltf = GLTF2(asset=Asset(version="2.0", generator="zonepick-sample"),
                 scene=0,
                 scenes=[Scene(name="Scene", nodes=[NODE_ALPHA_ROOT,
                                                    NODE_BETA_ROOT])],
                 nodes=nodes, meshes=meshes,
                 accessors=accessors, bufferViews=views,
                 buffers=[Buffer(byteLength=len(blob))])
    gltf.set_binary_blob(bytes(blob))
    if not gltf.save_binary(str(path)):
        raise IOError(f"无法写出样例 GLB: {path}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "sample.glb"
    build_sample(out)
    print(f"已写出样例 GLB: {out}")
