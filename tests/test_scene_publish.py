#!/usr/bin/env python3
"""Unittest coverage for scene_publish.

Run: python3 -I /workspace/tests/test_scene_publish.py
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from scene_publish import (  # noqa: E402
    PublishResult,
    ScenePublishError,
    publish_scene,
)

# ---------------------------------------------------------------------------
# 独立的 GLB 读取/解码工具（不依赖被测模块，用于交叉验证成品字节）
# ---------------------------------------------------------------------------

COMP_FMT = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
COMP_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
TYPE_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def read_glb(source):
    """返回 (gltf dict, bin bytes, 原始字节)。"""
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF", "bad magic"
    assert version == 2, "bad version"
    assert total == len(data), "length mismatch"
    pos = 12
    gltf = None
    bin_data = b""
    while pos < total:
        (chunk_length,) = struct.unpack_from("<I", data, pos)
        chunk_type = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + chunk_length]
        assert len(payload) == chunk_length, "truncated chunk"
        if chunk_type == b"JSON":
            gltf = json.loads(payload.decode("utf-8"))
        elif chunk_type == b"BIN\x00":
            bin_data = payload
        pos += 8 + chunk_length
    assert gltf is not None
    return gltf, bin_data, bytes(data)


def decode_accessor(gltf, bin_data, index):
    """把访问器解码为元素元组列表（应用稀疏覆盖）。"""
    accessor = gltf["accessors"][index]
    n = TYPE_N[accessor["type"]]
    fmt = COMP_FMT[accessor["componentType"]]
    size = COMP_SIZE[accessor["componentType"]]
    count = accessor["count"]
    elem = n * size
    if "bufferView" in accessor:
        view = gltf["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride", elem)
        elements = [struct.unpack_from(f"<{n}{fmt}", bin_data, start + i * stride)
                    for i in range(count)]
    else:
        elements = [(0,) * n for _ in range(count)]
    sparse = accessor.get("sparse")
    if sparse:
        index_view = gltf["bufferViews"][sparse["indices"]["bufferView"]]
        value_view = gltf["bufferViews"][sparse["values"]["bufferView"]]
        index_fmt = {5121: "B", 5123: "H", 5125: "I"}[sparse["indices"]["componentType"]]
        index_size = COMP_SIZE[sparse["indices"]["componentType"]]
        for k in range(sparse["count"]):
            io = (index_view.get("byteOffset", 0)
                  + sparse["indices"].get("byteOffset", 0) + k * index_size)
            (target,) = struct.unpack_from(f"<{index_fmt}", bin_data, io)
            vo = (value_view.get("byteOffset", 0)
                  + sparse["values"].get("byteOffset", 0) + k * elem)
            elements[target] = struct.unpack_from(f"<{n}{fmt}", bin_data, vo)
    return elements


def f32_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def u16_bytes(values):
    return struct.pack(f"<{len(values)}H", *values)


def flat(vectors):
    return [c for v in vectors for c in v]


def f32(value):
    return struct.pack("<f", value)


# ---------------------------------------------------------------------------
# 样机/备选双场景 GLB 夹具
# ---------------------------------------------------------------------------

PROTO_POS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
PROTO_NRM = [(0.0, 0.0, 1.0)] * 4
PROTO_UV = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
ALT_UV = [(999.5, 888.25)] * 3
PROTO_COL = [(1.0, 0.0, 0.0)] * 4
ALT_SECRET = [(31337.5, 2718.25, 3141.5)] * 4
ALT_POS = [(12345.678, 1.0, 2.0), (3.0, 12345.678, 4.0), (5.0, 6.0, 12345.678)]
PROTO_INDICES = [0, 1, 2, 0, 2, 3]
MORPH_BASE = [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1), (0.2, 0.2, 0.0)]
MORPH_SPARSE_INDEX = [1, 3]
MORPH_SPARSE_VALUES = [(9.9, 8.8, 7.7), (6.6, 5.5, 4.4)]
IBM_FLAT = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 4.0, 5.0, 6.0, 1.0,
]
ANIM0_T = [0.0, 1.0, 2.0, 3.0]
ANIM0_V = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0)]
ANIM1_T = [0.0, 1.0]
ANIM1_V = [(777.125, 777.125, 777.125)] * 2
ANIM2A_T = [0.0, 1.5]
ANIM2A_V = [(0.0, 0.0, 0.0, 1.0)] * 3 + [(0.0, 0.70710678, 0.0, 0.70710678)] * 3
ANIM2B_T = [0.0, 2.0]
ANIM2B_V = [(555.25, 555.25, 555.25)] * 2

PNG0 = bytes.fromhex(
    "89504e470d0a1a0a"
    "0000000d494844520000000100000001080600000" "01f15c489"
    "0000000a49444154789c630001000005000" "1" "0d0a2db4"
    "0000000049454e44ae426082"
)
ALT_IMG = b"\x89PNG\r\n\x1a\n" + b"SECRET-ALT-IMAGE-MARKER" + b"\x00" * 8


class _SampleBuilder:
    def __init__(self):
        self.bin = bytearray()
        self.views = []
        self.accessors = []

    def view(self, payload, stride=None, target=None):
        while len(self.bin) % 4:
            self.bin += b"\x00"
        offset = len(self.bin)
        self.bin += payload
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
        if stride is not None:
            view["byteStride"] = stride
        if target is not None:
            view["target"] = target
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, **kwargs):
        self.accessors.append(kwargs)
        return len(self.accessors) - 1


def build_sample(mutate=None):
    """构建双场景 GLB；mutate(gltf, bin, info) 可在组装前注入坏数据。"""
    b = _SampleBuilder()

    # 交错布局：样机 POSITION + NORMAL 共用 stride=24 的 bufferView
    interleaved = b"".join(f32_bytes(list(p) + list(n)) for p, n in zip(PROTO_POS, PROTO_NRM))
    bv_inter = b.view(interleaved, stride=24, target=34962)
    a_pos = b.accessor(bufferView=bv_inter, byteOffset=0, componentType=5126,
                       count=4, type="VEC3", min=[0.0, 0.0, 0.0], max=[1.0, 1.0, 0.0])
    a_nrm = b.accessor(bufferView=bv_inter, byteOffset=12, componentType=5126, count=4, type="VEC3")

    # 索引
    bv_idx = b.view(u16_bytes(PROTO_INDICES), target=34963)
    a_idx = b.accessor(bufferView=bv_idx, componentType=5123, count=6, type="SCALAR",
                       min=[0], max=[3])

    # 同一 bufferView 的不同字段：样机 UV（前段）+ 备选 UV（后段）
    bv_uv = b.view(f32_bytes(flat(PROTO_UV) + flat(ALT_UV)), target=34962)
    a_uv_proto = b.accessor(bufferView=bv_uv, byteOffset=0, componentType=5126, count=4, type="VEC2")
    a_uv_alt = b.accessor(bufferView=bv_uv, byteOffset=32, componentType=5126, count=3, type="VEC2")

    # 交错共用：样机 COLOR_0 与备选专用数据交错在同一 bufferView
    interleaved2 = b"".join(f32_bytes(list(c) + list(s)) for c, s in zip(PROTO_COL, ALT_SECRET))
    bv_inter2 = b.view(interleaved2, stride=24, target=34962)
    a_col = b.accessor(bufferView=bv_inter2, byteOffset=0, componentType=5126, count=4, type="VEC3")
    a_secret = b.accessor(bufferView=bv_inter2, byteOffset=12, componentType=5126, count=4, type="VEC3")

    # 备选网格位置
    bv_alt = b.view(f32_bytes(flat(ALT_POS)), target=34962)
    a_alt_pos = b.accessor(bufferView=bv_alt, componentType=5126, count=3, type="VEC3")

    # 稀疏访问器：样机形变
    bv_morph = b.view(f32_bytes(flat(MORPH_BASE)), target=34962)
    bv_sidx = b.view(u16_bytes(MORPH_SPARSE_INDEX))
    bv_sval = b.view(f32_bytes(flat(MORPH_SPARSE_VALUES)))
    a_morph = b.accessor(bufferView=bv_morph, componentType=5126, count=4, type="VEC3",
                         sparse={"count": 2,
                                 "indices": {"bufferView": bv_sidx, "componentType": 5123},
                                 "values": {"bufferView": bv_sval}})

    # 无 bufferView 的稀疏访问器（基值全零，只有覆盖值）
    bv_sidx2 = b.view(u16_bytes([0, 2]))
    bv_sval2 = b.view(f32_bytes(flat([(1.1, 2.2, 3.3), (4.4, 5.5, 6.6)])))
    a_morph2 = b.accessor(componentType=5126, count=4, type="VEC3",
                          sparse={"count": 2,
                                  "indices": {"bufferView": bv_sidx2, "componentType": 5123},
                                  "values": {"bufferView": bv_sval2}})

    # 蒙皮反向绑定矩阵
    bv_ibm = b.view(f32_bytes(IBM_FLAT))
    a_ibm = b.accessor(bufferView=bv_ibm, componentType=5126, count=2, type="MAT4")

    # 动画采样器数据
    def anim(times, values, accessor_type, interpolation):
        bv_t = b.view(f32_bytes(times))
        a_t = b.accessor(bufferView=bv_t, componentType=5126, count=len(times),
                         type="SCALAR", min=[min(times)], max=[max(times)])
        bv_v = b.view(f32_bytes(flat(values)))
        a_v = b.accessor(bufferView=bv_v, componentType=5126, count=len(values), type=accessor_type)
        return {"input": a_t, "output": a_v, "interpolation": interpolation}

    s0 = anim(ANIM0_T, ANIM0_V, "VEC3", "LINEAR")        # 样机动作
    s1 = anim(ANIM1_T, ANIM1_V, "VEC3", "STEP")          # 备选专有动作
    s2a = anim(ANIM2A_T, ANIM2A_V, "VEC4", "CUBICSPLINE")  # 混合动作：样机通道
    s2b = anim(ANIM2B_T, ANIM2B_V, "VEC3", "LINEAR")       # 混合动作：备选通道

    bv_img0 = b.view(PNG0)
    bv_img1 = b.view(ALT_IMG)

    gltf = {
        "asset": {"version": "2.0", "generator": "scene-publish-tests"},
        "scene": 1,  # 源文件默认场景是备选，发布后必须变成所选场景
        "scenes": [
            {"name": "Prototype", "nodes": [0]},
            {"name": "Alt", "nodes": [5]},
        ],
        "nodes": [
            {"name": "ProtoRoot", "translation": [1.0, 2.0, 3.0], "children": [1, 2, 3]},
            {"name": "ProtoMesh", "mesh": 0, "skin": 0},
            {"name": "ProtoCam", "camera": 0, "rotation": [0.0, 0.0, 0.0, 1.0]},
            {"name": "JointA", "rotation": [0.0, 0.0, 0.0, 1.0], "children": [4]},
            {"name": "JointB", "translation": [0.0, 1.0, 0.0]},
            {"name": "AltRoot", "mesh": 1, "scale": [2.0, 2.0, 2.0]},
        ],
        "meshes": [
            {"name": "ProtoMesh", "weights": [0.5, 0.25],
             "primitives": [{
                 "attributes": {"POSITION": a_pos, "NORMAL": a_nrm,
                                "TEXCOORD_0": a_uv_proto, "COLOR_0": a_col},
                 "indices": a_idx, "material": 0,
                 "targets": [{"POSITION": a_morph}, {"POSITION": a_morph2}],
             }]},
            {"name": "AltMesh",
             "primitives": [{
                 "attributes": {"POSITION": a_alt_pos, "TEXCOORD_0": a_uv_alt,
                                "NORMAL": a_nrm, "_SECRET": a_secret},
                 "material": 1,
             }]},
        ],
        "materials": [
            {"name": "ProtoMat",
             "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                      "metallicRoughnessTexture": {"index": 0}},
             "emissiveTexture": {"index": 0}, "doubleSided": True},
            {"name": "AltMat",
             "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
        ],
        "textures": [{"sampler": 0, "source": 0}, {"source": 1}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        "images": [{"name": "proto", "mimeType": "image/png", "bufferView": bv_img0},
                   {"name": "alt", "mimeType": "image/png", "bufferView": bv_img1}],
        "cameras": [{"name": "ProtoCam", "type": "perspective",
                     "perspective": {"yfov": 0.7, "znear": 0.1, "zfar": 100.0}}],
        "skins": [{"joints": [3, 4], "skeleton": 3, "inverseBindMatrices": a_ibm}],
        "animations": [
            {"name": "ProtoSpin", "channels": [
                {"sampler": 0, "target": {"node": 1, "path": "translation"}}],
             "samplers": [s0]},
            {"name": "AltOnly", "channels": [
                {"sampler": 0, "target": {"node": 5, "path": "scale"}}],
             "samplers": [s1]},
            {"name": "Mixed", "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                {"sampler": 1, "target": {"node": 5, "path": "translation"}}],
             "samplers": [s2a, s2b]},
        ],
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [],
    }
    info = {
        "a_pos": a_pos, "a_nrm": a_nrm, "a_idx": a_idx,
        "a_uv_proto": a_uv_proto, "a_uv_alt": a_uv_alt,
        "a_col": a_col, "a_secret": a_secret, "a_alt_pos": a_alt_pos,
        "a_morph": a_morph, "a_morph2": a_morph2, "a_ibm": a_ibm,
        "a_t0": s0["input"], "a_v0": s0["output"],
        "a_t1": s1["input"], "a_v1": s1["output"],
        "a_t2": s2a["input"], "a_v2": s2a["output"],
        "a_t3": s2b["input"], "a_v3": s2b["output"],
        "bv_inter": bv_inter, "bv_uv": bv_uv, "bv_inter2": bv_inter2,
        "bv_sidx": bv_sidx, "bv_img0": bv_img0, "bv_img1": bv_img1,
    }
    if mutate is not None:
        mutate(gltf, b.bin, info)
    bin_chunk = bytes(b.bin)
    bin_chunk += b"\x00" * ((-len(bin_chunk)) % 4)
    gltf["buffers"] = [{"byteLength": len(bin_chunk)}]
    json_chunk = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    glb = (struct.pack("<4sII", b"glTF", 2, total)
           + struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk
           + struct.pack("<I4s", len(bin_chunk), b"BIN\x00") + bin_chunk)
    return glb, info


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

class ScenePublishTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="scene-publish-test-"))
        cls.glb, cls.info = build_sample()
        cls.src = cls.tmp / "sample.glb"
        cls.src.write_bytes(cls.glb)
        cls.src_gltf, cls.src_bin, _ = read_glb(cls.glb)

    @classmethod
    def tearDownClass(cls):
        for path in cls.tmp.glob("*"):
            path.unlink()
        cls.tmp.rmdir()

    def out_path(self, name="out.glb"):
        return self.tmp / name

    def publish(self, scene_index=0, name="out.glb", source=None):
        out = self.out_path(name)
        result = publish_scene(str(source or self.src), scene_index, str(out))
        self.assertIsInstance(result, PublishResult)
        return out, result

    def assert_reject(self, glb_bytes, scene_index=0, *, substr=None, accessor=None,
                      block=None, name="reject.glb"):
        src = self.out_path(f"bad-{name}")
        src.write_bytes(glb_bytes)
        out = self.out_path(name)
        with self.assertRaises(ScenePublishError) as ctx:
            publish_scene(str(src), scene_index, str(out))
        err = ctx.exception
        if substr is not None:
            self.assertIn(substr, str(err))
        if accessor is not None:
            self.assertEqual(err.accessor, accessor)
        if block is not None:
            self.assertEqual(err.block, block)
        self.assertFalse(out.exists(), "拒收时不应留下成品")
        return err

    # ---- 结构与内容保留 ----

    def test_scene_list_and_default(self):
        out, _ = self.publish(0)
        gltf, _, _ = read_glb(out)
        self.assertEqual(len(gltf["scenes"]), 1)
        self.assertEqual(gltf["scenes"][0]["name"], "Prototype")
        self.assertEqual(gltf["scene"], 0)
        self.assertEqual(gltf["asset"]["version"], "2.0")
        self.assertEqual(len(gltf["buffers"]), 1)
        self.assertNotIn("uri", gltf["buffers"][0])

    def test_nodes_hierarchy_and_transforms(self):
        out, _ = self.publish(0)
        gltf, _, _ = read_glb(out)
        names = [n["name"] for n in gltf["nodes"]]
        self.assertEqual(names, ["ProtoRoot", "ProtoMesh", "ProtoCam", "JointA", "JointB"])
        root, mesh_node, cam_node, joint_a, joint_b = gltf["nodes"]
        self.assertEqual(root["translation"], [1.0, 2.0, 3.0])
        self.assertEqual(root["children"], [1, 2, 3])
        self.assertEqual(mesh_node["mesh"], 0)
        self.assertEqual(mesh_node["skin"], 0)
        self.assertEqual(cam_node["camera"], 0)
        self.assertEqual(cam_node["rotation"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(joint_a["children"], [4])
        self.assertEqual(joint_b["translation"], [0.0, 1.0, 0.0])
        self.assertEqual(gltf["scenes"][0]["nodes"], [0])

    def test_mesh_data_decodes_identically(self):
        out, _ = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        info = self.info
        src = (self.src_gltf, self.src_bin)
        primitive = gltf["meshes"][0]["primitives"][0]
        attributes = primitive["attributes"]
        # 交错属性（POSITION/NORMAL、COLOR_0）解交错后解码值不变
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["POSITION"]),
                         decode_accessor(*src, info["a_pos"]))
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["NORMAL"]),
                         decode_accessor(*src, info["a_nrm"]))
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["COLOR_0"]),
                         decode_accessor(*src, info["a_col"]))
        # 共用 bufferView 前段的 UV
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["TEXCOORD_0"]),
                         decode_accessor(*src, info["a_uv_proto"]))
        self.assertEqual(decode_accessor(gltf, bin_data, primitive["indices"]),
                         decode_accessor(*src, info["a_idx"]))
        # 稀疏形变：应用覆盖后解码值不变
        self.assertEqual(decode_accessor(gltf, bin_data, primitive["targets"][0]["POSITION"]),
                         decode_accessor(*src, info["a_morph"]))
        self.assertEqual(gltf["meshes"][0]["weights"], [0.5, 0.25])
        self.assertEqual(gltf["meshes"][0]["name"], "ProtoMesh")

    def test_sparse_structure_preserved(self):
        out, _ = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        primitive = gltf["meshes"][0]["primitives"][0]
        morph = gltf["accessors"][primitive["targets"][0]["POSITION"]]
        self.assertIn("sparse", morph)
        self.assertEqual(morph["sparse"]["count"], 2)
        self.assertEqual(morph["sparse"]["indices"]["componentType"], 5123)
        index_view = gltf["bufferViews"][morph["sparse"]["indices"]["bufferView"]]
        start = index_view["byteOffset"]
        self.assertEqual(struct.unpack_from("<2H", bin_data, start), (1, 3))

    def test_sparse_accessor_without_base_buffer_view(self):
        out, _ = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        primitive = gltf["meshes"][0]["primitives"][0]
        morph2 = gltf["accessors"][primitive["targets"][1]["POSITION"]]
        # 源访问器没有 bufferView（基值全零），成品同样不带 bufferView
        self.assertNotIn("bufferView", self.src_gltf["accessors"][self.info["a_morph2"]])
        self.assertNotIn("bufferView", morph2)
        self.assertIn("sparse", morph2)
        self.assertEqual(decode_accessor(gltf, bin_data, primitive["targets"][1]["POSITION"]),
                         decode_accessor(self.src_gltf, self.src_bin, self.info["a_morph2"]))
        expected = [(struct.unpack("<f", f32(v))[0] for v in vector)
                    for vector in [(1.1, 2.2, 3.3), (0.0, 0.0, 0.0), (4.4, 5.5, 6.6), (0.0, 0.0, 0.0)]]
        self.assertEqual(decode_accessor(gltf, bin_data, primitive["targets"][1]["POSITION"]),
                         [tuple(e) for e in expected])

    def test_material_texture_image_preserved(self):
        out, _ = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        self.assertEqual(len(gltf["materials"]), 1)
        material = gltf["materials"][0]
        self.assertEqual(material["name"], "ProtoMat")
        self.assertTrue(material["doubleSided"])
        pbr = material["pbrMetallicRoughness"]
        self.assertEqual(pbr["baseColorTexture"]["index"], 0)
        self.assertEqual(pbr["metallicRoughnessTexture"]["index"], 0)
        self.assertEqual(material["emissiveTexture"]["index"], 0)
        self.assertEqual(len(gltf["textures"]), 1)
        self.assertEqual(gltf["textures"][0], {"sampler": 0, "source": 0})
        self.assertEqual(gltf["samplers"], [{"magFilter": 9729, "minFilter": 9987}])
        self.assertEqual(len(gltf["images"]), 1)
        image = gltf["images"][0]
        self.assertEqual(image["mimeType"], "image/png")
        view = gltf["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        self.assertEqual(bin_data[start:start + view["byteLength"]], PNG0)

    def test_camera_and_skin_preserved(self):
        out, _ = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        self.assertEqual(len(gltf["cameras"]), 1)
        camera = gltf["cameras"][0]
        self.assertEqual(camera["type"], "perspective")
        self.assertEqual(camera["perspective"]["yfov"], 0.7)
        self.assertEqual(camera["perspective"]["znear"], 0.1)
        self.assertEqual(len(gltf["skins"]), 1)
        skin = gltf["skins"][0]
        self.assertEqual([gltf["nodes"][j]["name"] for j in skin["joints"]],
                         ["JointA", "JointB"])
        self.assertEqual(gltf["nodes"][skin["skeleton"]]["name"], "JointA")
        self.assertEqual(decode_accessor(gltf, bin_data, skin["inverseBindMatrices"]),
                         decode_accessor(self.src_gltf, self.src_bin, self.info["a_ibm"]))

    def test_animation_channels_filtered(self):
        out, result = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        animations = gltf["animations"]
        self.assertEqual([a["name"] for a in animations], ["ProtoSpin", "Mixed"])
        self.assertEqual(result.animations, 2)
        self.assertEqual(result.animations_removed, 1)
        self.assertEqual(result.channels_kept, 2)
        self.assertEqual(result.channels_removed, 2)
        # ProtoSpin：通道指向 ProtoMesh 节点，采样值不变
        spin = animations[0]
        self.assertEqual(len(spin["channels"]), 1)
        channel = spin["channels"][0]
        self.assertEqual(gltf["nodes"][channel["target"]["node"]]["name"], "ProtoMesh")
        self.assertEqual(channel["target"]["path"], "translation")
        sampler = spin["samplers"][channel["sampler"]]
        self.assertEqual(sampler["interpolation"], "LINEAR")
        self.assertEqual(decode_accessor(gltf, bin_data, sampler["input"]),
                         decode_accessor(self.src_gltf, self.src_bin, self.info["a_t0"]))
        self.assertEqual(decode_accessor(gltf, bin_data, sampler["output"]),
                         decode_accessor(self.src_gltf, self.src_bin, self.info["a_v0"]))
        # Mixed：只保留指向样机节点的通道，插值保留
        mixed = animations[1]
        self.assertEqual(len(mixed["channels"]), 1)
        self.assertEqual(len(mixed["samplers"]), 1)
        channel = mixed["channels"][0]
        self.assertEqual(gltf["nodes"][channel["target"]["node"]]["name"], "ProtoRoot")
        self.assertEqual(channel["target"]["path"], "rotation")
        sampler = mixed["samplers"][channel["sampler"]]
        self.assertEqual(sampler["interpolation"], "CUBICSPLINE")
        self.assertEqual(decode_accessor(gltf, bin_data, sampler["output"]),
                         decode_accessor(self.src_gltf, self.src_bin, self.info["a_v2"]))

    # ---- 未发布资源不得出现在成品中 ----

    def test_unpublished_resources_absent_from_bytes(self):
        out, _ = self.publish(0)
        blob = out.read_bytes()
        leak_floats = [12345.678, 999.5, 888.25, 31337.5, 2718.25, 3141.5, 777.125, 555.25]
        for value in leak_floats:
            self.assertNotIn(f32(value), blob, f"未发布数据 {value} 出现在成品中")
        self.assertNotIn(b"SECRET-ALT-IMAGE-MARKER", blob)
        self.assertNotIn(ALT_IMG, blob)

    def test_unpublished_names_absent_from_json(self):
        out, _ = self.publish(0)
        gltf, _, raw = read_glb(out)
        json_chunk = raw[20:20 + struct.unpack_from("<I", raw, 12)[0]].decode("utf-8")
        for name in ['"AltRoot"', '"AltMesh"', '"AltMat"', '"AltOnly"', '"_SECRET"', '"Alt"']:
            self.assertNotIn(name, json_chunk, f"未发布名称 {name} 出现在成品 JSON 中")
        self.assertNotIn("extensionsUsed", gltf)
        self.assertNotIn("extensionsRequired", gltf)

    def test_bin_zero_outside_used_ranges(self):
        out, _ = self.publish(0)
        gltf, bin_data, _ = read_glb(out)
        views = gltf["bufferViews"]
        used = bytearray(len(bin_data))
        for view in views:
            start = view.get("byteOffset", 0)
            used[start:start + view["byteLength"]] = b"\x01" * view["byteLength"]
        for i, byte in enumerate(bin_data):
            if not used[i]:
                self.assertEqual(byte, 0, f"BIN 偏移 {i} 应为 0，实际 {byte}")
        # 每个 bufferView 都必须被访问器或图片引用（无残留数据段）
        referenced = set()
        for accessor in gltf["accessors"]:
            if "bufferView" in accessor:
                referenced.add(accessor["bufferView"])
            sparse = accessor.get("sparse")
            if sparse:
                referenced.add(sparse["indices"]["bufferView"])
                referenced.add(sparse["values"]["bufferView"])
        for image in gltf["images"]:
            referenced.add(image["bufferView"])
        self.assertEqual(referenced, set(range(len(views))))

    # ---- 反向发布 ----

    def test_publish_other_scene(self):
        out, _ = self.publish(1, name="alt.glb")
        gltf, bin_data, raw = read_glb(out)
        self.assertEqual([s["name"] for s in gltf["scenes"]], ["Alt"])
        self.assertEqual(gltf["scene"], 0)
        self.assertEqual([n["name"] for n in gltf["nodes"]], ["AltRoot"])
        self.assertEqual(gltf["nodes"][0]["scale"], [2.0, 2.0, 2.0])
        primitive = gltf["meshes"][0]["primitives"][0]
        attributes = primitive["attributes"]
        src = (self.src_gltf, self.src_bin)
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["POSITION"]),
                         decode_accessor(*src, self.info["a_alt_pos"]))
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["TEXCOORD_0"]),
                         decode_accessor(*src, self.info["a_uv_alt"]))
        # 交错字段这次属于发布内容，必须完整保留
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["_SECRET"]),
                         decode_accessor(*src, self.info["a_secret"]))
        # 与样机场景共用的访问器（NORMAL）也必须保留且解码一致
        self.assertEqual(decode_accessor(gltf, bin_data, attributes["NORMAL"]),
                         decode_accessor(*src, self.info["a_nrm"]))
        self.assertEqual([m["name"] for m in gltf["materials"]], ["AltMat"])
        image = gltf["images"][0]
        view = gltf["bufferViews"][image["bufferView"]]
        self.assertEqual(bin_data[view["byteOffset"]:view["byteOffset"] + view["byteLength"]],
                         ALT_IMG)
        # 动画：AltOnly 完整保留（STEP 插值），Mixed 只留备选通道
        self.assertEqual([a["name"] for a in gltf["animations"]], ["AltOnly", "Mixed"])
        self.assertEqual(gltf["animations"][0]["samplers"][0]["interpolation"], "STEP")
        mixed = gltf["animations"][1]
        self.assertEqual(len(mixed["channels"]), 1)
        self.assertEqual(mixed["channels"][0]["target"]["path"], "translation")
        sampler = mixed["samplers"][mixed["channels"][0]["sampler"]]
        self.assertEqual(decode_accessor(gltf, bin_data, sampler["output"]),
                         decode_accessor(*src, self.info["a_v3"]))
        # 样机数据不得出现
        json_chunk = raw[20:20 + struct.unpack_from("<I", raw, 12)[0]].decode("utf-8")
        for name in ['"ProtoRoot"', '"ProtoMesh"', '"ProtoMat"', '"ProtoSpin"', '"JointA"']:
            self.assertNotIn(name, json_chunk)
        self.assertNotIn(f32(9.9), raw)          # 样机稀疏覆盖值
        self.assertNotIn(f32(0.70710678), raw)   # 样机旋转动画
        self.assertNotIn(PNG0, raw)              # 样机图片

    # ---- 容器级拒收 ----

    def test_invalid_container_header(self):
        glb, _ = self.glb, self.info
        bad_magic = b"XXXX" + glb[4:]
        self.assert_reject(bad_magic, substr="magic", block="头部", name="magic.glb")
        bad_version = bytearray(glb)
        struct.pack_into("<I", bad_version, 4, 1)
        self.assert_reject(bytes(bad_version), substr="版本", block="头部", name="version.glb")
        self.assert_reject(glb + b"TRAILING", substr="总长", block="头部", name="trailing.glb")
        self.assert_reject(glb[:8], substr="头", block="头部", name="short.glb")

    def test_truncated_chunks_identified(self):
        glb = self.glb
        # 从 JSON 块中部截断
        err = self.assert_reject(glb[:12 + 8 + 10], substr="截断", name="cut-json.glb")
        self.assertEqual(err.block, "块 0 (JSON)")
        # 从 BIN 块中部截断
        err = self.assert_reject(glb[:-7], substr="截断", name="cut-bin.glb")
        self.assertEqual(err.block, "块 1 (BIN)")
        # JSON 块声明长度撒谎（文件完整）
        lied = bytearray(glb)
        struct.pack_into("<I", lied, 12, 10 ** 6)
        err = self.assert_reject(bytes(lied), substr="截断", name="lied.glb")
        self.assertEqual(err.block, "块 0 (JSON)")

    # ---- 访问器级拒收 ----

    def test_illegal_stride_rejected(self):
        def mutate(gltf, bin_data, info):
            gltf["bufferViews"][info["bv_inter"]]["byteStride"] = 3
        glb, info = build_sample(mutate)
        self.assert_reject(glb, substr="步幅", accessor=info["a_pos"], name="stride.glb")

    def test_accessor_overflow_rejected(self):
        def mutate(gltf, bin_data, info):
            gltf["accessors"][info["a_idx"]]["count"] = 60000
        glb, info = build_sample(mutate)
        self.assert_reject(glb, substr="越界", accessor=info["a_idx"], name="overflow.glb")

    def test_sparse_duplicate_rejected(self):
        def mutate(gltf, bin_data, info):
            offset = gltf["bufferViews"][info["bv_sidx"]]["byteOffset"]
            struct.pack_into("<HH", bin_data, offset, 1, 1)
        glb, info = build_sample(mutate)
        self.assert_reject(glb, substr="重复", accessor=info["a_morph"], name="sparse-dup.glb")

    def test_sparse_out_of_bounds_rejected(self):
        def mutate(gltf, bin_data, info):
            offset = gltf["bufferViews"][info["bv_sidx"]]["byteOffset"]
            struct.pack_into("<HH", bin_data, offset, 1, 4)
        glb, info = build_sample(mutate)
        self.assert_reject(glb, substr="越界", accessor=info["a_morph"], name="sparse-oob.glb")

    def test_corruption_only_in_unpublished_scene_still_delivers(self):
        def mutate(gltf, bin_data, info):
            # 备选网格的位置访问器元素越界：只服务未发布内容
            gltf["accessors"][info["a_alt_pos"]]["count"] = 100
        glb, info = build_sample(mutate)
        src = self.out_path("corrupt-alt.glb")
        src.write_bytes(glb)
        # 发布样机场景：不受影响，成品合法
        out, _ = self.publish(0, name="still-ok.glb", source=src)
        gltf, bin_data, _ = read_glb(out)
        primitive = gltf["meshes"][0]["primitives"][0]
        self.assertEqual(decode_accessor(gltf, bin_data, primitive["attributes"]["POSITION"]),
                         decode_accessor(self.src_gltf, self.src_bin, self.info["a_pos"]))
        # 发布备选场景：坏访问器在发布范围内，必须定位并拒收
        with self.assertRaises(ScenePublishError) as ctx:
            publish_scene(str(src), 1, str(self.out_path("alt-reject.glb")))
        self.assertEqual(ctx.exception.accessor, info["a_alt_pos"])
        self.assertFalse(self.out_path("alt-reject.glb").exists())

    # ---- 拒收时的文件语义与进程复用 ----

    def test_rejection_preserves_existing_output(self):
        def mutate(gltf, bin_data, info):
            gltf["accessors"][info["a_idx"]]["count"] = 60000
        glb, _ = build_sample(mutate)
        src = self.out_path("corrupt.glb")
        src.write_bytes(glb)
        out = self.out_path("existing.glb")
        out.write_bytes(b"ORIGINAL-CONTENT")
        with self.assertRaises(ScenePublishError):
            publish_scene(str(src), 0, str(out))
        self.assertEqual(out.read_bytes(), b"ORIGINAL-CONTENT")

    def test_rejection_leaves_no_output_and_process_reusable(self):
        def mutate(gltf, bin_data, info):
            gltf["accessors"][info["a_idx"]]["count"] = 60000
        glb, _ = build_sample(mutate)
        src = self.out_path("corrupt2.glb")
        src.write_bytes(glb)
        out = self.out_path("no-output.glb")
        self.assertFalse(out.exists())
        with self.assertRaises(ScenePublishError):
            publish_scene(str(src), 0, str(out))
        self.assertFalse(out.exists())
        self.assertEqual(list(self.tmp.glob(".scene-publish-*")), [])
        # 同一进程随后仍能发布合法资产
        good_out, result = self.publish(0, name="after-reject.glb")
        self.assertTrue(good_out.exists())
        self.assertEqual(result.scene_index, 0)

    def test_scene_index_out_of_range(self):
        with self.assertRaises(ScenePublishError) as ctx:
            publish_scene(str(self.src), 7, str(self.out_path("oob-scene.glb")))
        self.assertIn("场景", str(ctx.exception))
        self.assertFalse(self.out_path("oob-scene.glb").exists())

    # ---- 成品良构性 ----

    def assert_well_formed(self, gltf, bin_data):
        buffers = gltf.get("buffers", [])
        views = gltf.get("bufferViews", [])
        if views:
            self.assertEqual(len(buffers), 1)
            self.assertEqual(buffers[0]["byteLength"], len(bin_data))
        for view in views:
            start = view.get("byteOffset", 0)
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(start + view["byteLength"], len(bin_data))
            self.assertEqual(view.get("buffer", 0), 0)
            self.assertEqual(start % 4, 0)
        for i, accessor in enumerate(gltf.get("accessors", [])):
            elem = COMP_SIZE[accessor["componentType"]] * TYPE_N[accessor["type"]]
            if "bufferView" not in accessor:
                continue
            view = views[accessor["bufferView"]]
            stride = view.get("byteStride", elem)
            self.assertEqual(accessor.get("byteOffset", 0) % COMP_SIZE[accessor["componentType"]], 0)
            if accessor["count"]:
                end = accessor.get("byteOffset", 0) + (accessor["count"] - 1) * stride + elem
                self.assertLessEqual(end, view["byteLength"], f"accessor {i} 越界")

    def test_output_well_formed(self):
        for scene_index, name in ((0, "wf0.glb"), (1, "wf1.glb")):
            out, _ = self.publish(scene_index, name=name)
            gltf, bin_data, _ = read_glb(out)
            self.assert_well_formed(gltf, bin_data)

    def test_unknown_chunks_ignored(self):
        gltf, bin_data, _ = read_glb(self.glb)
        json_chunk = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        json_chunk += b" " * ((-len(json_chunk)) % 4)
        extra = struct.pack("<I4s", 9, b"XTRA") + b"unknown!!"
        bin_chunk = bin_data
        total = 12 + 8 + len(json_chunk) + len(extra) + 8 + len(bin_chunk)
        blob = (struct.pack("<4sII", b"glTF", 2, total)
                + struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk
                + extra
                + struct.pack("<I4s", len(bin_chunk), b"BIN\x00") + bin_chunk)
        src = self.out_path("unknown-chunk.glb")
        src.write_bytes(blob)
        out, _ = self.publish(0, name="unknown-chunk-out.glb", source=src)
        gltf_out, _, _ = read_glb(out)
        self.assertEqual(gltf_out["scenes"][0]["name"], "Prototype")

    def test_truncated_exactly_at_chunk_boundary(self):
        glb = self.glb
        (json_length,) = struct.unpack_from("<I", glb, 12)
        json_end = 12 + 8 + json_length
        err = self.assert_reject(glb[:json_end], substr="块", name="cut-boundary.glb")
        self.assertEqual(err.block, "块 1")

    def test_empty_scene_publish(self):
        gltf = {"asset": {"version": "2.0"}, "scene": 1,
                "scenes": [{"name": "Empty", "nodes": []}, {"name": "B"}]}
        json_chunk = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        json_chunk += b" " * ((-len(json_chunk)) % 4)
        total = 12 + 8 + len(json_chunk)
        blob = (struct.pack("<4sII", b"glTF", 2, total)
                + struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk)
        src = self.out_path("empty.glb")
        src.write_bytes(blob)
        out, result = self.publish(1, name="empty-out.glb", source=src)
        gltf_out, bin_out, _ = read_glb(out)
        self.assertEqual(gltf_out["scenes"], [{"name": "B"}])
        self.assertEqual(gltf_out["scene"], 0)
        self.assertNotIn("buffers", gltf_out)
        self.assertEqual(bin_out, b"")
        self.assertEqual(result.nodes, 0)

    # ---- 成品可再次发布（确定性） ----

    def test_output_is_republishable(self):
        out1, _ = self.publish(0, name="once.glb")
        out2, _ = self.publish(0, name="twice.glb", source=out1)
        self.assertEqual(out1.read_bytes(), out2.read_bytes())


if __name__ == "__main__":
    unittest.main()
