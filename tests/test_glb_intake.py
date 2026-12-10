#!/usr/bin/env python3
"""glb_intake 验收入口的单元测试与内存实测。

运行:
    python3 -I /workspace/tests/test_glb_intake.py
内存实测（生成 ~168 MiB BIN 的大件，耗时较长）:
    python3 -I /workspace/tests/test_glb_intake.py --memory
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from glb_intake import (  # noqa: E402
    MemberResult,
    PackageRejected,
    accept_package,
)

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def align4(value: int) -> int:
    return (value + 3) & ~3


# ---------------------------------------------------------------------------
# GLB / ZIP 构造工具
# ---------------------------------------------------------------------------


def build_glb(gltf: dict, bin_blob: bytes) -> bytes:
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_chunk = json_bytes + b" " * ((-len(json_bytes)) % 4)
    bin_chunk = bin_blob + b"\0" * ((-len(bin_blob)) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(json_chunk), b"JSON")
        + json_chunk
        + struct.pack("<I4s", len(bin_chunk), b"BIN\x00")
        + bin_chunk
    )


def simple_gltf(positions: list[float], indices: list[int] | None,
                *, component_type: int = 5123,
                stride: int | None = None,
                extra_bin: bytes = b"",
                sparse: dict | None = None) -> tuple[dict, bytes]:
    """构造单缓冲区、单网格三角形列表的 glTF。"""
    pos_raw = struct.pack(f"<{len(positions)}f", *positions)
    bin_blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    pos_offset = align4(len(bin_blob))
    bin_blob.extend(b"\0" * (pos_offset - len(bin_blob)))
    if stride is None:
        pos_data = pos_raw
    else:  # 交错布局：每 12 字节有效数据后补到 stride
        pos_data = bytearray()
        for i in range(0, len(pos_raw), 12):
            pos_data += pos_raw[i:i + 12] + b"\0" * (stride - 12)
    views.append({"buffer": 0, "byteOffset": pos_offset, "byteLength": len(pos_data),
                  **({"byteStride": stride} if stride else {}), "target": 34962})
    bin_blob.extend(pos_data)
    pos_acc = {"bufferView": 0, "componentType": 5126, "count": len(positions) // 3,
               "type": "VEC3"}
    if sparse is not None:
        pos_acc["sparse"] = sparse
    accessors.append(pos_acc)

    prim: dict = {"attributes": {"POSITION": 0}, "mode": 4}
    if indices is not None:
        idx_fmt = {5121: "B", 5123: "H", 5125: "I"}[component_type]
        idx_raw = struct.pack(f"<{len(indices)}{idx_fmt}", *indices)
        idx_offset = align4(len(bin_blob))
        bin_blob.extend(b"\0" * (idx_offset - len(bin_blob)))
        views.append({"buffer": 0, "byteOffset": idx_offset,
                      "byteLength": len(idx_raw), "target": 34963})
        bin_blob.extend(idx_raw)
        accessors.append({"bufferView": 1, "componentType": component_type,
                          "count": len(indices), "type": "SCALAR"})
        prim["indices"] = 1

    if extra_bin:
        pad = align4(len(bin_blob)) - len(bin_blob)
        bin_blob.extend(b"\0" * pad)
        bin_blob.extend(extra_bin)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [prim]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": align4(len(bin_blob))}],
    }
    if len(bin_blob) % 4:
        bin_blob.extend(b"\0" * (4 - len(bin_blob) % 4))
    return gltf, bytes(bin_blob)


def sparse_position_gltf() -> bytes:
    """纯稀疏 POSITION（无基础 bufferView）+ 稀疏覆盖两种形态。"""
    base_positions = [0.0] * 12                      # 4 个基值顶点
    base_raw = struct.pack("<12f", *base_positions)
    sparse_indices = struct.pack("<2H", 1, 3)
    sparse_values = struct.pack("<6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    indices = struct.pack("<3H", 0, 1, 3)

    blob = bytearray()
    parts = [base_raw, sparse_indices, sparse_values, indices]
    views = []
    for part in parts:
        off = align4(len(blob))
        blob.extend(b"\0" * (off - len(blob)))
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(part)})
        blob.extend(part)
    sparse = {
        "count": 2,
        "indices": {"bufferView": 1, "byteOffset": 0, "componentType": 5123},
        "values": {"bufferView": 2, "byteOffset": 0},
    }
    gltf = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}
        ]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "sparse": sparse},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": align4(len(blob))}],
    }
    return build_glb(gltf, bytes(blob))


def make_zip(path: Path, members: dict[str, bytes],
             *, compressions: dict[str, int] | None = None,
             raw_members: dict[str, tuple[zipfile.ZipInfo, bytes]] | None = None) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            comp = (compressions or {}).get(name, zipfile.ZIP_DEFLATED)
            zf.writestr(name, data, compress_type=comp)
        for name, (info, data) in (raw_members or {}).items():
            info.filename = name
            zf.writestr(info, data)


def corrupt_deflated_member(zip_path: Path, member: str) -> None:
    """在不破坏本地文件头的前提下翻转压缩数据流中的一个字节，
    通常引发 CRC 不符或 Deflate 解压错误。"""
    with zipfile.ZipFile(zip_path) as zf:
        info = zf.getinfo(member)
        header_offset = info.header_offset
    with open(zip_path, "r+b") as fh:
        fh.seek(header_offset + 30 + len(info.filename) + len(info.extra) + 4)
        byte = fh.read(1)
        fh.seek(-1, os.SEEK_CUR)
        fh.write(bytes([byte[0] ^ 0xFF]))


# ---------------------------------------------------------------------------
# 功能测试
# ---------------------------------------------------------------------------


class GlbIntakeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="glb-intake-test-"))
        self.zip_path = self.tmp / "handover.zip"
        self.intake = self.tmp / "inbox"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def results_by_name(self, results: list[MemberResult]) -> dict[str, MemberResult]:
        return {r.name: r for r in results}

    def test_valid_members_stored_and_deflated_byte_identical(self) -> None:
        good_a = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))
        good_b = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
             1.0, 1.0, 0.0], [0, 1, 2, 0, 2, 3], component_type=5125))
        make_zip(self.zip_path,
                 {"alpha.glb": good_a, "beta.glb": good_b},
                 compressions={"alpha.glb": zipfile.ZIP_STORED,
                               "beta.glb": zipfile.ZIP_DEFLATED})
        results = accept_package(self.zip_path, self.intake)
        self.assertEqual([r.name for r in results], ["alpha.glb", "beta.glb"])
        self.assertTrue(all(r.accepted for r in results))
        self.assertEqual((self.intake / "alpha.glb").read_bytes(), good_a)
        self.assertEqual((self.intake / "beta.glb").read_bytes(), good_b)
        # 无临时残留
        self.assertEqual(sorted(p.name for p in self.intake.iterdir()),
                         ["alpha.glb", "beta.glb"])

    def test_bad_index_does_not_block_other_members(self) -> None:
        good = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))
        bad = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 9]))
        make_zip(self.zip_path, {"good.glb": good, "bad.glb": bad})
        results = self.results_by_name(accept_package(self.zip_path, self.intake))
        self.assertTrue(results["good.glb"].accepted)
        self.assertFalse(results["bad.glb"].accepted)
        self.assertIn("bad.glb", results["bad.glb"].error)
        self.assertIn("图元 0", results["bad.glb"].error)
        self.assertIn("超出本图元 POSITION 范围", results["bad.glb"].error)
        self.assertTrue((self.intake / "good.glb").exists())
        self.assertFalse((self.intake / "bad.glb").exists())

    def test_index_widths_8_16_32_and_non_multiple_of_three(self) -> None:
        positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        for ct, indices in ((5121, [0, 1, 2]), (5123, [0, 1, 2]), (5125, [0, 1, 2])):
            glb = build_glb(*simple_gltf(positions, indices, component_type=ct))
            make_zip(self.zip_path, {"w.glb": glb})
            r = accept_package(self.zip_path, self.intake)[0]
            self.assertTrue(r.accepted, r.error)
            (self.intake / "w.glb").unlink()
        glb = build_glb(*simple_gltf(positions, [0, 1, 2, 0], component_type=5121))
        make_zip(self.zip_path, {"w.glb": glb})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertFalse(r.accepted)
        self.assertIn("不能被 3 整除", r.error)

    def test_non_indexed_primitive(self) -> None:
        ok = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], None))
        bad = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], None))
        make_zip(self.zip_path, {"ok.glb": ok, "bad.glb": bad})
        results = self.results_by_name(accept_package(self.zip_path, self.intake))
        self.assertTrue(results["ok.glb"].accepted, results["ok.glb"].error)
        self.assertFalse(results["bad.glb"].accepted)
        self.assertIn("无法构成三角形", results["bad.glb"].error)

    def test_interleaved_layout_accepted_and_stride_overflow_rejected(self) -> None:
        ok = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], stride=16))
        make_zip(self.zip_path, {"interleaved.glb": ok})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertTrue(r.accepted, r.error)

        # 视图可容纳 2 个完整步长，但访问器声明 3 个元素 -> 元素超出所属视图
        gltf, blob = simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2], stride=16)
        gltf["bufferViews"][0]["byteLength"] = 32
        make_zip(self.zip_path, {"overflow.glb": build_glb(gltf, blob)})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertFalse(r.accepted)
        self.assertIn("访问器 0 越界", r.error)

    def test_sparse_position_valid_and_non_increasing_indices(self) -> None:
        make_zip(self.zip_path, {"sparse.glb": sparse_position_gltf()})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertTrue(r.accepted, r.error)

        bad_blob = bytearray(sparse_position_gltf())
        # 直接改 JSON 里的 sparse 下标计数更稳妥：构造下标重复的变体
        gltf, blob = simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2])
        s_idx = struct.pack("<2H", 1, 1)                 # 非严格递增
        s_val = struct.pack("<6f", 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        off1 = align4(len(blob))
        blob2 = blob + b"\0" * (off1 - len(blob)) + s_idx
        off2 = align4(len(blob2))
        blob2 += b"\0" * (off2 - len(blob2)) + s_val
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": off1, "byteLength": 4})
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": off2, "byteLength": 24})
        gltf["accessors"][0]["sparse"] = {
            "count": 2,
            "indices": {"bufferView": 2, "byteOffset": 0, "componentType": 5123},
            "values": {"bufferView": 3, "byteOffset": 0},
        }
        gltf["buffers"][0]["byteLength"] = align4(len(blob2))
        make_zip(self.zip_path, {"badsparse.glb": build_glb(gltf, blob2)})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertFalse(r.accepted)
        self.assertIn("严格递增", r.error)

    def test_non_finite_position_rejected(self) -> None:
        nan = float("nan")
        glb = build_glb(*simple_gltf([nan, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                                     [0, 1, 2]))
        make_zip(self.zip_path, {"nan.glb": glb})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertFalse(r.accepted)
        self.assertIn("非有限坐标", r.error)

    def test_invalid_headers_and_truncation(self) -> None:
        good = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))

        truncated = bytearray(good[:-5])
        # 同步把头部总长度改成截断后的大小，迫使检查走到块内容截断分支
        struct.pack_into("<I", truncated, 8, len(truncated))
        # BIN 块（块 1）长度字段被改大，超出文件尾部 -> 块内容截断
        json_len = struct.unpack("<I", good[12:16])[0]
        bin_len_field = 12 + 8 + json_len
        bad_len = bytearray(good)
        struct.pack_into(
            "<I", bad_len, bin_len_field,
            struct.unpack("<I", good[bin_len_field:bin_len_field + 4])[0] + 8)
        # BIN 块长度改成非 4 字节对齐 -> 块长度不符
        bad_align = bytearray(good)
        struct.pack_into(
            "<I", bad_align, bin_len_field,
            struct.unpack("<I", good[bin_len_field:bin_len_field + 4])[0] + 1)
        cases = {
            "magic.glb": b"xxxx" + good[4:],
            "short.glb": good[:7],
            "truncated_bin.glb": bytes(truncated),
            "badchunklen.glb": bytes(bad_len),
            "badchunksize.glb": bytes(bad_align),
        }
        make_zip(self.zip_path, cases)
        results = self.results_by_name(accept_package(self.zip_path, self.intake))
        for name, result in results.items():
            self.assertFalse(result.accepted, name)
            self.assertIn(name, result.error)
        self.assertIn("魔数", results["magic.glb"].error)
        self.assertIn("GLB 头部无效", results["short.glb"].error)
        self.assertIn("块 1 内容截断", results["truncated_bin.glb"].error)
        self.assertIn("块 1 内容截断", results["badchunklen.glb"].error)
        self.assertIn("块长度", results["badchunksize.glb"].error)
        self.assertEqual(list(self.intake.iterdir()), [])

    def test_crc_and_deflate_errors_are_archive_diagnostics(self) -> None:
        good = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))
        make_zip(self.zip_path, {"good.glb": good, "corrupt.glb": good},
                 compressions={"good.glb": zipfile.ZIP_DEFLATED,
                               "corrupt.glb": zipfile.ZIP_DEFLATED})
        corrupt_deflated_member(self.zip_path, "corrupt.glb")
        results = self.results_by_name(accept_package(self.zip_path, self.intake))
        self.assertTrue(results["good.glb"].accepted, results["good.glb"].error)
        self.assertFalse(results["corrupt.glb"].accepted)
        self.assertIn("corrupt.glb", results["corrupt.glb"].error)
        self.assertIn("归档错误", results["corrupt.glb"].error)
        self.assertFalse((self.intake / "corrupt.glb").exists())

    def test_bad_zip_directory_rejects_whole_package(self) -> None:
        self.zip_path.write_bytes(b"not a zip at all" + os.urandom(64))
        with self.assertRaises(PackageRejected):
            accept_package(self.zip_path, self.intake)
        self.assertFalse(self.intake.exists() and any(self.intake.iterdir()))

    def test_unsafe_member_names_rejected_not_extracted(self) -> None:
        good = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))
        info = zipfile.ZipInfo("sub/dir/evil.glb")
        make_zip(self.zip_path, {"plain.glb": good},
                 raw_members={"sub/dir/evil.glb": (info, good)})
        results = self.results_by_name(accept_package(self.zip_path, self.intake))
        self.assertTrue(results["plain.glb"].accepted)
        self.assertFalse(results["sub/dir/evil.glb"].accepted)
        self.assertIn("归档错误", results["sub/dir/evil.glb"].error)
        self.assertFalse((self.intake / "sub").exists())

    def test_repeated_batches_in_same_process_and_empty_dir_created(self) -> None:
        good = build_glb(*simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))
        for batch in range(3):
            z = self.tmp / f"batch{batch}.zip"
            make_zip(z, {f"m{batch}.glb": good})
            target = self.tmp / f"box{batch}"
            r = accept_package(z, target)[0]
            self.assertTrue(r.accepted, r.error)
            self.assertEqual((target / f"m{batch}.glb").read_bytes(), good)

    def test_extension_and_buffer_rules(self) -> None:
        gltf, blob = simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2])
        gltf["extensionsUsed"] = ["EXT_demo"]
        make_zip(self.zip_path, {"ext.glb": build_glb(gltf, blob)})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertFalse(r.accepted)
        self.assertIn("扩展", r.error)

    def test_accessor_out_of_view_reported_with_accessor_id(self) -> None:
        gltf, blob = simple_gltf(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2])
        gltf["accessors"][1]["count"] = 99       # 索引访问器元素超出视图
        make_zip(self.zip_path, {"oob.glb": build_glb(gltf, blob)})
        r = accept_package(self.zip_path, self.intake)[0]
        self.assertFalse(r.accepted)
        self.assertIn("访问器 1 越界", r.error)


# ---------------------------------------------------------------------------
# 大件内存实测
# ---------------------------------------------------------------------------


def rss_pages() -> int:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1])


def build_large_zip(zip_path: Path, target_bin: int = 168 * 1024 * 1024) -> dict:
    """生成含一个坏件和一个 Deflate 大件（BIN 在 160~192 MiB 区间）的 ZIP。

    BIN 布局：POSITION 段（VEC3 FLOAT）+ 4 字节对齐填充 + 索引段（UNSIGNED_INT）。
    """
    # 顶点段与索引段共同组成 BIN，整体须落在 160~192 MiB：
    # 1050 万 VEC3 FLOAT 顶点 (~120 MiB) + 等数量 UNSIGNED_INT 索引 (~40 MiB) ≈ 160 MiB
    vertices = 10_500_000
    pos_bytes = vertices * 12
    tri_indices = (vertices // 3) * 3                # 可被 3 整除
    idx_bytes = tri_indices * 4
    idx_offset = align4(pos_bytes)
    bin_len = idx_offset + idx_bytes
    assert 160 * 1024 * 1024 <= bin_len <= 192 * 1024 * 1024
    json_view = {
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos_bytes, "target": 34962},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": idx_bytes,
             "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": vertices,
             "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5125, "count": tri_indices,
             "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": bin_len}],
        "asset": {"version": "2.0"},
    }
    json_bytes = json.dumps(json_view, separators=(",", ":")).encode()
    json_chunk = json_bytes + b" " * ((-len(json_bytes)) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + bin_len

    bad = build_glb(*simple_gltf(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 9]))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1) as zf:
        zf.writestr("broken.glb", bad)
        info = zipfile.ZipInfo("huge.glb")
        info.compress_type = zipfile.ZIP_DEFLATED
        with zf.open(info, "w") as out:
            out.write(struct.pack("<4sII", b"glTF", 2, total))
            out.write(struct.pack("<I4s", len(json_chunk), b"JSON"))
            out.write(json_chunk)
            out.write(struct.pack("<I4s", bin_len, b"BIN\x00"))
            # POSITION 段：分块写，坐标全部有限（0/1 之间）
            block_vertices = 1 << 16
            for base in range(0, vertices, block_vertices):
                n = min(block_vertices, vertices - base)
                vals = [float((base + i) % 2) for i in range(n * 3)]
                out.write(struct.pack(f"<{n * 3}f", *vals))
            # 对齐填充
            if idx_offset > pos_bytes:
                out.write(b"\0" * (idx_offset - pos_bytes))
            # 索引段：模顶点数，紧密 UNSIGNED_INT，数量可被 3 整除
            idx_block = 1 << 18
            for base in range(0, tri_indices, idx_block):
                n = min(idx_block, tri_indices - base)
                vals = [(base + i) % vertices for i in range(n)]
                out.write(struct.pack(f"<{n}I", *vals))
    return {"bin_bytes": bin_len, "indices": tri_indices, "vertices": vertices,
            "json_len": len(json_chunk), "idx_offset": idx_offset}


def run_memory_check(work: Path) -> dict:
    zip_path = work / "large.zip"
    inbox = work / "inbox"
    info = build_large_zip(zip_path)

    baseline = rss_pages()
    peak = baseline
    stop = threading.Event()

    def sampler() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, rss_pages())
            time.sleep(0.02)

    thread = threading.Thread(target=sampler)
    thread.start()
    try:
        started = time.perf_counter()
        results = accept_package(zip_path, inbox)
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        thread.join()
    peak = max(peak, rss_pages())

    hwm_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    baseline_kib = baseline * PAGE_SIZE // 1024
    delta_mib = (peak - baseline) * PAGE_SIZE / (1024 * 1024)
    hwm_delta_mib = (hwm_kib - baseline_kib) / 1024

    by_name = {r.name: r for r in results}
    assert not by_name["broken.glb"].accepted, "坏件应当被拒收"
    assert "超出本图元 POSITION 范围" in by_name["broken.glb"].error
    assert by_name["huge.glb"].accepted, by_name["huge.glb"].error
    stored = inbox / "huge.glb"
    expected_size = 12 + 8 + info["bin_bytes"] + 8 + align4(len(
        json.dumps({
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0,
                 "byteLength": info["vertices"] * 12, "target": 34962},
                {"buffer": 0, "byteOffset": info["idx_offset"],
                 "byteLength": info["indices"] * 4, "target": 34963}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126,
                 "count": info["vertices"], "type": "VEC3",
                 "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5125,
                 "count": info["indices"], "type": "SCALAR"}],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
            "buffers": [{"byteLength": info["bin_bytes"]}],
            "asset": {"version": "2.0"}},
            separators=(",", ":")).encode()))
    assert stored.stat().st_size == expected_size
    assert not (inbox / "broken.glb").exists()
    # 再跑一个合法小包，验证同进程后续批次不受影响
    small = build_glb(*simple_gltf(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0, 1, 2]))
    z2 = work / "small.zip"
    make_zip(z2, {"small.glb": small})
    r2 = accept_package(z2, work / "inbox2")[0]
    assert r2.accepted, r2.error

    return {
        "bin_bytes": info["bin_bytes"],
        "elapsed_seconds": round(elapsed, 2),
        "sampled_peak_delta_mib": round(delta_mib, 2),
        "hwm_delta_mib": round(hwm_delta_mib, 2),
        "limit_mib": 64,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", action="store_true",
                        help="另跑 168 MiB 大件的 64 MiB RSS 实测")
    parser.add_argument("--keep", action="store_true", help="保留内存实测临时目录")
    args = parser.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GlbIntakeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1

    if args.memory:
        work = Path(tempfile.mkdtemp(prefix="glb-intake-mem-"))
        try:
            metrics = run_memory_check(work)
            print(json.dumps(metrics, indent=2, ensure_ascii=False))
            if metrics["sampled_peak_delta_mib"] >= 64 or metrics["hwm_delta_mib"] >= 64:
                print("RSS 增量超过 64 MiB 上限")
                return 1
            print("RSS 增量符合 64 MiB 上限")
        finally:
            if not args.keep:
                shutil.rmtree(work, ignore_errors=True)
            else:
                print(f"临时目录保留在: {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
