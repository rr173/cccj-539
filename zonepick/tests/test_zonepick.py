"""zonepick 的完整测试（unittest，标准库即可运行）。

覆盖：
* 打包/整包接收/查询的正确性（世界坐标、节点/图元/三角面编号）；
* 乱序、大小不一、重复片段的接收；
* 验收流程：交错查询两个工区——一个已可用，另一个先缺片、
  再收到坏数据、最后补发正确字节恢复；
* 与已核验字节冲突的片段被明确拒绝，重复片段无害；
* 公共包头魔数错误/校验和错误/记录越界/记录重叠 → 拒绝该包，
  同一接收器随后仍能接收合法包；
* finish() 报告仍截断的范围与损坏工区；
* 射线语义：双面命中、边/顶点命中、共面跳过、最近交点、并列取小编号。
"""

import random
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "vendor"), "/workspace"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zonepick import (FragmentConflict, FragmentOutOfBounds, Hit,
                      PackageRejected, PickPackageReceiver, TransferStatus,
                      ZoneUnavailable, build_pick_package)
from zonepick import _format
from zonepick.raycast import ray_triangle, raycast_nearest
from tools.make_sample_glb import (NODE_ALPHA_DEV, NODE_ALPHA_PANEL,
                                   NODE_BETA_DEV, NODE_BETA_PANEL, ZONES,
                                   build_sample, expected_triangles)

_GLB_PATH = None
_PACKAGE = None
_PACKAGE_INFO = None


def setUpModule():
    global _GLB_PATH, _PACKAGE, _PACKAGE_INFO
    tmp = tempfile.mkdtemp(prefix="zonepick-test-")
    _GLB_PATH = str(Path(tmp) / "sample.glb")
    build_sample(_GLB_PATH)
    _PACKAGE = build_pick_package(_GLB_PATH, ZONES)
    _PACKAGE_INFO = _format.inspect_package(_PACKAGE)


def zone_range(name):
    for z in _PACKAGE_INFO["zones"]:
        if z["name"] == name:
            return z["offset"], z["length"]
    raise KeyError(name)


def feed_pieces(rx, data, pieces, rng=None):
    """把 data 切成 pieces 指定的 (offset, length) 片段逐个喂入。"""
    for offset, length in pieces:
        rx.feed(offset, data[offset:offset + length])


def irregular_pieces(offset, length, sizes):
    """把 [offset, offset+length) 按 sizes 循环切成连续片段。"""
    out = []
    pos = offset
    i = 0
    while pos < offset + length:
        n = min(sizes[i % len(sizes)], offset + length - pos)
        out.append((pos, n))
        pos += n
        i += 1
    return out


class RoundTripTest(unittest.TestCase):
    def test_full_package_queries(self):
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        status = rx.finish()
        self.assertTrue(status.complete)
        self.assertEqual(status.missing_ranges, ())
        self.assertEqual(set(status.ready_zones), {"alpha", "beta"})

        # alpha 面板中心（两个三角形的公共边）→ 并列取小编号
        hit = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        self.assertIsInstance(hit, Hit)
        self.assertEqual((hit.node, hit.primitive, hit.triangle),
                         (NODE_ALPHA_PANEL, 0, 0))
        self.assertAlmostEqual(hit.distance, 5.0)
        self.assertEqual(hit.point, (10.0, 0.0, 0.0))

        # alpha 独有设备（非索引图元、node.matrix 变换）
        hit = rx.query("alpha", (11, 6, 5), (0, 0, -1))
        self.assertIsInstance(hit, Hit)
        self.assertEqual((hit.node, hit.primitive, hit.triangle),
                         (NODE_ALPHA_DEV, 0, 0))
        self.assertAlmostEqual(hit.distance, 5.0)
        self.assertEqual(hit.point, (11.0, 6.0, 0.0))

        # beta 面板（共享网格的另一个实例）
        hit = rx.query("beta", (-10, 0, 10), (0, 0, -1))
        self.assertIsInstance(hit, Hit)
        self.assertEqual((hit.node, hit.primitive, hit.triangle),
                         (NODE_BETA_PANEL, 0, 0))
        self.assertAlmostEqual(hit.distance, 7.0)
        self.assertEqual(hit.point, (-10.0, 0.0, 3.0))

        # beta 独有设备（旋转 180°）
        hit = rx.query("beta", (-5, 1, -1), (-1, 0, 0))
        self.assertIsInstance(hit, Hit)
        self.assertEqual((hit.node, hit.primitive, hit.triangle),
                         (NODE_BETA_DEV, 0, 0))
        self.assertAlmostEqual(hit.distance, 5.0)
        self.assertEqual(hit.point, (-10.0, 1.0, -1.0))

        # 未命中 → 空结果 None
        self.assertIsNone(rx.query("alpha", (100, 100, 100), (0, 1, 0)))

    def test_world_positions_match_expected(self):
        """包内烘焙的世界坐标与手工推算一致。"""
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        for zone, expected in expected_triangles().items():
            offset, length = zone_range(zone)
            records = _format.decode_zone_data(
                _PACKAGE[offset:offset + length])
            self.assertEqual(len(records), len(expected), zone)
            got = {(r[0], r[1], r[2]): (r[3:6], r[6:9], r[9:12])
                   for r in records}
            for node, prim, tri, v0, v1, v2 in expected:
                verts = got[(node, prim, tri)]
                for got_v, want_v in zip(verts, (v0, v1, v2)):
                    for g, w in zip(got_v, want_v):
                        self.assertAlmostEqual(g, w, places=6)

    def test_nearest_hit_wins(self):
        """同一条射线穿过两个三角形时取最近者。"""
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        # 射线依次穿过 AlphaDev（(11,6,0)，z=0 平面）和
        # AlphaPanel（(10,0,0.5)，y=0 平面），方向两个平面都不共面
        hit = rx.query("alpha", (13, 18, -1), (-1, -6, 0.5))
        self.assertEqual(hit.node, NODE_ALPHA_DEV)
        self.assertAlmostEqual(hit.distance, 149 ** 0.5)
        self.assertEqual(hit.point, (11.0, 6.0, 0.0))


class FragmentFeedTest(unittest.TestCase):
    def test_out_of_order_and_duplicates(self):
        rng = random.Random(20261210)
        pieces = irregular_pieces(0, len(_PACKAGE), [7, 130, 1, 64, 3, 256])
        rng.shuffle(pieces)
        rx = PickPackageReceiver()
        for offset, length in pieces:
            chunk = _PACKAGE[offset:offset + length]
            rx.feed(offset, chunk)  # 正常片段
            rx.feed(offset, chunk)  # 重复片段无害
        self.assertTrue(rx.finish().complete)
        hit = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        self.assertIsInstance(hit, Hit)
        self.assertEqual(hit.node, NODE_ALPHA_PANEL)

    def test_interleaved_acceptance_flow(self):
        """验收流程：交错查询两个工区——alpha 先可用；beta 先缺片，
        再收到坏数据，最后补发正确字节恢复。"""
        header_size = _PACKAGE_INFO["header_size"]
        a_off, a_len = zone_range("alpha")
        b_off, b_len = zone_range("beta")
        rng = random.Random(7)

        rx = PickPackageReceiver()
        # 1) 只发包头 + alpha（乱序碎片）
        pieces = irregular_pieces(0, header_size, [5, 40])
        pieces += irregular_pieces(a_off, a_len, [13, 100])
        rng.shuffle(pieces)
        feed_pieces(rx, _PACKAGE, pieces)

        alpha_hit = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        self.assertIsInstance(alpha_hit, Hit)
        self.assertEqual(alpha_hit.node, NODE_ALPHA_PANEL)
        self.assertEqual(rx.zones(), {"alpha": "valid", "beta": "pending"})

        diag = rx.query("beta", (-10, 0, 10), (0, 0, -1))
        self.assertIsInstance(diag, ZoneUnavailable)
        self.assertEqual(diag.reason, "incomplete")
        self.assertEqual(diag.missing_ranges, ((b_off, b_len),))
        # 诊断与空结果可区分
        self.assertIsNotNone(diag)
        self.assertNotIsInstance(diag, Hit)

        # alpha 的重复片段不影响可用性
        rx.feed(a_off, _PACKAGE[a_off:a_off + 10])
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)

        # 2) beta 收到坏数据（长度正确、内容错误）
        bad_pkg = bytearray(_PACKAGE)
        bad_pkg[b_off + 10] ^= 0xFF
        bad_pkg[b_off + b_len - 5] ^= 0x01
        feed_pieces(rx, bytes(bad_pkg), irregular_pieces(b_off, b_len, [31, 7]))
        diag = rx.query("beta", (-10, 0, 10), (0, 0, -1))
        self.assertIsInstance(diag, ZoneUnavailable)
        self.assertEqual(diag.reason, "corrupt")
        self.assertEqual(diag.missing_ranges, ((b_off, b_len),))
        self.assertEqual(rx.zones()["beta"], "corrupt")
        # 局部坏数据不中断已可查询的 alpha
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)
        # finish() 应报告 beta 损坏
        status = rx.finish()
        self.assertFalse(status.complete)
        self.assertEqual([c.zone for c in status.corrupt_zones], ["beta"])

        # 3) 补发正确字节（乱序、带重复）→ beta 恢复
        pieces = irregular_pieces(b_off, b_len, [9, 64])
        rng.shuffle(pieces)
        feed_pieces(rx, _PACKAGE, pieces + pieces[:2])
        beta_hit = rx.query("beta", (-10, 0, 10), (0, 0, -1))
        self.assertIsInstance(beta_hit, Hit)
        self.assertEqual(beta_hit.node, NODE_BETA_PANEL)
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)
        self.assertTrue(rx.finish().complete)

    def test_partial_zone_missing_ranges(self):
        """缺片时诊断应定位到工区的具体缺口。"""
        a_off, a_len = zone_range("alpha")
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE[:_PACKAGE_INFO["header_size"]])
        # alpha 只缺中间一段
        rx.feed(a_off, _PACKAGE[a_off:a_off + 20])
        rx.feed(a_off + 60, _PACKAGE[a_off + 60:a_off + a_len])
        diag = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        self.assertEqual(diag.reason, "incomplete")
        self.assertEqual(diag.missing_ranges, ((a_off + 20, 40),))

    def test_conflict_with_verified_bytes_rejected(self):
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        a_off, _ = zone_range("alpha")
        # 与已核验的 alpha 数据冲突 → 明确拒绝
        bad = bytearray(_PACKAGE[a_off:a_off + 16])
        bad[3] ^= 0xFF
        with self.assertRaises(FragmentConflict):
            rx.feed(a_off, bytes(bad))
        # 与已核验的包头冲突 → 明确拒绝
        bad_head = bytearray(_PACKAGE[:16])
        bad_head[9] ^= 0xFF
        with self.assertRaises(FragmentConflict):
            rx.feed(0, bytes(bad_head))
        # 冲突不影响已可查询的工区
        hit = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        self.assertIsInstance(hit, Hit)
        # 完全一致的重复片段可以接受
        rx.feed(a_off, _PACKAGE[a_off:a_off + 16])
        self.assertTrue(rx.finish().complete)

    def test_fragment_out_of_bounds(self):
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)  # 先让包头生效，总大小已知
        total = _PACKAGE_INFO["total_size"]
        with self.assertRaises(FragmentOutOfBounds):
            rx.feed(total, b"x")
        with self.assertRaises(FragmentOutOfBounds):
            rx.feed(total - 2, b"xyz")
        # 接收器仍可用
        self.assertTrue(rx.finish().complete)
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)

    def test_conflicting_fragment_rejected_wholesale(self):
        """跨界片段只要与已核验字节冲突，就整体拒绝（未核验部分也不写入）。"""
        header_size = _PACKAGE_INFO["header_size"]
        a_off, a_len = zone_range("alpha")
        b_off, b_len = zone_range("beta")
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE[:b_off])  # 包头 + alpha，beta 未发
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)
        # 片段横跨 alpha 尾部（篡改）与 beta 头部（正确）
        frag = bytearray(_PACKAGE[a_off + a_len - 8:b_off + 16])
        frag[0] ^= 0xFF
        with self.assertRaises(FragmentConflict):
            rx.feed(a_off + a_len - 8, bytes(frag))
        # beta 部分未被写入：缺口仍是整段 beta
        diag = rx.query("beta", (-10, 0, 10), (0, 0, -1))
        self.assertEqual(diag.missing_ranges, ((b_off, b_len),))
        # alpha 仍然可查询
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)

    def test_corrupt_data_arriving_before_header(self):
        """坏数据先于包头到达：包头生效后即能判定工区损坏，补发后恢复。"""
        a_off, a_len = zone_range("alpha")
        rx = PickPackageReceiver()
        bad = bytearray(_PACKAGE[a_off:a_off + a_len])
        bad[7] ^= 0xFF
        rx.feed(a_off, bytes(bad))  # 包头还没到，先存着
        rx.feed(0, _PACKAGE[:_PACKAGE_INFO["header_size"]])
        diag = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        self.assertEqual(diag.reason, "corrupt")
        rx.feed(a_off, _PACKAGE[a_off:a_off + a_len])  # 补发正确字节
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)

    def test_empty_fragment_is_noop(self):
        rx = PickPackageReceiver()
        rx.feed(0, b"")
        rx.feed(0, _PACKAGE)
        self.assertTrue(rx.finish().complete)

    def test_fuzz_random_fragment_stream(self):
        """随机片段流（乱序/重复/部分损坏）下接收器不崩溃、不误判，
        最终补发完整数据后一切恢复。"""
        rng = random.Random(99)
        rx = PickPackageReceiver()
        total = len(_PACKAGE)
        for _ in range(300):
            off = rng.randrange(0, total)
            ln = min(rng.randrange(1, 200), total - off)
            chunk = bytearray(_PACKAGE[off:off + ln])
            if rng.random() < 0.15 and chunk:
                chunk[rng.randrange(len(chunk))] ^= 0xFF
            try:
                rx.feed(off, bytes(chunk))
            except (FragmentConflict, PackageRejected):
                pass  # 与已核验字节冲突 / 包头被坏片段污染，都是合法报错
        # 补发完整正确数据后必须完全恢复
        rx.feed(0, _PACKAGE)
        self.assertTrue(rx.finish().complete)
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)
        self.assertIsInstance(rx.query("beta", (-10, 0, 10), (0, 0, -1)), Hit)

    def test_direction_normalized_and_validated(self):
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        # 非单位方向会被单位化，距离仍按单位方向计算
        hit = rx.query("alpha", (10, 5, 0), (0, -3, 0))
        self.assertAlmostEqual(hit.distance, 5.0)
        with self.assertRaises(ValueError):
            rx.query("alpha", (10, 5, 0), (0, 0, 0))
        with self.assertRaises(ValueError):
            rx.query("alpha", (10, 5), (0, 1, 0))


class HeaderRejectionTest(unittest.TestCase):
    def test_bad_magic_rejected_then_valid_package_accepted(self):
        rx = PickPackageReceiver()
        bad = b"BADMAGIC" + _PACKAGE[8:]
        with self.assertRaises(PackageRejected) as ctx:
            rx.feed(0, bad[:64])
        self.assertIn("魔数", str(ctx.exception))
        # 同一接收对象随后仍能接收和查询合法包
        rx.feed(0, _PACKAGE)
        self.assertTrue(rx.finish().complete)
        self.assertIsInstance(rx.query("alpha", (10, 5, 0), (0, -1, 0)), Hit)

    def test_bad_header_crc_rejected(self):
        rx = PickPackageReceiver()
        bad = bytearray(_PACKAGE)
        bad[40] ^= 0xFF  # 区表内的字节，CRC 对不上
        with self.assertRaises(PackageRejected) as ctx:
            rx.feed(0, bytes(bad[:_PACKAGE_INFO["header_size"]]))
        self.assertIn("校验和", str(ctx.exception))
        rx.feed(0, _PACKAGE)
        self.assertTrue(rx.finish().complete)

    def test_record_range_out_of_bounds_rejected(self):
        # 手工构造一个 CRC 正确但记录越界的包头
        entries = [("z", 10 ** 6, 52, b"\x00" * 32)]
        header = _format.build_header(entries, total_size=200)
        rx = PickPackageReceiver()
        with self.assertRaises(PackageRejected) as ctx:
            rx.feed(0, header)
        self.assertIn("越界", str(ctx.exception))

    def test_overlapping_records_rejected(self):
        entries = [("a", 100, 52, b"\x00" * 32),
                   ("b", 120, 52, b"\x11" * 32)]
        header = _format.build_header(entries, total_size=300)
        rx = PickPackageReceiver()
        with self.assertRaises(PackageRejected) as ctx:
            rx.feed(0, header)
        self.assertIn("重叠", str(ctx.exception))

    def test_bad_record_length_rejected(self):
        entries = [("a", 100, 50, b"\x00" * 32)]  # (50-4) 不是 48 的倍数
        header = _format.build_header(entries, total_size=200)
        rx = PickPackageReceiver()
        with self.assertRaises(PackageRejected):
            rx.feed(0, header)

    def test_query_before_any_data(self):
        rx = PickPackageReceiver()
        diag = rx.query("alpha", (0, 0, 0), (0, 0, 1))
        self.assertIsInstance(diag, ZoneUnavailable)
        self.assertEqual(diag.reason, "header_incomplete")
        self.assertEqual(diag.missing_ranges, ((0, _format.FIXED_HEADER_SIZE),))

    def test_unknown_zone(self):
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        diag = rx.query("gamma", (0, 0, 0), (0, 0, 1))
        self.assertEqual(diag.reason, "unknown_zone")


class FinishReportTest(unittest.TestCase):
    def test_missing_ranges_reported(self):
        header_size = _PACKAGE_INFO["header_size"]
        a_off, a_len = zone_range("alpha")
        b_off, b_len = zone_range("beta")
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE[:header_size])
        status = rx.finish()
        self.assertTrue(status.header_complete)
        self.assertFalse(status.complete)
        # 两个工区的数据都缺失，且范围相邻 → 合并为一段截断范围
        self.assertEqual(status.missing_ranges,
                         ((a_off, a_len + b_len),))
        # 补发 alpha 的一部分 → 缺口缩小（alpha 尾部与 beta 相邻，仍合并）
        rx.feed(a_off, _PACKAGE[a_off:a_off + 10])
        status = rx.finish()
        self.assertEqual(status.missing_ranges,
                         ((a_off + 10, a_len - 10 + b_len),))
        # 补发完成后仍可查询
        rx.feed(a_off + 10, _PACKAGE[a_off + 10:a_off + a_len])
        rx.feed(b_off, _PACKAGE[b_off:b_off + b_len])
        status = rx.finish()
        self.assertTrue(status.complete)
        self.assertEqual(status.missing_ranges, ())

    def test_finish_without_header(self):
        rx = PickPackageReceiver()
        status = rx.finish()
        self.assertFalse(status.header_complete)
        self.assertFalse(status.complete)
        self.assertEqual(status.missing_ranges,
                         ((0, _format.FIXED_HEADER_SIZE),))


class RaycastSemanticsTest(unittest.TestCase):
    """用合成三角形直接验证射线语义。"""

    # z=0 平面上的单个三角形
    TRI = (0, 0, 0,  # node, prim, tri
           0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    def test_front_and_back_face(self):
        front = ray_triangle((0.25, 0.25, 1.0), (0, 0, -1),
                             (0, 0, 0), (1, 0, 0), (0, 1, 0))
        back = ray_triangle((0.25, 0.25, -1.0), (0, 0, 1),
                            (0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(front, 1.0)
        self.assertAlmostEqual(back, 1.0)

    def test_edge_and_vertex_hits(self):
        # 边上
        t = ray_triangle((0.5, 0.0, 1.0), (0, 0, -1),
                         (0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(t, 1.0)
        # 顶点上
        t = ray_triangle((0.0, 0.0, 1.0), (0, 0, -1),
                         (0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(t, 1.0)
        # 斜边上
        t = ray_triangle((0.5, 0.5, 1.0), (0, 0, -1),
                         (0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertAlmostEqual(t, 1.0)

    def test_coplanar_ray_skips_face(self):
        # 射线就在三角形平面内 → 跳过该面
        t = ray_triangle((-5.0, 0.0, 0.0), (1, 0, 0),
                         (0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertIsNone(t)
        # 与平面平行（不在平面内）也不命中
        t = ray_triangle((-5.0, 0.0, 1.0), (1, 0, 0),
                         (0, 0, 0), (1, 0, 0), (0, 1, 0))
        self.assertIsNone(t)

    def test_miss_and_behind(self):
        self.assertIsNone(ray_triangle((0.9, 0.9, 1.0), (0, 0, -1),
                                       (0, 0, 0), (1, 0, 0), (0, 1, 0)))
        self.assertIsNone(ray_triangle((0.25, 0.25, -1.0), (0, 0, -1),
                                       (0, 0, 0), (1, 0, 0), (0, 1, 0)))

    def test_tie_break_by_ids(self):
        # 同一几何、不同节点编号 → 取节点编号最小者
        recs = [
            (7, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0),
            (3, 1, 2, 0, 0, 0, 1, 0, 0, 0, 1, 0),
            (3, 0, 9, 0, 0, 0, 1, 0, 0, 0, 1, 0),
        ]
        hit = raycast_nearest(recs, (0.25, 0.25, 1.0), (0, 0, -1))
        self.assertEqual((hit.node, hit.primitive, hit.triangle), (3, 0, 9))
        # 四边形的公共边：两个三角形并列 → 取三角面编号最小者
        quad = [
            (0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0),
            (0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0),
        ]
        hit = raycast_nearest(quad, (0.5, 0.5, 1.0), (0, 0, -1))
        self.assertEqual(hit.triangle, 0)

    def test_nearest_among_records(self):
        recs = [
            (0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0),       # z=0
            (1, 0, 0, 0, 0, 2, 1, 0, 2, 0, 1, 2),       # z=2，更近
        ]
        hit = raycast_nearest(recs, (0.25, 0.25, 5.0), (0, 0, -1))
        self.assertEqual(hit.node, 1)
        self.assertAlmostEqual(hit.distance, 3.0)
        self.assertEqual(hit.point, (0.25, 0.25, 2.0))


class SenderTest(unittest.TestCase):
    def test_zone_root_by_index(self):
        pkg = build_pick_package(_GLB_PATH, {"a": 0, "b": 3})
        rx = PickPackageReceiver()
        rx.feed(0, pkg)
        self.assertTrue(rx.finish().complete)
        self.assertIsInstance(rx.query("a", (10, 5, 0), (0, -1, 0)), Hit)
        self.assertIsInstance(rx.query("b", (-10, 0, 10), (0, 0, -1)), Hit)

    def test_zone_rooted_at_leaf(self):
        pkg = build_pick_package(_GLB_PATH, {"dev": "AlphaDev"})
        rx = PickPackageReceiver()
        rx.feed(0, pkg)
        hit = rx.query("dev", (11, 6, 5), (0, 0, -1))
        self.assertEqual(hit.node, NODE_ALPHA_DEV)
        # 叶节点工区不包含面板
        self.assertIsNone(rx.query("dev", (10, 5, 0), (0, -1, 0)))

    def test_empty_zone(self):
        """子树内没有网格的工区：可查询，但任何射线都未命中。"""
        pkg = build_pick_package(_GLB_PATH, {"prop": "BetaProp"})
        rx = PickPackageReceiver()
        rx.feed(0, pkg)
        self.assertTrue(rx.finish().complete)
        self.assertIsNone(rx.query("prop", (0, 0, 0), (0, 0, 1)))

    def test_shared_mesh_and_unique_devices(self):
        rx = PickPackageReceiver()
        rx.feed(0, _PACKAGE)
        # 两个工区引用同一个 Panel 网格，但实例节点不同
        ha = rx.query("alpha", (10, 5, 0), (0, -1, 0))
        hb = rx.query("beta", (-10, 0, 10), (0, 0, -1))
        self.assertEqual(ha.node, NODE_ALPHA_PANEL)
        self.assertEqual(hb.node, NODE_BETA_PANEL)
        # 各自独有设备
        self.assertEqual(rx.query("alpha", (11, 6, 5), (0, 0, -1)).node,
                         NODE_ALPHA_DEV)
        self.assertEqual(rx.query("beta", (-5, 1, -1), (-1, 0, 0)).node,
                         NODE_BETA_DEV)

    def test_sender_input_errors(self):
        with self.assertRaises(ValueError):
            build_pick_package(_GLB_PATH, {"x": "NoSuchNode"})
        with self.assertRaises(ValueError):
            build_pick_package(_GLB_PATH, {"x": 999})
        with self.assertRaises(ValueError):
            build_pick_package(_GLB_PATH, [("a", "AlphaRoot"),
                                           ("a", "BetaRoot")])
        with self.assertRaises(ValueError):
            build_pick_package(_GLB_PATH, {})

    def test_source_as_bytes_and_gltf_object(self):
        from pygltflib import GLTF2
        data = Path(_GLB_PATH).read_bytes()
        self.assertEqual(build_pick_package(data, ZONES), _PACKAGE)
        gltf = GLTF2().load(_GLB_PATH)
        self.assertEqual(build_pick_package(gltf, ZONES), _PACKAGE)

    def test_package_layout(self):
        info = _PACKAGE_INFO
        self.assertEqual(info["version"], 1)
        self.assertEqual(info["total_size"], len(_PACKAGE))
        names = [z["name"] for z in info["zones"]]
        self.assertEqual(names, ["alpha", "beta"])
        for z in info["zones"]:
            self.assertGreaterEqual(z["offset"], info["header_size"])
            self.assertEqual((z["length"] - 4) % _format.RECORD_SIZE, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
