#!/usr/bin/env python3
"""端到端演示：打包 → 分片传输（乱序/缺片/坏数据/补发）→ 射线拾取。

运行：``python3 -I demo.py``
"""

import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "vendor"), "/workspace"):
    if p not in sys.path:
        sys.path.insert(0, p)

from zonepick import (FragmentConflict, Hit, PackageRejected,
                      PickPackageReceiver, ZoneUnavailable, build_pick_package)
from zonepick import _format
from tools.make_sample_glb import ZONES, build_sample


def show(label, result):
    if isinstance(result, Hit):
        print(f"  {label}: 命中 节点={result.node} 图元={result.primitive} "
              f"三角面={result.triangle} 距离={result.distance:.3f} "
              f"交点={tuple(round(c, 3) for c in result.point)}")
    elif isinstance(result, ZoneUnavailable):
        print(f"  {label}: 工区不可用 [{result.reason}] {result.detail} "
              f"相关范围={result.missing_ranges}")
    elif result is None:
        print(f"  {label}: 未命中（空结果）")
    else:
        print(f"  {label}: {result}")


def main():
    tmp = tempfile.mkdtemp(prefix="zonepick-demo-")
    glb_path = str(Path(tmp) / "workshop.glb")
    build_sample(glb_path)

    # ---- 发送端：GLB + 工区 → 拾取包 ----
    package = build_pick_package(glb_path, ZONES)
    info = _format.inspect_package(package)
    print(f"拾取包已生成：{info['total_size']} 字节，"
          f"工区={[(z['name'], z['offset'], z['length']) for z in info['zones']]}")
    header_size = info["header_size"]
    a_off, a_len = info["zones"][0]["offset"], info["zones"][0]["length"]
    b_off, b_len = info["zones"][1]["offset"], info["zones"][1]["length"]

    rx = PickPackageReceiver()
    rng = random.Random(42)

    # ---- 第一阶段：包头 + alpha 乱序到达，beta 尚未发送 ----
    print("\n[1] 包头与 alpha 工区乱序到达，beta 缺片：")
    pieces = []
    pos, sizes = 0, [17, 64, 5]
    while pos < header_size + a_len:
        n = min(sizes[len(pieces) % len(sizes)], header_size + a_len - pos)
        pieces.append((pos, n))
        pos += n
    rng.shuffle(pieces)
    for off, ln in pieces:
        rx.feed(off, package[off:off + ln])
    show("查询 alpha", rx.query("alpha", (10, 5, 0), (0, -1, 0)))
    show("查询 beta ", rx.query("beta", (-10, 0, 10), (0, 0, -1)))

    # ---- 第二阶段：beta 收到坏数据 ----
    print("\n[2] beta 工区收到内容错误的片段：")
    bad = bytearray(package)
    bad[b_off + 20] ^= 0xFF
    rx.feed(b_off, bytes(bad[b_off:b_off + b_len]))
    show("查询 beta ", rx.query("beta", (-10, 0, 10), (0, 0, -1)))
    show("查询 alpha", rx.query("alpha", (10, 5, 0), (0, -1, 0)))

    # ---- 第三阶段：补发正确字节，beta 恢复 ----
    print("\n[3] 补发 beta 的正确字节：")
    rx.feed(b_off, package[b_off:b_off + b_len])
    show("查询 beta ", rx.query("beta", (-10, 0, 10), (0, 0, -1)))

    # ---- 冲突片段被明确拒绝 ----
    print("\n[4] 与已核验字节冲突的片段：")
    forged = bytearray(package[a_off:a_off + 32])
    forged[4] ^= 0xFF
    try:
        rx.feed(a_off, bytes(forged))
    except FragmentConflict as exc:
        print(f"  已拒绝：{exc}")
    show("查询 alpha", rx.query("alpha", (10, 5, 0), (0, -1, 0)))

    # ---- 坏包头的包被拒绝，随后合法包仍可接收 ----
    print("\n[5] 魔数错误的包被拒绝，同一接收器继续接收合法包：")
    rx2 = PickPackageReceiver()
    try:
        rx2.feed(0, b"NOTAPICK" + package[8:64])
    except PackageRejected as exc:
        print(f"  已拒绝：{exc}")
    rx2.feed(0, package)
    show("查询 alpha", rx2.query("alpha", (10, 5, 0), (0, -1, 0)))

    # ---- 传输结束报告 ----
    print("\n[6] finish() 传输状态：")
    status = rx.finish()
    print(f"  完整={status.complete} 仍截断范围={status.missing_ranges} "
          f"损坏工区={[c.zone for c in status.corrupt_zones]} "
          f"可查询工区={status.ready_zones}")

    # ---- 各类射线语义 ----
    print("\n[7] 射线语义示例：")
    show("背面命中(自下而上)", rx.query("alpha", (10, -5, 0), (0, 1, 0)))
    show("顶点命中          ", rx.query("alpha", (9, 5, -1), (0, -1, 0)))
    show("共面跳过→空结果   ", rx.query("alpha", (5, 0, 0), (1, 0, 0)))
    show("未命中            ", rx.query("alpha", (100, 100, 100), (0, 1, 0)))


if __name__ == "__main__":
    main()
