# zonepick — GLB 工区拾取包

车间巡检终端只能陆续收到模型文件的几个片段。zonepick 把一份含多个工区的
静态 GLB 和调用方指定的工区打成一个**二进制拾取包**；接收端没有源 GLB，
可以随时提交拾取包的任意字节片段（带文件偏移），只要某个工区的数据
收齐并通过核验，就能立即在三维视图上对该工区做射线拾取。

* 片段**大小任意、顺序任意、允许重复**；
* 每个工区独立核验（SHA-256），一个工区缺片/损坏**不影响**其他工区；
* 与已核验字节冲突的片段被**明确拒绝**；重复片段无害；
* 补发正确字节后，受损工区自动恢复；
* `finish()` 报告仍然截断的数据范围，之后可继续补发。

仅依赖 Python 标准库（发送端通过 pygltflib 读取 GLB）。

## 快速开始

```python
from zonepick import build_pick_package, PickPackageReceiver, Hit, ZoneUnavailable

# 发送端：GLB + 工区（名字 -> 默认场景中的根节点名或节点编号）
package = build_pick_package("workshop.glb", {
    "alpha": "AlphaRoot",
    "beta":  "BetaRoot",
})

# 接收端：分片到达（这里演示整包一次喂入）
rx = PickPackageReceiver()
rx.feed(0, package)                 # feed(offset, data)，可任意分片
print(rx.finish())                  # 传输状态：仍截断的范围、损坏工区……

hit = rx.query("alpha", (10, 5, 0), (0, -1, 0))
if isinstance(hit, Hit):
    print(hit.point, hit.distance, hit.node, hit.primitive, hit.triangle)
elif isinstance(hit, ZoneUnavailable):
    print("工区不可用：", hit.reason, hit.missing_ranges)
else:
    print("未命中")                  # hit is None
```

运行演示：`python3 -I demo.py`；运行测试：`python3 -I run_tests.py`。

## 发送端 API

### `build_pick_package(source, zones) -> bytes`

* `source`：GLB 文件路径、GLB 字节串，或已加载的 `pygltflib.GLTF2` 对象。
  输入约定为 GLB 2.0、单个内嵌 BIN 块、普通三角形列表（TRIANGLES 图元，
  索引或非索引均可）。
* `zones`：`{工区名: 根节点}` 映射或 `[(名字, 根节点), ...]`。根节点用
  **默认场景**中的节点名（str）或节点编号（int）标识；根节点子树内的
  所有网格都属于该工区。不同工区可以引用同一个网格（各自按节点实例
  烘焙世界坐标）。
* 返回拾取包字节串。节点的父子变换（TRS 或 matrix）与网格实例都会被
  保留并烘焙为**世界坐标**三角形。

## 接收端 API

### `rx.feed(offset, data)`

提交包的一个字节片段。可能抛出：

| 异常 | 含义 |
| --- | --- |
| `PackageRejected` | 公共包头无效（魔数错误、版本不支持、CRC 校验失败、工区记录越界/重叠/畸形）。整个包被拒绝，接收器**复位**，同一对象随后可继续接收合法包 |
| `FragmentConflict` | 片段与**已核验**的字节冲突，整体拒绝（未核验部分也不会写入） |
| `FragmentOutOfBounds` | 片段超出包头声明的包总大小 |

行为约定：

* 包头收齐（含 CRC 核验）后，区表生效，包头字节被锁定；
* 工区数据收齐并通过 SHA-256 核验后，该工区立即生效并被锁定，
  之后持续可查询——其他工区缺片、乱序、坏数据都不会让它退化；
* 工区数据核验失败进入 `corrupt` 状态，补发的正确字节覆盖后自动恢复；
* 完全相同的重复片段永远无害。

### `rx.finish() -> TransferStatus`

本轮传输结束的通知。返回：

* `missing_ranges: ((offset, length), ...)` —— 仍然截断的字节范围（可据此补发）；
* `corrupt_zones` —— 已收齐但校验失败的工区（含期望/实际 SHA-256）；
* `ready_zones` —— 已可查询的工区；
* `complete: bool` —— 整包收齐且全部核验通过。

`finish()` 只是报告，之后仍可继续 `feed()` 补发。

### `rx.query(zone, origin, direction)`

对指定工区做射线拾取（世界坐标起点 + 方向，内部会单位化）：

* 命中 → `Hit(point, distance, node, primitive, triangle)`：最近交点的
  世界坐标、距离，以及**原 GLB** 的节点编号、图元编号、三角面编号；
* 未命中 → `None`（空结果）；
* 工区不可查询 → `ZoneUnavailable` 诊断（与空结果明确区分）：
  * `reason="header_incomplete"` —— 公共包头未收齐；
  * `reason="unknown_zone"` —— 工区名不在区表中；
  * `reason="incomplete"` —— 工区缺片，`missing_ranges` 给出缺口；
  * `reason="corrupt"` —— 数据损坏，`missing_ranges` 给出该工区数据范围。

射线语义：正反面都计入命中；落在边上、顶点上的射线计入命中；与三角形
**共面**（或平行）的射线跳过该面；只取射线正方向的交点；距离并列时按
(node, primitive, triangle) 依次取最小者。

## 拾取包格式（小端）

```
固定包头（32 字节）
  0  8s  魔数 "GLBPICK1"
  8  I   版本 = 1
 12  I   header_size（含区表）
 16  Q   total_size（整包字节数）
 24  I   zone_count
 28  I   header_crc32（对 header[0:28]+"\0\0\0\0"+header[32:] 计算）
区表（zone_count 条）
  H        name_len
  *        工区名（UTF-8）
  Q        data_offset
  Q        data_length
  32s      工区数据的 SHA-256
工区数据（每工区一段，互不重叠）
  I        tri_count
  ×tri_count 条记录（各 48 字节）：
     I   node       原 GLB 节点编号
     I   primitive  网格内图元编号
     I   triangle   图元内三角面编号
     9f  三个顶点的世界坐标
```

## 目录结构

```
zonepick/            核心库
  sender.py          build_pick_package（GLB → 拾取包）
  receiver.py        PickPackageReceiver（分片接收 + 射线拾取）
  raycast.py         Möller–Trumbore 双面求交
  _format.py         二进制格式定义
  types.py/errors.py 结果类型与异常
tools/make_sample_glb.py  样例 GLB 构造（两工区、共享网格、TRS/matrix 变换）
tests/test_zonepick.py    34 项测试（含验收流程）
vendor/dataclasses_json/  最小化 dataclasses_json 替代品
                          （仅为让自带 pygltflib 在无网络环境可用）
```

说明：本环境没有 pip，工作区自带的 pygltflib 依赖 `dataclasses_json`，
`vendor/` 下是按其所需接口（`dataclass_json`、`_decode_dataclass`、
`_ExtendedEncoder`）实现的最小替代品；在装有真正依赖的环境中，
pygltflib 与 zonepick 均无需该目录。
