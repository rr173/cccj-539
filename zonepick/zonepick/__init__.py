"""zonepick：GLB 工区拾取包的发送与接收。

* 发送端：:func:`build_pick_package` 把一份静态 GLB 和指定工区打成
  一个二进制拾取包；
* 接收端：:class:`PickPackageReceiver` 从任意分片重建包内容，并对
  已收齐核验的工区提供世界坐标射线拾取。
"""

from .errors import (FragmentConflict, FragmentOutOfBounds, PickPackError,
                     PackageRejected)
from .receiver import PickPackageReceiver
from .sender import build_pick_package
from .types import (REASON_CORRUPT, REASON_HEADER_INCOMPLETE,
                    REASON_INCOMPLETE, REASON_UNKNOWN_ZONE, CorruptZone, Hit,
                    TransferStatus, ZoneUnavailable)

__version__ = "1.0.0"

__all__ = [
    "build_pick_package",
    "PickPackageReceiver",
    "Hit",
    "ZoneUnavailable",
    "TransferStatus",
    "CorruptZone",
    "PickPackError",
    "PackageRejected",
    "FragmentConflict",
    "FragmentOutOfBounds",
    "REASON_HEADER_INCOMPLETE",
    "REASON_UNKNOWN_ZONE",
    "REASON_INCOMPLETE",
    "REASON_CORRUPT",
]
