"""zonepick 的异常体系。

接收端通过这些异常把"明确报错"的场景与正常返回区分开：

* :class:`PackageRejected` —— 公共包头无效（魔数错误、版本不支持、
  校验和错误、工区记录越界/重叠/畸形）。抛出前接收器已复位，
  同一对象随后可以继续接收合法包。
* :class:`FragmentConflict` —— 片段与**已核验**的字节冲突，已明确拒绝，
  已可查询的工区不受影响。
* :class:`FragmentOutOfBounds` —— 片段超出包头声明的包总大小。
"""


class PickPackError(Exception):
    """zonepick 所有异常的基类。"""


class PackageRejected(PickPackError):
    """公共包头无效，整个包被拒绝（接收器已复位，可重新接收）。"""


class FragmentConflict(PickPackError):
    """片段与已核验的字节冲突，该片段被明确拒绝。"""


class FragmentOutOfBounds(PickPackError):
    """片段范围超出包头声明的包总大小。"""
