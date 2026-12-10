"""最小化的 ``dataclasses_json`` 替代品（仅标准库）。

本环境无法安装第三方依赖，而工作区自带的 pygltflib 只从
``dataclasses_json`` 导入三个符号：

* ``dataclass_json`` 装饰器；
* ``dataclasses_json.core._decode_dataclass``；
* ``dataclasses_json.core._ExtendedEncoder``。

这里只实现 pygltflib 实际依赖的行为：

* 从普通 dict 递归解码 dataclass 实例，支持 ``Optional``/``List``/
  ``Dict``/PEP-604 联合类型；非 dataclass 类型的字段（例如 pygltflib
  的 ``Attributes``）保持原样（pygltflib 自己会再做包装）；
* 缺失字段回退到 dataclass 默认值（pygltflib 所有字段都有默认值）；
* JSON 编码器额外支持 dataclass、Enum、日期与字节。
"""

from __future__ import annotations

import json
import types
import typing
from dataclasses import MISSING, fields, is_dataclass
from datetime import date, datetime
from enum import Enum

__all__ = ["dataclass_json", "_decode_dataclass", "_ExtendedEncoder"]


def _to_plain(obj):
    """把 dataclass/枚举等递归转成可 JSON 序列化的普通结构。"""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, Enum):
        return obj.value
    return obj


def _decode_value(tp, value, infer_missing):
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is getattr(types, "UnionType", None):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if not args:
            return value
        for arg in args:
            if isinstance(arg, type) and is_dataclass(arg) and isinstance(value, dict):
                return _decode_dataclass(arg, value, infer_missing)
        return _decode_value(args[0], value, infer_missing)
    if origin in (list, tuple):
        args = typing.get_args(tp)
        item_tp = args[0] if args else typing.Any
        return [_decode_value(item_tp, v, infer_missing) for v in value]
    if origin is dict:
        args = typing.get_args(tp)
        val_tp = args[1] if len(args) == 2 else typing.Any
        return {k: _decode_value(val_tp, v, infer_missing) for k, v in value.items()}
    if isinstance(tp, type) and is_dataclass(tp) and isinstance(value, dict):
        return _decode_dataclass(tp, value, infer_missing)
    return value


def _decode_dataclass(cls, kvs, infer_missing=False):
    """从映射解码 dataclass 实例（真实库同名私有函数的子集）。"""
    if isinstance(kvs, cls):
        return kvs
    if not (isinstance(cls, type) and is_dataclass(cls)):
        return kvs
    kwargs = {}
    for f in fields(cls):
        if f.name in kvs:
            kwargs[f.name] = _decode_value(f.type, kvs[f.name], infer_missing)
        elif infer_missing and f.default is MISSING and f.default_factory is MISSING:
            kwargs[f.name] = None
    return cls(**kwargs)


class _ExtendedEncoder(json.JSONEncoder):
    """支持 dataclass / Enum / 日期 / 字节的 JSON 编码器。"""

    def default(self, o):
        if is_dataclass(o) and not isinstance(o, type):
            return _to_plain(o)
        if isinstance(o, Enum):
            return o.value
        if isinstance(o, (datetime, date)):
            return o.isoformat()
        if isinstance(o, (bytes, bytearray)):
            return o.decode("utf-8")
        return json.JSONEncoder.default(self, o)


def dataclass_json(cls=None, **_kwargs):
    """给 dataclass 附加 to_json/from_json/to_dict/from_dict 便捷方法。"""

    def wrap(klass):
        def to_json(self, **kw):
            return json.dumps(_to_plain(self), cls=_ExtendedEncoder, **kw)

        @classmethod
        def from_json(cls_, s, **kw):
            return _decode_dataclass(cls_, json.loads(s), kw.get("infer_missing", False))

        def to_dict(self):
            return _to_plain(self)

        @classmethod
        def from_dict(cls_, d):
            return _decode_dataclass(cls_, d, False)

        klass.to_json = to_json
        klass.from_json = from_json
        klass.to_dict = to_dict
        klass.from_dict = from_dict
        return klass

    if cls is None:
        return wrap
    return wrap(cls)
