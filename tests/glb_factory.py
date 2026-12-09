"""Small dependency-free GLB 2.0 fixture factory for expression_transfer tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Callable


def align4(value: int) -> int:
    return (value + 3) & ~3


def f32_bytes(values: list[float] | tuple[float, ...]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def u16_bytes(values: list[int] | tuple[int, ...]) -> bytes:
    return struct.pack(f"<{len(values)}H", *values)


class GlbFactory:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self.animations: list[dict[str, Any]] = []
        self.scenes: list[dict[str, Any]] = [{"nodes": []}]
        self.extra_json: dict[str, Any] = {}

    def add_buffer_bytes(self, data: bytes, *, target: int | None = None, alignment: int = 4) -> int:
        offset = align4(len(self.buffer))
        self.buffer.extend(b"\0" * (offset - len(self.buffer)))
        bv_index = len(self.buffer_views)
        view: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            view["target"] = target
        self.buffer_views.append(view)
        self.buffer.extend(data)
        return bv_index

    def add_zero_bytes(self, length: int) -> None:
        self.buffer.extend(b"\0" * length)

    def add_accessor(
        self,
        data: bytes,
        component_type: int,
        count: int,
        accessor_type: str,
        *,
        target: int | None = None,
        normalized: bool = False,
        min_max: tuple[list[float], list[float]] | None = None,
        sparse: dict[str, Any] | None = None,
        name: str | None = None,
        byte_offset: int = 0,
    ) -> int:
        bv_index = self.add_buffer_bytes(data, target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_index,
            "byteOffset": byte_offset,
            "componentType": component_type,
            "count": count,
            "type": accessor_type,
        }
        if normalized:
            acc["normalized"] = True
        if min_max is not None:
            acc["min"], acc["max"] = min_max
        if sparse is not None:
            acc["sparse"] = sparse
        if name:
            acc["name"] = name
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add_float_scalar_accessor(
        self,
        values: list[float],
        *,
        min_max: tuple[list[float], list[float]] | None = None,
        name: str | None = None,
        sparse: dict[str, Any] | None = None,
    ) -> int:
        return self.add_accessor(
            f32_bytes(values),
            5126,
            len(values),
            "SCALAR",
            min_max=min_max or ([min(values)], [max(values)]),
            sparse=sparse,
            name=name,
        )

    def add_character(
        self,
        node_name: str,
        target_names: list[str],
        *,
        base_color: tuple[float, float, float, float] = (1.0, 0.2, 0.2, 1.0),
    ) -> tuple[int, int]:
        material_index = len(self.materials)
        self.materials.append(
            {
                "name": f"{node_name}_Material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(base_color),
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.6,
                },
            }
        )

        positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        position_acc = self.add_accessor(
            f32_bytes(positions),
            5126,
            3,
            "VEC3",
            target=34962,
            min_max=([0.0, 0.0, 0.0], [1.0, 1.0, 0.0]),
            name=f"{node_name}_positions",
        )

        morph_targets: list[int] = []
        for index, _name in enumerate(target_names):
            # Distinct harmless deltas; semantics are not checked by transfer.
            delta = [0.01 * (index + 1), 0.0, 0.0] * 3
            morph_acc = self.add_accessor(
                f32_bytes(delta),
                5126,
                3,
                "VEC3",
                target=34962,
                min_max=([0.01 * (index + 1), 0.0, 0.0],
                         [0.01 * (index + 1), 0.0, 0.0]),
                name=f"{node_name}_morph_{index}",
            )
            morph_targets.append(morph_acc)

        mesh_index = len(self.meshes)
        self.meshes.append(
            {
                "name": f"{node_name}_Mesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": position_acc},
                        "material": material_index,
                        "mode": 4,
                        "targets": [{"POSITION": acc} for acc in morph_targets],
                    }
                ],
                "extras": {"targetNames": list(target_names)},
            }
        )

        node_index = len(self.nodes)
        self.nodes.append({"name": node_name, "mesh": mesh_index})
        self.scenes[0]["nodes"].append(node_index)
        return node_index, mesh_index

    def add_existing_idle_animation(self, node_index: int) -> int:
        # A valid unrelated recipient action that must survive unchanged.
        times = [0.0, 1.0, 2.0]
        translation = [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.2, 0.0]
        time_acc = self.add_float_scalar_accessor(times, name="Idle.time")
        output_acc = self.add_accessor(
            f32_bytes(translation), 5126, 3, "VEC3", name="Idle.translation"
        )
        sampler_index = 0
        animation = {
            "name": "Idle_KeepMe",
            "samplers": [
                {"input": time_acc, "output": output_acc, "interpolation": "LINEAR"}
            ],
            "channels": [
                {"sampler": sampler_index, "target": {"node": node_index, "path": "translation"}}
            ],
        }
        self.animations.append(animation)
        return len(self.animations) - 1

    def add_weight_animation(
        self,
        name: str,
        node_index: int,
        target_names: list[str],
        times: list[float],
        *,
        interpolation: str = "LINEAR",
        values: dict[str, list[float]] | None = None,
        cubic_tangents: dict[str, tuple[list[float], list[float]]] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
        sparse_base: list[float] | None = None,
        include_translation_track: bool = True,
        bad_other_track: bool = False,
    ) -> int:
        morph_count = len(target_names)
        frame_count = len(times)
        time_acc = self.add_float_scalar_accessor(times, name=f"{name}.time")

        if interpolation == "CUBICSPLINE":
            assert cubic_tangents is not None or values is not None
            raw: list[float] = []
            for frame in range(frame_count):
                for segment in range(3):
                    for morph_index, morph_name in enumerate(target_names):
                        if cubic_tangents is not None:
                            incoming, outgoing = cubic_tangents[morph_name]
                            if segment == 0:
                                value = incoming[frame]
                            elif segment == 1:
                                value = values[morph_name][frame] if values else 0.0
                            else:
                                value = outgoing[frame]
                        else:
                            value = values[morph_name][frame]
                            # Synthesize recognizable tangents around values.
                            if segment == 0:
                                value = value - 0.5
                            elif segment == 2:
                                value = value + 0.5
                        raw.append(float(value))
            expected_count = frame_count * 3 * morph_count
        else:
            assert values is not None
            raw = []
            for frame in range(frame_count):
                for morph_name in target_names:
                    raw.append(float(values[morph_name][frame]))
            expected_count = frame_count * morph_count

        assert len(raw) == expected_count

        sparse_descriptor = None
        if sparse_indices is not None:
            assert sparse_values is not None
            # Base dense accessor is attached to the parent accessor.
            base_data = f32_bytes(sparse_base if sparse_base is not None else [0.0] * expected_count)
            base_bv = self.add_buffer_bytes(base_data)
            index_component = 5123 if expected_count <= 65535 else 5125
            index_data = (
                u16_bytes(sparse_indices)
                if index_component == 5123
                else struct.pack(f"<{len(sparse_indices)}I", *sparse_indices)
            )
            indices_bv = self.add_buffer_bytes(index_data)
            values_bv = self.add_buffer_bytes(f32_bytes(sparse_values))
            sparse_descriptor = {
                "count": len(sparse_indices),
                "indices": {
                    "bufferView": indices_bv,
                    "byteOffset": 0,
                    "componentType": index_component,
                },
                "values": {"bufferView": values_bv, "byteOffset": 0},
            }
            weight_acc = len(self.accessors)
            self.accessors.append(
                {
                    "bufferView": base_bv,
                    "byteOffset": 0,
                    "componentType": 5126,
                    "count": expected_count,
                    "type": "SCALAR",
                    "sparse": sparse_descriptor,
                    "name": f"{name}.weights.sparse",
                }
            )
        else:
            weight_acc = self.add_float_scalar_accessor(
                raw, name=f"{name}.weights", min_max=None
            )

        samplers: list[dict[str, Any]] = [
            {
                "input": time_acc,
                "output": weight_acc,
                "interpolation": interpolation,
            }
        ]
        channels: list[dict[str, Any]] = [
            {"sampler": 0, "target": {"node": node_index, "path": "weights"}}
        ]

        if include_translation_track:
            translation_times = times
            t_time_acc = self.add_float_scalar_accessor(
                translation_times, name=f"{name}.other.time"
            )
            translation_values = []
            for k in range(frame_count):
                translation_values.extend([float(k) * 0.01, 0.0, 0.0])
            t_out_acc = self.add_accessor(
                f32_bytes(translation_values), 5126, frame_count, "VEC3",
                name=f"{name}.other.translation",
            )
            samplers.append(
                {"input": t_time_acc, "output": t_out_acc, "interpolation": "LINEAR"}
            )
            channels.append(
                {"sampler": 1, "target": {"node": node_index, "path": "translation"}}
            )

        if bad_other_track:
            # Deliberately unreferenceable other track; transfer must ignore it.
            samplers.append({"input": 9999, "output": 9998, "interpolation": "LINEAR"})
            channels.append(
                {"sampler": len(samplers) - 1,
                 "target": {"node": node_index, "path": "scale"}}
            )

        animation = {"name": name, "samplers": samplers, "channels": channels}
        self.animations.append(animation)
        return len(self.animations) - 1

    def gltf_dict(self, json_mutator: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        gltf = {
            "asset": {"version": "2.0", "generator": "expression-transfer-tests"},
            "scene": 0,
            "scenes": self.scenes,
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.buffer)}],
            "animations": self.animations,
        }
        gltf.update(self.extra_json)
        if json_mutator is not None:
            json_mutator(gltf)
        return gltf

    def write(
        self,
        path: str | Path,
        *,
        json_mutator: Callable[[dict[str, Any]], None] | None = None,
        patch_bytes: Callable[[bytearray], None] | None = None,
    ) -> Path:
        path = Path(path)
        gltf = self.gltf_dict(json_mutator)
        json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        json_padding = (-len(json_bytes)) % 4
        json_chunk = json_bytes + b" " * json_padding
        bin_chunk = bytes(self.buffer)
        if patch_bytes is not None:
            patched = bytearray(
                struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(json_chunk) + 8 + len(bin_chunk))
                + struct.pack("<I4s", len(json_chunk), b"JSON")
                + json_chunk
                + struct.pack("<I4s", len(bin_chunk), b"BIN\x00")
                + bin_chunk
            )
            patch_bytes(patched)
            path.write_bytes(patched)
            return path

        total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
        with path.open("wb") as out:
            out.write(struct.pack("<4sII", b"glTF", 2, total))
            out.write(struct.pack("<I4s", len(json_chunk), b"JSON"))
            out.write(json_chunk)
            out.write(struct.pack("<I4s", len(bin_chunk), b"BIN\x00"))
            out.write(bin_chunk)
        return path


def reversed_names(names: list[str]) -> list[str]:
    return list(reversed(names))
