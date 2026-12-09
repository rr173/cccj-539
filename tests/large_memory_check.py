#!/usr/bin/env python3
"""Large GLB generation and memory/correctness check for expression_transfer.

Subcommands:
  generate           create two ~192 MiB GLBs in a directory
  transfer-inprocess call the public API in this process and report RSS
  verify-output      independently check the large output curves and BIN prefix
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import struct
import sys
import time
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from expression_transfer import (  # noqa: E402
    GlbContainer,
    _read_scalar_accessor_dense,
    transfer_expression_animation,
)

DONOR_NAMES = ["Smile", "Blink", "Mouth", "Brow"]
RECIPIENT_NAMES = ["Brow", "Smile", "Mouth", "Blink"]
ANIMATION_NAME = "BigSmile"
MORPH_COUNT = len(DONOR_NAMES)
FRAME_COUNT = 150_000
TARGET_BIN_BYTES = 192 * 1024 * 1024


def align4(value: int) -> int:
    return (value + 3) & ~3


def make_time_bytes(frame_count: int) -> bytes:
    data = bytearray(frame_count * 4)
    for frame in range(frame_count):
        struct.pack_into("<f", data, frame * 4, frame / 100.0)
    return bytes(data)


def donor_weight_value(frame: int, segment: int, morph: int) -> float:
    value = (((frame + 1) * 1009 + (segment + 1) * 97 + (morph + 1) * 17) % 100_000) / 100_000.0
    if segment == 0:
        value -= 0.30
    elif segment == 2:
        value += 0.30
    return value


def make_donor_weight_bytes(frame_count: int, morph_count: int) -> bytes:
    count = frame_count * 3 * morph_count
    data = bytearray(count * 4)
    for frame in range(frame_count):
        for segment in range(3):
            base = frame * 3 * morph_count + segment * morph_count
            for morph in range(morph_count):
                flat = base + morph
                struct.pack_into(
                    "<f",
                    data,
                    flat * 4,
                    donor_weight_value(frame, segment, morph),
                )
    return bytes(data)


def write_zero_chunk(handle: Any, length: int, chunk_size: int = 1 << 20) -> None:
    zero = b"\0" * chunk_size
    remaining = length
    while remaining:
        size = min(chunk_size, remaining)
        handle.write(zero[:size])
        remaining -= size


def write_character_glb(
    path: Path,
    *,
    target_names: list[str],
    include_donor_tracks: bool,
    frame_count: int = FRAME_COUNT,
    morph_count: int = MORPH_COUNT,
    target_bin_bytes: int = TARGET_BIN_BYTES,
) -> dict[str, int]:
    time_bytes = make_time_bytes(frame_count) if include_donor_tracks else b""
    weight_bytes = (
        make_donor_weight_bytes(frame_count, morph_count)
        if include_donor_tracks
        else b""
    )
    morph_data = [
        struct.pack("<9f", *([0.01 * (m + 1), 0.0, 0.0] * 3))
        for m in range(morph_count)
    ]

    position = 0
    offsets: dict[str, int] = {}

    def place(length: int) -> int:
        nonlocal position
        offset = align4(position)
        position = offset + length
        return offset

    if include_donor_tracks:
        offsets["time"] = place(len(time_bytes))
        offsets["weight"] = place(len(weight_bytes))

    morph_offsets = [place(len(data)) for data in morph_data]
    big_offset = align4(position)
    big_length = target_bin_bytes - big_offset
    big_length -= big_length % 12  # VEC3 FLOAT elements
    bin_length = big_offset + big_length

    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    if include_donor_tracks:
        time_bv = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": offsets["time"], "byteLength": len(time_bytes),
        })
        weight_bv = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": offsets["weight"], "byteLength": len(weight_bytes),
        })
        time_acc = len(accessors)
        accessors.append({
            "bufferView": time_bv, "componentType": 5126, "count": frame_count,
            "type": "SCALAR", "min": [0.0], "max": [frame_count / 100.0],
            "name": "BigSmile.time",
        })
        weight_acc = len(accessors)
        accessors.append({
            "bufferView": weight_bv, "componentType": 5126,
            "count": frame_count * 3 * morph_count, "type": "SCALAR",
            "name": "BigSmile.weights",
        })
    else:
        time_acc = weight_acc = -1

    morph_acc_indices: list[int] = []
    for m, (offset, data) in enumerate(zip(morph_offsets, morph_data)):
        bv_index = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": offset, "byteLength": len(data),
            "target": 34962,
        })
        acc_index = len(accessors)
        value = 0.01 * (m + 1)
        accessors.append({
            "bufferView": bv_index, "componentType": 5126, "count": 3,
            "type": "VEC3",
            "min": [value, 0.0, 0.0],
            "max": [value, 0.0, 0.0],
            "name": f"morph.{target_names[m]}",
        })
        morph_acc_indices.append(acc_index)

    big_bv = len(buffer_views)
    buffer_views.append({
        "buffer": 0, "byteOffset": big_offset, "byteLength": big_length,
        "target": 34962, "name": "large-model-data",
    })
    big_acc = len(accessors)
    accessors.append({
        "bufferView": big_bv, "componentType": 5126,
        "count": big_length // 12, "type": "VEC3",
        "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0],
        "name": "large-positions",
    })

    mesh: dict[str, Any] = {
        "name": "FaceMesh",
        "primitives": [{
            "attributes": {"POSITION": big_acc},
            "material": 0,
            "mode": 4,
            "targets": [{"POSITION": acc} for acc in morph_acc_indices],
        }],
        "extras": {"targetNames": list(target_names)},
    }
    node = {"name": "Face", "mesh": 0}
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "large-memory-check"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [mesh],
        "materials": [{
            "name": "FaceMaterial",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.2, 0.2, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.7,
            },
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": bin_length}],
    }
    if include_donor_tracks:
        gltf["animations"] = [{
            "name": ANIMATION_NAME,
            "samplers": [{
                "input": time_acc,
                "output": weight_acc,
                "interpolation": "CUBICSPLINE",
            }],
            "channels": [{
                "sampler": 0,
                "target": {"node": 0, "path": "weights"},
            }],
        }]

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_chunk = json_bytes + b" " * ((-len(json_bytes)) % 4)
    total_length = 12 + 8 + len(json_chunk) + 8 + bin_length

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total_length))
        handle.write(struct.pack("<I4s", len(json_chunk), b"JSON"))
        handle.write(json_chunk)
        handle.write(struct.pack("<I4s", bin_length, b"BIN\x00"))

        current = 0

        def write_section(offset: int, data: bytes) -> None:
            nonlocal current
            if offset > current:
                write_zero_chunk(handle, offset - current, chunk_size=4096)
            handle.write(data)
            current = offset + len(data)

        if include_donor_tracks:
            write_section(offsets["time"], time_bytes)
            write_section(offsets["weight"], weight_bytes)
        for offset, data in zip(morph_offsets, morph_data):
            write_section(offset, data)

        if big_offset > current:
            write_zero_chunk(handle, big_offset - current, chunk_size=4096)
        write_zero_chunk(handle, big_length)
        current = big_offset + big_length

        if current != bin_length:
            raise RuntimeError(f"BIN write length mismatch {current} != {bin_length}")

    return {
        "path": str(path),
        "bin_length": bin_length,
        "file_size": path.stat().st_size,
        "json_bytes": len(json_bytes),
        "big_length": big_length,
        "weight_bytes": len(weight_bytes),
        "time_bytes": len(time_bytes),
    }


def command_generate(args: argparse.Namespace) -> int:
    directory = Path(args.dir)
    directory.mkdir(parents=True, exist_ok=True)
    donor_info = write_character_glb(
        directory / "donor.glb", target_names=DONOR_NAMES, include_donor_tracks=True
    )
    recipient_info = write_character_glb(
        directory / "recipient.glb", target_names=RECIPIENT_NAMES, include_donor_tracks=False
    )
    print(json.dumps({"donor": donor_info, "recipient": recipient_info}, indent=2))
    return 0


def rss_kb() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return -1


def command_transfer_inprocess(args: argparse.Namespace) -> int:
    baseline_rss = rss_kb()
    started = time.perf_counter()
    result = transfer_expression_animation(
        args.donor, args.recipient, ANIMATION_NAME, args.output, verify_output=True
    )
    elapsed = time.perf_counter() - started
    peak_hwm_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    after_rss = rss_kb()
    metrics = {
        "output": args.output,
        "elapsed_seconds": round(elapsed, 3),
        "baseline_rss_kib": baseline_rss,
        "after_rss_kib": after_rss,
        "peak_hwm_kib": peak_hwm_kb,
        "peak_delta_vs_baseline_mib": round((peak_hwm_kb - baseline_rss) / 1024, 2),
        "output_bytes": result.output_bytes,
        "track_count": len(result.tracks),
        "track_payload_bytes": sum(
            len(t.time_payload) + len(t.weight_payload) for t in result.tracks
        ),
    }
    print(json.dumps(metrics, indent=2))
    return 0


def sha256_range(path: Path, offset: int, length: int) -> str:
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as handle:
        handle.seek(offset)
        while remaining:
            data = handle.read(min(1 << 20, remaining))
            if not data:
                raise RuntimeError("unexpected EOF while hashing")
            digest.update(data)
            remaining -= len(data)
    return digest.hexdigest()


def command_verify_output(args: argparse.Namespace) -> int:
    donor_path = Path(args.donor)
    recipient_path = Path(args.recipient)
    output_path = Path(args.output)

    with GlbContainer.open(output_path) as out:
        assert out.json is not None
        animations = out.json["animations"]
        matches = [i for i, a in enumerate(animations) if a.get("name") == ANIMATION_NAME]
        assert len(matches) == 1, matches
        animation = animations[matches[0]]
        assert len(animation["channels"]) == 1
        channel = animation["channels"][0]
        sampler = animation["samplers"][channel["sampler"]]
        assert sampler["interpolation"] == "CUBICSPLINE"
        time_raw, ct, _, time_count = _read_scalar_accessor_dense(out, sampler["input"], "time")
        weight_raw, wct, _, weight_count = _read_scalar_accessor_dense(out, sampler["output"], "weight")
        assert ct == 5126 and wct == 5126
        assert time_count == FRAME_COUNT
        assert weight_count == FRAME_COUNT * 3 * MORPH_COUNT

        node = out.json["nodes"][channel["target"]["node"]]
        names = out.json["meshes"][node["mesh"]]["extras"]["targetNames"]
        assert names == RECIPIENT_NAMES, names
        name_to_recipient = {name: i for i, name in enumerate(names)}
        mapping = [name_to_recipient[name] for name in DONOR_NAMES]

        expected_time = make_time_bytes(FRAME_COUNT)
        assert time_raw == expected_time, "time curve bytes mismatch"

        expected_weight = bytearray(len(weight_raw))
        for frame in range(FRAME_COUNT):
            for segment in range(3):
                donor_base = frame * 3 * MORPH_COUNT + segment * MORPH_COUNT
                output_base = donor_base
                for morph in range(MORPH_COUNT):
                    value = donor_weight_value(frame, segment, morph)
                    recipient_component = mapping[morph]
                    output_flat = output_base + recipient_component
                    struct.pack_into("<f", expected_weight, output_flat * 4, value)
        assert weight_raw == bytes(expected_weight), "permuted cubic weight curve mismatch"

        with GlbContainer.open(recipient_path) as recipient:
            recipient_offset = recipient.bin_data_offset
            recipient_length = recipient.buffer_length
        output_offset = out.bin_data_offset
        old_hash = sha256_range(recipient_path, recipient_offset, recipient_length)
        new_hash = sha256_range(output_path, output_offset, recipient_length)
        assert old_hash == new_hash, "recipient BIN prefix was not preserved"

    print(json.dumps({
        "status": "OK",
        "frames": FRAME_COUNT,
        "morphs": MORPH_COUNT,
        "weight_samples": weight_count,
        "curve_bytes": len(time_raw) + len(weight_raw),
        "recipient_bin_prefix_sha256": old_hash,
        "output_size": output_path.stat().st_size,
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--dir", required=True)
    gen.set_defaults(func=command_generate)

    run = sub.add_parser("transfer-inprocess")
    run.add_argument("--donor", required=True)
    run.add_argument("--recipient", required=True)
    run.add_argument("--output", required=True)
    run.set_defaults(func=command_transfer_inprocess)

    verify = sub.add_parser("verify-output")
    verify.add_argument("--donor", required=True)
    verify.add_argument("--recipient", required=True)
    verify.add_argument("--output", required=True)
    verify.set_defaults(func=command_verify_output)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
