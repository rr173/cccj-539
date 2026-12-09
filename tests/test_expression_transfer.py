#!/usr/bin/env python3
"""Unittest coverage for expression_transfer.

Run: python3 -I /workspace/tests/test_expression_transfer.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE))

from expression_transfer import (  # noqa: E402
    ExpressionTransferError,
    GlbContainer,
    _read_scalar_accessor_dense,
    transfer_expression_animation,
)
from glb_factory import GlbFactory, f32_bytes  # noqa: E402


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def decoded_floats(raw: bytes) -> list[float]:
    return [value for (value,) in struct.iter_unpack("<f", raw)]


def sha256_range(path: Path, offset: int, length: int, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as handle:
        handle.seek(offset)
        while remaining:
            data = handle.read(min(chunk, remaining))
            if not data:
                raise AssertionError("range shorter than expected")
            digest.update(data)
            remaining -= len(data)
    return digest.hexdigest()


def sha256_file_prefix(path: Path, length: int, *, chunk: int = 1 << 20) -> str:
    return sha256_range(path, 0, length, chunk=chunk)


def bin_chunk_range(path: Path) -> tuple[int, int, int]:
    with GlbContainer.open(path) as glb:
        return glb.bin_data_offset, glb.bin_chunk_length, glb.buffer_length


def find_animation(glb: GlbContainer, name: str) -> tuple[int, dict]:
    animations = glb.json["animations"]  # type: ignore[index]
    matches = [i for i, a in enumerate(animations) if a.get("name") == name]
    assert len(matches) == 1, (name, matches)
    return matches[0], animations[matches[0]]


def read_weight_channel(glb: GlbContainer, animation: dict, channel_index: int = 0) -> dict:
    channel = animation["channels"][channel_index]
    sampler = animation["samplers"][channel["sampler"]]
    time_raw, time_ct, _, time_count = _read_scalar_accessor_dense(
        glb, sampler["input"], "test time"
    )
    weight_raw, weight_ct, normalized, weight_count = _read_scalar_accessor_dense(
        glb, sampler["output"], "test weight"
    )
    node_index = channel["target"]["node"]
    node = glb.json["nodes"][node_index]  # type: ignore[index]
    mesh = glb.json["meshes"][node["mesh"]]  # type: ignore[index]
    return {
        "channel": channel,
        "sampler": sampler,
        "interpolation": sampler.get("interpolation", "LINEAR"),
        "node_index": node_index,
        "node_name": node["name"],
        "target_names": list(mesh["extras"]["targetNames"]),
        "times": decoded_floats(time_raw),
        "weights": decoded_floats(weight_raw) if weight_ct == 5126 else None,
        "weight_raw": weight_raw,
        "component_type": weight_ct,
        "normalized": normalized,
        "weight_count": weight_count,
    }


class TransferTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="expr-transfer-test-")
        self.tmp = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def paths(self, name: str) -> tuple[Path, Path, Path]:
        return self.tmp / f"{name}.donor.glb", self.tmp / f"{name}.recipient.glb", self.tmp / f"{name}.out.glb"

    def build_linear_pair(self, *, donor_names=None, recipient_names=None):
        donor_names = donor_names or ["Smile", "Blink"]
        recipient_names = recipient_names or ["Blink", "Smile"]
        times = [0.0, 0.5, 1.0, 2.0]
        values = {
            "Smile": [0.0, 0.2, 0.8, 1.0],
            "Blink": [1.0, 0.9, 0.2, 0.0],
        }
        donor = GlbFactory()
        donor_node, _ = donor.add_character("Face", donor_names)
        donor.add_weight_animation(
            "Smile", donor_node, donor_names, times,
            interpolation="LINEAR", values=values,
        )
        donor_path, recipient_path, output_path = self.paths("linear")
        donor.write(donor_path)

        recipient = GlbFactory()
        recipient_node, _ = recipient.add_character("Face", recipient_names)
        recipient.add_existing_idle_animation(recipient_node)
        recipient.write(recipient_path)
        return (
            donor_path, recipient_path, output_path,
            donor_names, recipient_names, times, values,
            recipient, recipient_node,
        )

    def test_linear_reordered_targets_preserves_curves_and_recipient(self) -> None:
        (
            donor_path, recipient_path, output_path,
            donor_names, recipient_names, times, values,
            recipient_factory, recipient_node,
        ) = self.build_linear_pair()

        result = transfer_expression_animation(
            donor_path, recipient_path, "Smile", output_path
        )
        self.assertEqual(result.animation_name, "Smile")
        self.assertEqual(len(result.tracks), 1)
        track = result.tracks[0]
        self.assertEqual(track.donor_to_recipient, (1, 0))

        self.assertTrue(output_path.is_file())
        self.assertFalse(list(self.tmp.glob(".linear.out.glb.*.tmp")))

        with GlbContainer.open(output_path) as out:
            out_json = out.json
            assert out_json is not None
            self.assertEqual(
                [a["name"] for a in out_json["animations"]],
                ["Idle_KeepMe", "Smile"],
            )
            # Original recipient arrays/objects are prefix-preserved.
            original = recipient_factory.gltf_dict()
            self.assertEqual(out_json["accessors"][: len(original["accessors"])], original["accessors"])
            self.assertEqual(
                out_json["bufferViews"][: len(original["bufferViews"])],
                original["bufferViews"],
            )
            self.assertEqual(out_json["meshes"], original["meshes"])
            self.assertEqual(out_json["materials"], original["materials"])
            self.assertEqual(out_json["nodes"], original["nodes"])
            self.assertEqual(out_json["animations"][0], original["animations"][0])
            self.assertEqual(out_json["buffers"][0]["byteLength"], out.bin_chunk_length)

            anim_index, animation = find_animation(out, "Smile")
            self.assertEqual(anim_index, 1)
            self.assertEqual(len(animation["channels"]), 1)  # other donor track dropped
            channel_info = read_weight_channel(out, animation, 0)
            self.assertEqual(channel_info["node_name"], "Face")
            self.assertEqual(channel_info["node_index"], recipient_node)
            self.assertEqual(channel_info["target_names"], ["Blink", "Smile"])
            self.assertEqual(channel_info["interpolation"], "LINEAR")
            self.assertAlmostEqual(channel_info["times"], times, places=6)

            expected_weights: list[float] = []
            for frame in range(len(times)):
                for recipient_name in recipient_names:
                    donor_index = donor_names.index(recipient_name)
                    expected_weights.append(f32(values[donor_names[donor_index]][frame]))
            actual = [f32(v) for v in channel_info["weights"]]  # type: ignore[union-attr]
            self.assertEqual(len(actual), len(expected_weights))
            for actual_value, expected_value in zip(actual, expected_weights):
                self.assertAlmostEqual(actual_value, expected_value, places=6)

        # Existing recipient BIN range is byte-for-byte retained at the same
        # offsets inside the output's BIN chunk.
        recipient_offset, recipient_bin_len, recipient_buffer_len = bin_chunk_range(recipient_path)
        out_offset, out_bin_len, out_buffer_len = bin_chunk_range(output_path)
        self.assertEqual(recipient_buffer_len, recipient_bin_len)
        self.assertEqual(out_buffer_len, out_bin_len)
        old_hash = sha256_range(recipient_path, recipient_offset, recipient_buffer_len)
        new_hash = sha256_range(output_path, out_offset, recipient_buffer_len)
        self.assertEqual(new_hash, old_hash)

    def test_cubic_spline_permutes_in_value_and_both_tangent_blocks(self) -> None:
        donor_names = ["Smile", "Blink", "Surprise"]
        recipient_names = ["Blink", "Surprise", "Smile"]
        times = [0.0, 0.75, 1.5, 2.25]
        values = {
            "Smile": [0.1, 0.4, 0.9, 0.2],
            "Blink": [0.9, 0.6, 0.1, 0.8],
            "Surprise": [0.2, 0.7, 0.3, 1.0],
        }
        donor = GlbFactory()
        node, _ = donor.add_character("Face", donor_names)
        donor.add_weight_animation(
            "CubicFace", node, donor_names, times,
            interpolation="CUBICSPLINE", values=values,
        )
        donor_path = self.tmp / "cubic.donor.glb"
        recipient_path = self.tmp / "cubic.recipient.glb"
        output_path = self.tmp / "cubic.out.glb"
        donor.write(donor_path)

        recipient = GlbFactory()
        rnode, _ = recipient.add_character("Face", recipient_names)
        recipient.write(recipient_path)

        result = transfer_expression_animation(
            donor_path, recipient_path, "CubicFace", output_path
        )
        self.assertEqual(result.tracks[0].interpolation, "CUBICSPLINE")
        self.assertEqual(result.tracks[0].weight_count, len(times) * 3 * 3)

        with GlbContainer.open(output_path) as out:
            _, animation = find_animation(out, "CubicFace")
            info = read_weight_channel(out, animation)
            self.assertEqual(info["interpolation"], "CUBICSPLINE")
            self.assertEqual(info["target_names"], recipient_names)
            self.assertEqual(len(info["weights"]), len(times) * 3 * len(recipient_names))

            expected: list[float] = []
            for frame in range(len(times)):
                for segment in range(3):  # in, value, out
                    for recipient_name in recipient_names:
                        # Name sets are identical; only component order changes.
                        donor_name = recipient_name
                        value = values[donor_name][frame]
                        if segment == 0:
                            value -= 0.5  # factory's synthesized incoming tangent
                        elif segment == 2:
                            value += 0.5  # factory's synthesized outgoing tangent
                        expected.append(f32(value))
            actual = [f32(v) for v in info["weights"]]  # type: ignore[union-attr]
            self.assertEqual(actual, expected)

    def test_step_interpolation_is_preserved_with_reordered_names(self) -> None:
        donor_names = ["Smile", "Blink"]
        recipient_names = ["Blink", "Smile"]
        times = [0.0, 1.0, 2.0]
        values = {
            "Smile": [0.05, 0.55, 0.95],
            "Blink": [0.95, 0.45, 0.05],
        }
        donor = GlbFactory()
        node, _ = donor.add_character("Face", donor_names)
        donor.add_weight_animation(
            "StepFace", node, donor_names, times,
            interpolation="STEP", values=values,
            include_translation_track=False,
        )
        donor_path = self.tmp / "step.donor.glb"
        recipient_path = self.tmp / "step.recipient.glb"
        output_path = self.tmp / "step.out.glb"
        donor.write(donor_path)

        recipient = GlbFactory()
        recipient.add_character("Face", recipient_names)
        recipient.write(recipient_path)

        result = transfer_expression_animation(
            donor_path, recipient_path, "StepFace", output_path
        )
        self.assertEqual(result.tracks[0].interpolation, "STEP")

        with GlbContainer.open(output_path) as out:
            _, animation = find_animation(out, "StepFace")
            info = read_weight_channel(out, animation)
            self.assertEqual(info["interpolation"], "STEP")
            self.assertEqual(info["target_names"], recipient_names)
            expected = []
            for frame in range(len(times)):
                for recipient_name in recipient_names:
                    expected.append(f32(values[recipient_name][frame]))
            actual = [f32(v) for v in info["weights"]]  # type: ignore[union-attr]
            self.assertEqual(actual, expected)

    def test_normalized_unsigned_byte_weights_preserve_encoding_and_permutation(self) -> None:
        donor_path = self.tmp / "unorm8.donor.glb"
        recipient_path = self.tmp / "unorm8.recipient.glb"
        output_path = self.tmp / "unorm8.out.glb"

        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        time_acc = donor.add_float_scalar_accessor([0.0, 1.0, 2.0])
        # Donor block order is Smile,Blink for three keyframes.
        weight_raw = bytes([0, 255, 128, 64, 200, 10])
        weight_acc = donor.add_accessor(
            weight_raw, 5121, 6, "SCALAR", normalized=True
        )
        donor.animations.append({
            "name": "Norm8",
            "samplers": [{"input": time_acc, "output": weight_acc, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0, "target": {"node": node, "path": "weights"}}],
        })
        donor.add_zero_bytes(2)  # Align the final GLB BIN chunk.
        donor.write(donor_path)

        recipient = GlbFactory()
        recipient.add_character("Face", ["Blink", "Smile"])
        recipient.write(recipient_path)

        result = transfer_expression_animation(
            donor_path, recipient_path, "Norm8", output_path
        )
        self.assertEqual(result.tracks[0].component_type, 5121)
        self.assertTrue(result.tracks[0].normalized)

        with GlbContainer.open(output_path) as out:
            _, animation = find_animation(out, "Norm8")
            sampler = animation["samplers"][0]
            raw_out, component_type, normalized, count = _read_scalar_accessor_dense(
                out, sampler["output"], "unorm8 output"
            )
            self.assertEqual((component_type, normalized, count), (5121, True, 6))
            # Recipient order is Blink,Smile, so every two-component block swaps.
            self.assertEqual(list(raw_out), [255, 0, 64, 128, 10, 200])

    def test_sparse_weight_accessor_is_expanded_permuted_and_written_dense(self) -> None:
        donor_names = ["Smile", "Blink"]
        recipient_names = ["Blink", "Smile"]
        times = [0.0, 1.0, 2.0, 3.0]
        donor = GlbFactory()
        node, _ = donor.add_character("Face", donor_names)
        donor.add_weight_animation(
            "SparseSmile", node, donor_names, times,
            interpolation="LINEAR",
            values={"Smile": [0.0] * 4, "Blink": [0.0] * 4},
            sparse_indices=[1, 4, 7],
            sparse_values=[0.11, 0.44, 0.77],
            sparse_base=[0.0] * 8,
            include_translation_track=False,
        )
        donor_path = self.tmp / "sparse.donor.glb"
        recipient_path = self.tmp / "sparse.recipient.glb"
        output_path = self.tmp / "sparse.out.glb"
        donor.write(donor_path)

        recipient = GlbFactory()
        recipient.add_character("Face", recipient_names)
        recipient.write(recipient_path)

        transfer_expression_animation(donor_path, recipient_path, "SparseSmile", output_path)
        with GlbContainer.open(output_path) as out:
            _, animation = find_animation(out, "SparseSmile")
            sampler = animation["samplers"][0]
            output_accessor = out.json["accessors"][sampler["output"]]  # type: ignore[index]
            self.assertNotIn("sparse", output_accessor)
            info = read_weight_channel(out, animation)
            expected = [0.11, 0.0, 0.0, 0.0, 0.0, 0.44, 0.77, 0.0]
            actual = [round(v, 6) for v in info["weights"]]  # type: ignore[union-attr]
            self.assertEqual(actual, expected)

    def test_other_donor_tracks_are_ignored_without_decoding(self) -> None:
        donor_names = ["Smile", "Blink"]
        donor = GlbFactory()
        node, _ = donor.add_character("Face", donor_names)
        donor.add_weight_animation(
            "OnlyWeights", node, donor_names, [0.0, 1.0],
            values={"Smile": [0.1, 0.2], "Blink": [0.3, 0.4]},
            include_translation_track=True,
            bad_other_track=True,
        )
        donor_path = self.tmp / "other-tracks.donor.glb"
        recipient_path = self.tmp / "other-tracks.recipient.glb"
        output_path = self.tmp / "other-tracks.out.glb"
        donor.write(donor_path)

        recipient = GlbFactory()
        recipient.add_character("Face", ["Blink", "Smile"])
        recipient.write(recipient_path)

        result = transfer_expression_animation(
            donor_path, recipient_path, "OnlyWeights", output_path
        )
        self.assertEqual(len(result.tracks), 1)
        with GlbContainer.open(output_path) as out:
            _, animation = find_animation(out, "OnlyWeights")
            self.assertEqual(len(animation["channels"]), 1)
            self.assertEqual(animation["channels"][0]["target"]["path"], "weights")
            info = read_weight_channel(out, animation, 0)
            self.assertEqual(info["target_names"], ["Blink", "Smile"])
            self.assertEqual([round(v, 6) for v in info["weights"]], [0.3, 0.1, 0.4, 0.2])

    def test_multiple_named_nodes_in_one_action(self) -> None:
        times = [0.0, 1.0]
        donor = GlbFactory()
        face_node, _ = donor.add_character("Face", ["Smile", "Blink"])
        eyes_node, _ = donor.add_character("Eyes", ["EyeL", "EyeR"])
        anim_index = donor.add_weight_animation(
            "FaceAndEyes", face_node, ["Smile", "Blink"], times,
            values={"Smile": [0.1, 0.2], "Blink": [0.3, 0.4]},
            include_translation_track=False,
        )
        # Add a second weights channel targeting Eyes with a different order.
        eye_time = donor.add_float_scalar_accessor(times)
        eye_raw = f32_bytes([0.5, 0.6, 0.7, 0.8])  # donor order EyeL,EyeR per frame
        eye_out = donor.add_float_scalar_accessor(
            decoded_floats(eye_raw), min_max=None
        )
        animation = donor.animations[anim_index]
        animation["samplers"].append(
            {"input": eye_time, "output": eye_out, "interpolation": "LINEAR"}
        )
        animation["channels"].append(
            {"sampler": 1, "target": {"node": eyes_node, "path": "weights"}}
        )

        donor_path = self.tmp / "multi.donor.glb"
        recipient_path = self.tmp / "multi.recipient.glb"
        output_path = self.tmp / "multi.out.glb"
        donor.write(donor_path)

        recipient = GlbFactory()
        recipient.add_character("Face", ["Blink", "Smile"])
        recipient.add_character("Eyes", ["EyeR", "EyeL"])
        recipient.write(recipient_path)

        result = transfer_expression_animation(
            donor_path, recipient_path, "FaceAndEyes", output_path
        )
        self.assertEqual(len(result.tracks), 2)
        with GlbContainer.open(output_path) as out:
            _, animation = find_animation(out, "FaceAndEyes")
            self.assertEqual(len(animation["channels"]), 2)
            face = read_weight_channel(out, animation, 0)
            eyes = read_weight_channel(out, animation, 1)
            self.assertEqual(face["target_names"], ["Blink", "Smile"])
            self.assertEqual([round(x, 6) for x in face["weights"]], [0.3, 0.1, 0.4, 0.2])
            self.assertEqual(eyes["target_names"], ["EyeR", "EyeL"])
            self.assertEqual([round(x, 6) for x in eyes["weights"]], [0.6, 0.5, 0.8, 0.7])

    def test_failure_preserves_existing_output_and_allows_repeated_calls(self) -> None:
        donor_path, recipient_path, output_path, *_ = self.build_linear_pair()
        sentinel = self.tmp / "existing.bin"
        sentinel.write_bytes(b"BYTE-ONLY-KEEP-CONTENT-0123456789")
        # Point output at an existing destination with known content.
        bad_output = sentinel

        with self.assertRaises(ExpressionTransferError) as caught:
            transfer_expression_animation(
                donor_path, recipient_path, "DoesNotExist", bad_output
            )
        self.assertIn("找不到名为", str(caught.exception))
        self.assertEqual(sentinel.read_bytes(), b"BYTE-ONLY-KEEP-CONTENT-0123456789")
        self.assertEqual(list(self.tmp.glob(".existing.bin.*.tmp")), [])

        missing_output = self.tmp / "never-created.glb"
        with self.assertRaises(ExpressionTransferError):
            transfer_expression_animation(
                donor_path, recipient_path, "DoesNotExist", missing_output
            )
        self.assertFalse(missing_output.exists())
        self.assertEqual(list(self.tmp.glob(".never-created.glb.*.tmp")), [])

        # Same process can now make several valid repeated requests.
        for call in range(3):
            path = self.tmp / f"repeat-{call}.glb"
            result = transfer_expression_animation(
                donor_path, recipient_path, "Smile", path
            )
            self.assertTrue(path.is_file())
            self.assertEqual(result.animation_name, "Smile")

        # Existing destination is atomically replaced only on success.
        transfer_expression_animation(
            donor_path, recipient_path, "Smile", sentinel
        )
        self.assertNotEqual(sentinel.read_bytes(), b"BYTE-ONLY-KEEP-CONTENT-0123456789")
        self.assertTrue(sentinel.read_bytes()[:4] == b"glTF")

    def test_reject_semantic_conditions(self) -> None:
        donor_path, recipient_path, output_path, *_ = self.build_linear_pair()

        # Recipient already has the requested action name.
        existing_recipient = self.tmp / "existing-action.recipient.glb"
        recipient = GlbFactory()
        node, _ = recipient.add_character("Face", ["Blink", "Smile"])
        recipient.add_weight_animation(
            "Smile", node, ["Blink", "Smile"], [0.0, 1.0],
            values={"Blink": [0.0, 1.0], "Smile": [1.0, 0.0]},
            include_translation_track=False,
        )
        recipient.write(existing_recipient)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(donor_path, existing_recipient, "Smile", output_path)
        self.assertIn("接收模型已存在同名动作", str(cm.exception))
        self.assertFalse(output_path.exists())

        # Missing corresponding node.
        missing_node_recipient = self.tmp / "missing-node.recipient.glb"
        recipient = GlbFactory()
        recipient.add_character("OtherPart", ["Blink", "Smile"])
        recipient.write(missing_node_recipient)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(donor_path, missing_node_recipient, "Smile", output_path)
        self.assertIn("找不到对应部位", str(cm.exception))
        self.assertIn("Face", str(cm.exception))

        # Different morph name set.
        set_mismatch_recipient = self.tmp / "set-mismatch.recipient.glb"
        recipient = GlbFactory()
        recipient.add_character("Face", ["Blink", "Frown"])
        recipient.write(set_mismatch_recipient)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(donor_path, set_mismatch_recipient, "Smile", output_path)
        self.assertIn("形变名称集合不同", str(cm.exception))
        self.assertIn("Smile", str(cm.exception))
        self.assertIn("Frown", str(cm.exception))

        # Duplicate targetNames.
        duplicate_names_donor = self.tmp / "duplicate-names.donor.glb"
        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Smile"])
        donor.add_weight_animation(
            "Dup", node, ["Smile", "Smile"], [0.0, 1.0],
            values={"Smile": [0.0, 1.0]}, include_translation_track=False,
        )
        donor.write(duplicate_names_donor)
        recipient_ok = self.tmp / "duplicate-names.recipient.glb"
        recipient = GlbFactory()
        recipient.add_character("Face", ["Smile", "Blink"])
        recipient.write(recipient_ok)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(duplicate_names_donor, recipient_ok, "Dup", output_path)
        self.assertIn("重名形变", str(cm.exception))

        # Selected action has no weights channel.
        no_weights_donor = self.tmp / "no-weights.donor.glb"
        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        donor.add_existing_idle_animation(node)  # named Idle_KeepMe and translation only
        donor.write(no_weights_donor)
        no_weights_recipient = self.tmp / "no-weights.recipient.glb"
        recipient = GlbFactory()
        recipient.add_character("Face", ["Smile", "Blink"])
        recipient.write(no_weights_recipient)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(
                no_weights_donor, no_weights_recipient, "Idle_KeepMe", output_path
            )
        self.assertIn("没有 weights 轨道", str(cm.exception))

    def test_bad_magic_and_truncated_bin_report_file_and_block(self) -> None:
        donor_path, recipient_path, output_path, *_ = self.build_linear_pair()

        bad_magic = self.tmp / "bad-magic.glb"
        data = bytearray(donor_path.read_bytes())
        data[:4] = b"XXXX"
        bad_magic.write_bytes(data)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(bad_magic, recipient_path, "Smile", output_path)
        message = str(cm.exception)
        self.assertIn(str(bad_magic), message)
        self.assertIn("坏魔数", message)
        self.assertIn("GLB header magic", message)

        truncated_bin = self.tmp / "truncated-bin.glb"
        data = bytearray(donor_path.read_bytes())
        truncated_size = len(data) - 80
        struct.pack_into("<I", data, 8, truncated_size)
        truncated_bin.write_bytes(bytes(data[:truncated_size]))
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(truncated_bin, recipient_path, "Smile", output_path)
        message = str(cm.exception)
        self.assertIn(str(truncated_bin), message)
        self.assertIn("块截断", message)
        self.assertIn("BIN", message)

    def test_selected_track_range_sparse_shape_and_values_errors(self) -> None:
        donor_path, recipient_path, output_path, *_ = self.build_linear_pair()

        # Corrupt the selected output accessor count/shape via JSON mutation.
        shape_bad_donor = self.tmp / "shape-bad.donor.glb"

        def mutate_shape(gltf: dict) -> None:
            anim = gltf["animations"][0]
            out_acc = gltf["accessors"][anim["samplers"][0]["output"]]
            out_acc["count"] = 999

        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        donor.add_weight_animation(
            "Smile", node, ["Smile", "Blink"], [0.0, 1.0],
            values={"Smile": [0.1, 0.2], "Blink": [0.3, 0.4]},
            include_translation_track=False,
        )
        donor.write(shape_bad_donor, json_mutator=mutate_shape)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(shape_bad_donor, recipient_path, "Smile", output_path)
        message = str(cm.exception)
        self.assertIn(str(shape_bad_donor), message)
        self.assertIn("轨道形状不符", message)
        self.assertIn("访问器 #", message)

        # Accessor range beyond its bufferView: shrink output BV byteLength.
        range_bad_donor = self.tmp / "range-bad.donor.glb"

        def mutate_range(gltf: dict) -> None:
            anim = gltf["animations"][0]
            out_acc = gltf["accessors"][anim["samplers"][0]["output"]]
            gltf["bufferViews"][out_acc["bufferView"]]["byteLength"] = 4

        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        donor.add_weight_animation(
            "Smile", node, ["Smile", "Blink"], [0.0, 1.0],
            values={"Smile": [0.1, 0.2], "Blink": [0.3, 0.4]},
            include_translation_track=False,
        )
        donor.write(range_bad_donor, json_mutator=mutate_range)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(range_bad_donor, recipient_path, "Smile", output_path)
        message = str(cm.exception)
        self.assertIn("访问范围越界", message)
        self.assertIn("访问器 #", message)
        self.assertIn("bufferView #", message)

        # Sparse duplicate index.
        sparse_dup_donor = self.tmp / "sparse-dup.donor.glb"
        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        donor.add_weight_animation(
            "Sparse", node, ["Smile", "Blink"], [0.0, 1.0],
            values={"Smile": [0.0, 0.0], "Blink": [0.0, 0.0]},
            sparse_indices=[0, 0], sparse_values=[0.1, 0.2],
            sparse_base=[0.0] * 4, include_translation_track=False,
        )
        donor.write(sparse_dup_donor)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(sparse_dup_donor, recipient_path, "Sparse", output_path)
        self.assertIn("稀疏下标重复", str(cm.exception))
        self.assertIn(str(sparse_dup_donor), str(cm.exception))

        # Sparse index out of range.
        sparse_oob_donor = self.tmp / "sparse-oob.donor.glb"
        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        donor.add_weight_animation(
            "Sparse", node, ["Smile", "Blink"], [0.0, 1.0],
            values={"Smile": [0.0, 0.0], "Blink": [0.0, 0.0]},
            sparse_indices=[4], sparse_values=[0.1],
            sparse_base=[0.0] * 4, include_translation_track=False,
        )
        donor.write(sparse_oob_donor)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(sparse_oob_donor, recipient_path, "Sparse", output_path)
        self.assertIn("稀疏下标越界", str(cm.exception))

        # Non-finite weight sample.
        nan_donor = self.tmp / "nan-weight.donor.glb"
        donor = GlbFactory()
        node, _ = donor.add_character("Face", ["Smile", "Blink"])
        donor.add_weight_animation(
            "NaN", node, ["Smile", "Blink"], [0.0, 1.0],
            values={"Smile": [0.1, float("nan")], "Blink": [0.2, 0.3]},
            include_translation_track=False,
        )
        donor.write(nan_donor)
        with self.assertRaises(ExpressionTransferError) as cm:
            transfer_expression_animation(nan_donor, recipient_path, "NaN", output_path)
        self.assertIn("非有限值", str(cm.exception))

        # Negative and non-increasing time axes.
        for label, times, fragment in [
            ("negative-time", [-0.1, 1.0], "时间轴含负值"),
            ("nonmonotonic-time", [0.0, 0.0], "时间轴未严格递增"),
        ]:
            bad_donor = self.tmp / f"{label}.donor.glb"
            donor = GlbFactory()
            node, _ = donor.add_character("Face", ["Smile", "Blink"])
            donor.add_weight_animation(
                "BadTime", node, ["Smile", "Blink"], times,
                values={"Smile": [0.1, 0.2], "Blink": [0.3, 0.4]},
                include_translation_track=False,
            )
            donor.write(bad_donor)
            with self.assertRaises(ExpressionTransferError) as cm:
                transfer_expression_animation(bad_donor, recipient_path, "BadTime", output_path)
            message = str(cm.exception)
            self.assertIn(fragment, message)
            self.assertIn(str(bad_donor), message)
            self.assertIn("时间轴", message)

        # A failed malformed request must preserve an existing destination and
        # the same process must still serve a legal request afterward.
        sentinel = b"KEEP-EXISTING-OUTPUT-AFTER-MALFORMED-REQUEST"
        output_path.write_bytes(sentinel)
        with self.assertRaises(ExpressionTransferError):
            transfer_expression_animation(bad_donor, recipient_path, "BadTime", output_path)
        self.assertEqual(output_path.read_bytes(), sentinel)
        self.assertEqual(list(self.tmp.glob(f".{output_path.name}.*.tmp")), [])

        recovery = transfer_expression_animation(
            donor_path, recipient_path, "Smile", output_path
        )
        self.assertTrue(output_path.read_bytes()[:4] == b"glTF")
        self.assertEqual(recovery.animation_name, "Smile")
        self.assertEqual(list(self.tmp.glob(f".{output_path.name}.*.tmp")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
