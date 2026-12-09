# Expression morph-animation transfer

Standalone, Python 3.10+ standard-library implementation for transferring one
named morph-weight animation from a donor GLB 2.0 into a recipient GLB 2.0.

## API

```python
from expression_transfer import transfer_expression_animation

result = transfer_expression_animation(
    donor_glb="donor.glb",
    recipient_glb="recipient.glb",
    animation_name="Smile",
    output_glb="character-with-smile.glb",
)
```

Conventional aliases/entry points:

```python
from transfer import transfer
from solve import solve

transfer("donor.glb", "recipient.glb", "Smile", "out.glb")
solve("donor.glb", "recipient.glb", "Smile", "out.glb")
```

Command line:

```bash
python3 /workspace/expression_transfer.py donor.glb recipient.glb Smile out.glb
# or
python3 /workspace/transfer.py donor.glb recipient.glb Smile out.glb
```

`ExpressionTransferError` is a `ValueError` subclass. A failed call never
replaces an existing destination; the output is written to a temporary file in
the destination directory, validated, and atomically renamed. If the
destination did not exist, no temporary/output file remains after failure.

## Matching and transformation

- Weight channels are selected from the exact donor animation name.
- Channel target nodes are matched by exact non-empty unique `node.name`.
- Morph components are matched by unique `mesh.extras.targetNames` values.
- The two sides must have the same target-name set; order may differ.
- Each donor weight block is permuted into recipient target-name order.
- `LINEAR` and `STEP` preserve one value block per keyframe.
- `CUBICSPLINE` preserves the full `[inTangent, value, outTangent]` layout and
  permutes all three blocks.
- Time samples are validated as finite, non-negative, and strictly increasing.
- Ordinary and sparse weight accessors are expanded, validated, permuted, and
  written as new dense FLOAT/SCALAR accessors. The original component encoding
  for integer-normalized weight accessors is retained during permutation.
- Only selected `weights` channels are ported; other donor channels and their
  samples are ignored.
- Recipient geometry, materials, nodes, existing animations, accessors, and
  bufferViews keep their original indices and binary offsets. The recipient BIN
  prefix is streamed rather than loaded into memory.

## Checks

```bash
python3 -I /workspace/tests/test_expression_transfer.py
```

The suite covers reordered targets, LINEAR/STEP/CUBICSPLINE, sparse accessors,
multiple nodes, ignored other tracks, all required rejection cases, malformed
containers/tracks, atomic destination preservation, and repeated calls in one
process.

A scale/memory check is available in
`/workspace/tests/large_memory_check.py`; it generates two approximately
192 MiB GLBs with sub-MiB JSON and a 7.8 MiB expanded cubic track set.
