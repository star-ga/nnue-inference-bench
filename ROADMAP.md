# Roadmap

- **MIND path on a released compiler.** The MIND kernel currently needs a compiler
  built from the compiler repository's main branch (runtime-indexed tensor
  parameters). When the next release carries them, pin it, run `tools/infer_mind.py`
  in CI, and gate it on the pinned trace checksum like the C++ paths. Done when the
  MIND row in the results table is produced by CI, bit-identical to the reference.
- **Native backend.** When the compiler's native backend admits the tensor C ABI,
  the MIND path builds through it instead of the MLIR route; same checksum gate.

## Numerics contract on the float policy and device records (2026-12-01)

Status: Proposed; implementation and validation pending.

Documentation only. No code of this section exists. No performance claim. Based on recent research. Existing priorities and release gates do not change. This section follows two sections of the MIND compiler roadmap (2026-12-01). The first is "Float fusion policy and bit-equal function versions (2026-12-01)". The second is "One normative table of integer, conversion and evaluation-order results (2026-12-01)". This section waits for both.

Scope limit: no change to the model file, the position generator, the trace layout or the pinned checksum values.

Owned work:

- The numerics contract of `README.md` and `docs/BENCHMARK.md` names the compiler rule: no fused multiply-add unless the program calls the named fused operation. The MIND kernel calls no fused operation.
- When the compiler image check exists, it reads the MIND library of the MLIR row. It reads the native image too, when the native row exists. It finds no fused instruction. A planted fixture that calls the named fused operation is the positive control: the same check must find it.
- The trace gets a run record for each substrate: CPU, GPU, TPU and NPU. Each record holds the pinned trace checksum and the SHA-256 of the trace bytes, and it names the path that made it. A record of a GPU, TPU or NPU run also names the device model, the driver version and the firmware version, and a field that the host cannot read shows unknown. The CPU record comes from CI and the GPU record from the CUDA path of this repository. This repository has no TPU path and no NPU path. Those two substrates stay unverified until a run record from a device harness exists. No CPU result is ever shown under a TPU or NPU label. A record of a path that is not MIND code is never counted as a record of a MIND backend.
- The rounding casts of `mind/nnue.mind` take their result from the conversion cells of the number table of the compiler. A vector file lists each cast use (multiply, add and square) with the input bits and the expected output bits.

Acceptance: the image check finds no fused instruction in each MIND library, and it finds the planted fixture. The trace checksum of each path equals the pinned reference checksum, and one changed trace byte fails the check. Each cast vector gives one result on each compiler path that the number table lists. One planted wrong expected byte turns exactly its row red. The record table names CPU, GPU, TPU and NPU, recorded traces share one SHA-256, and no run record shows unverified. A planted GPU record with no driver version fails the record check.

## Benchmark runs on the measurement controls (2026-12-01)

Status: Proposed; implementation and validation pending.

Documentation only. No code of this section exists. No performance claim. Based on recent research. Existing priorities and release gates do not change. This section follows the section "Measurement controls for performance gates (2026-12-01)" of the MIND compiler roadmap (2026-12-01).

Scope limit: no change to the model file, the position generator or the trace layout. A path with a different trace stays void.

Owned work:

- A control row: one path runs against itself in the same session, in interleaved runs. The two sets give the noise band of that session. The results table shows the band beside each speed ratio.
- Interleaved runs: the paths alternate inside one session. They no longer run one path after the other. Each row stores the page mode of the host and the low 16 bits of the start address of each input buffer.
- Discarded runs: each new binary discards its first runs, and the results file stores that count beside the warm-up count. The reported time stays the best batch. The label of each other statistic, such as p50, names that statistic.
- Native row beside the MLIR row. The native back end must first admit the tensor C ABI (see the item "Native backend" above). Then the MIND path has one row for each route. Both rows pass the same checksum gate. The checksum record of each row names CPU, GPU, TPU and NPU. A substrate with no run record shows unverified.
- One session for each table: each ratio of the results table compares rows of one session.
- Peak memory: the harness records no memory today, and each row says "memory not measured". A column for the worst peak, with the payload bytes beside it, follows later.
- One checksum file holds the pinned trace checksum for each batch size and seed. `tools/validate_results.py`, CI and the release pin of the MIND row read it. The pin of the MIND row stores the compiler version beside the checksum (see the item "MIND path on a released compiler" above).
- The report lists wins and losses, and it names each row that it leaves out.

Acceptance: a control of one path against itself gives an interval that contains 1.00. A planted slow-down in one path fails the gate. A rate above the physical limit of the host fails the harness. No performance claim comes from a run with a failed control. A shared CI runner gives no timing gate. Timing gates run on a quiet host.
