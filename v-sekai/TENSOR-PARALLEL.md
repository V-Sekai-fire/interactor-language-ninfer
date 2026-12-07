# Tensor parallel for the 2-bit Bonsai 2 27B body

Goal: run one forward pass across several GeForce cards (3090 + 4090, or 2-3x 3090) with the
layer's matmuls split across ranks and a cross-rank reduce each layer, so single-stream decode
scales with card count instead of serializing. The 2-bit ternary body (`t2_g128_fp16`) must be
preserved: QEngine is INT4-only and has no ternary path, so this cannot move off ninfer.

## Why this is new code, not a flag

`--devices` builds a **layer pipeline**: `StageRuntime` in `src/models/qwen3_5/execution/stage_runtime.h`
says "a stage owns its layers whole"; the residual leaves rank 0, crosses each later stage, and the
last stage sends it back (`forward[]` / `back` / `control[]` `StageLink`s). The embedding, head and
round state stay on rank 0. There is **no sharded-projection path and no cross-rank reduce** anywhere
in `src/runtime` or `src/models/qwen3_5`. `stage_link.h` calls itself "the substrate of a
tensor-parallel exchange" and `device.h` reserves "tensor groups" (`kMaxRanks = 8`), but only the
point-to-point pipeline substrate exists.

## Approach

Tensor parallel over `G` ranks, no GPU P2P required (GeForce has none): every cross-rank exchange
stages through pinned host memory, exactly as `StageLink::StagedHost` already does and as QEngine's
measured 1.3.4+ path does.

Per transformer layer, with the hidden size `H` and the TP group of size `G`:

1. **Column-parallel in-projections.** Each rank holds `1/G` of the `q/k/v` heads and `1/G` of the
   MLP `gate_up` columns. No communication to produce them; each rank attends over its own heads and
   runs its own gate_up/activation.
2. **Row-parallel out-projections.** `o_proj` and `down_proj` are split by rows so each rank computes
   a partial sum of the full `H`-wide output over its shard.
3. **All-reduce** the two partial sums (one after attention, one after the MLP) across the group, so
   every rank holds the full residual for the next layer. This is the only communication per layer.

The embedding and LM head stay replicated on every rank (or sharded with a final all-gather); the
GDN linear-attention state is per-head, so it shards with the heads and needs no exchange.

### All-reduce on StageLink (increment 1, the foundation)

`StageLink` is one-way point to point. Build an `AllReduce` over a ring of `G` links:
- Ring reduce-scatter then all-gather (`2(G-1)` steps, each `H/G` bytes), or for `G<=3` a
  host-accumulate (each rank D2H its partial into a shared pinned buffer, one rank sums, H2D back).
  Start with host-accumulate for `G<=3` (our case) because it is simplest to make capture-safe and
  to prove; add the ring later for `G>=4`.
- Must be legal inside a whole-pass graph capture: use the `send_payload`/`recv_payload` +
  `mark_*`/`wait_*` halves exactly as the pipeline capture does (see the capture rules in
  `stage_link.h`), never an eager `send` inside a capture.

Test without the model, and without touching the live server: `RankContext` supports **two ranks on
one physical device** ("a test mode that exercises the multi-rank paths on one card"), and
`StageLinkOptions.force_staged` runs the real StagedHost protocol on one card. A GoogleTest fills
each rank's buffer with known values, all-reduces, and checks every rank holds the exact sum, both
eagerly and inside a captured graph. This gate can fail loudly and runs in CI on any single-GPU
runner (the existing `CUDA build and tests (sm_86, no GPU)` job builds; a GPU job runs it).

### Sharding the ternary weights (increment 2)

The `t2_g128_fp16` body packs weights in groups of 128 with fp16 scales. Column/row splits must fall
on group boundaries so each shard stays a valid `t2_g128` tensor with its own scales. Head counts and
the MLP intermediate must divide by `G` (or pad). This is done at load in the weight loader for the
qwen3_5 program; it does not change the kernels, only which slice each rank loads.

### Forward, GDN, MTP/DFlash2, vision (increments 3-5)

- Replace the pipeline forward with a TP forward in `qwen3_5/execution` when a `--tensor-parallel`
  (or `--devices` with a new `--parallel tensor`) group is selected: per layer, local in-proj ->
  local attention/MLP -> row-parallel out-proj -> all-reduce.
- GDN recurrent state is per-head and shards with the heads; verify the two-stage GDN path.
- The MTP head and DFlash2 drafter live on rank 0 today; keep them there reading the reduced
  residual, or shard the head with a final all-gather. Prove drafter acceptance is unchanged.
- Vision tower stays resident on one rank (already how `--vision-residency resident` behaves under a
  device split) or replicated; it is not on the per-token hot path.

## Gates (every increment lands behind one that can fail)

1. All-reduce parity: 2 ranks on 1 card, eager and captured, exact-sum check.
2. Weight-shard round-trip: concat of the `G` shards equals the original `t2_g128` tensor bit for bit.
3. Forward parity: TP forward logits vs the single-GPU forward, next-token KL ~ 0 and top-1 identical
   on a fixed prompt set (the `debug-model` scalar-tap method).
4. Throughput: 2x3090 and 3090+4090 decode tok/s vs the pipeline baseline, recorded.

## Order of work

1. `AllReduce` on `StageLink` + the one-card two-rank parity test. (foundation; no model, no risk)
2. Ternary weight sharding at load + shard round-trip test.
3. TP forward for one layer behind a flag, forward-parity gate on a 1-layer slice.
4. Full model TP forward; GDN, then MTP/DFlash2 parity.
5. Flag wiring (`--parallel tensor`), calibration for the TP path, throughput record, serve swap
   only after gates 1-4 pass.

Live-server rule: the production `ninfer-serve` keeps the pipeline + 1M-context config until gate 4
passes on a branch build; TP is validated on the two-ranks-on-one-card harness and a scratch port
first.

## Spike + BPF findings (2026-12-07, live 3090 + 4090)

`v-sekai/spikes/all_reduce_spike.cu` is a standalone (nvcc + cudart only) two-rank all-reduce over
pinned-host staging across dev0 (3090) and dev1 (4090) — the same reduce-to-root + broadcast as the
engine primitive, no GPU P2P. Built `nvcc -arch=sm_86`, run beside the live server.

Measured (PCIe shared with the running server):

| all-reduce payload | us / all-reduce | staged GB/s | correctness |
|---|---:|---:|---|
| 256 KB (64Ki floats)  | ~225   | 4.67 | exact sum, 0 mismatches |
| 4.19 MB (1Mi floats)  | ~3,150 | 5.33 | exact sum, 0 mismatches |
| 33.6 MB (8Mi floats)  | ~24,800| 5.41 | exact sum, 0 mismatches |

The exact-sum result on real hardware is the empirical witness of the Lean `allreduce_correct`.

BPF (`bpftrace`, ioctl tracepoint on the spike): the staged path is driver/DMA-bound — 835 nvidia
ioctls across the run, latency clustered at **8-16 us per driver submission**, a tail to 1-2 ms for
the 32 MB transfers. So the fixed per-transfer driver cost (~10 us) dominates small payloads.

**Consequence for the primitive.** A decode-step residual all-reduce is tiny (hidden ~5120 ->
~20 KB per token), well inside the latency-bound regime, and a layer issues it ~60 times a token.
The sync-per-step eager form (and the draft `src/core/all_reduce.cu`) pays the ~10 us driver cost
four times per layer; at 60 layers that is milliseconds of pure submission overhead per token. The
production primitive must therefore be the **graph-captured** form from the design above (one
captured pass issues every layer's transfers with fences, no host sync between them), with the eager
form kept only as the test/reference. Bandwidth is not the constraint at decode; submission latency
is. Prefill (large payloads) is bandwidth-bound instead and the eager form is already near the bus.

## Schedule: AVBD-coloured batching (Lean, `Ninfer.Ops.TensorParallel.Schedule`)

The BPF profile makes the per-transfer driver cost (~10 us) the thing to amortise at decode, so the
all-reduce must be one captured graph, not a sync per transfer. A captured batch is legal only when
its transfers are pairwise hazard-free, which is the same question AVBD answers with graph colouring
(`Cloth.Avbd.Coloring`: same colour -> no shared constraint -> no shared write). Here the colours are
the two phases. `Schedule.lean` models each transfer as the buffers it reads and writes and checks,
with `native_decide` at the group sizes that run (2, 3, 4), that:

* the reduce phase with **per-source scratch** is pairwise hazard-free (distinct writes, no
  write/read overlap) -- so its G-1 transfers share one batch;
* the broadcast phase is pairwise hazard-free (shared reads of the root are fine);
* the eager draft's **single shared scratch is not** hazard-free for G > 2 (two sources write it),
  which is why it serialises -- the fixture returns `false`.

`src/core/all_reduce.cu` is updated to per-source scratch to match, so the graph-captured form is a
re-expression of the same proved schedule rather than a new hazard question.
