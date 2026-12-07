-- SPDX-License-Identifier: Apache-2.0
/-!
# `Ninfer.Ops.TensorParallel.Schedule` — hazard-free batching of the all-reduce

Modelled on `Cloth.Avbd.Coloring`: the AVBD block-update colours the constraint hypergraph so a
kernel dispatches one colour batch at a time, same-colour vertices sharing no constraint and so
writing no common memory. The staged all-reduce has the same shape, and the BPF spike showed why it
matters — each driver submission costs ~10 us, so a decode-step reduce must issue every transfer in
one captured graph, not one sync per transfer. A captured batch is legal exactly when its transfers
are pairwise hazard-free, which is a two-"colour" partition:

* **reduce colour** — source `g` (1..G-1) reads its rank buffer and writes *its own* scratch. The
  eager draft reused one scratch, a write hazard that serialises the phase; per-source scratch makes
  the G-1 transfers independent, so they share one batch.
* **broadcast colour** — target `g` reads the root buffer and writes its own rank buffer; again
  independent.

`native_decide` fixtures check the partition is hazard-free for the group sizes that run here (2, 3,
4), exactly as `Coloring.lean` checks its colourings.
-/

namespace Ninfer.Ops.TensorParallel.Schedule

/-- A transfer reads one buffer and writes another; buffers are identified by `Nat`. -/
structure Xfer where
  read  : Nat
  write : Nat
deriving DecidableEq, Repr

/-- Two transfers may share one captured batch when neither writes a buffer the other reads or
writes (reads may overlap: a broadcast's many targets all read the root). -/
def hazardFree (a b : Xfer) : Bool :=
  a.write ≠ b.write && a.write ≠ b.read && b.write ≠ a.read

/-- Every unordered pair of a list is hazard-free. -/
def pairwiseHazardFree : List Xfer → Bool
  | [] => true
  | x :: xs => xs.all (fun y => hazardFree x y) && pairwiseHazardFree xs

/-- Rank `g`'s own buffer id. -/
def rankBuf (g : Nat) : Nat := g
/-- Source `g`'s private scratch id, disjoint from every rank buffer of a `G`-rank group. -/
def scratchBuf (G g : Nat) : Nat := G + g

/-- Reduce colour with per-source scratch: source `g` reads `rankBuf g`, writes `scratchBuf G g`. -/
def reducePhase (G : Nat) : List Xfer :=
  (List.range (G - 1)).map (fun i => { read := rankBuf (i + 1), write := scratchBuf G (i + 1) })

/-- Broadcast colour: target `g` reads the root buffer 0, writes `rankBuf g`. -/
def broadcastPhase (G : Nat) : List Xfer :=
  (List.range (G - 1)).map (fun i => { read := rankBuf 0, write := rankBuf (i + 1) })

/-- The eager draft's shared scratch, to show it is *not* hazard-free: every source writes buffer
`G`, so no two may share a batch. -/
def reducePhaseSharedScratch (G : Nat) : List Xfer :=
  (List.range (G - 1)).map (fun i => { read := rankBuf (i + 1), write := G })

-- Per-source scratch is a hazard-free batch at every group size that runs here.
example : pairwiseHazardFree (reducePhase 2) = true := by native_decide
example : pairwiseHazardFree (reducePhase 3) = true := by native_decide
example : pairwiseHazardFree (reducePhase 4) = true := by native_decide
example : pairwiseHazardFree (broadcastPhase 2) = true := by native_decide
example : pairwiseHazardFree (broadcastPhase 3) = true := by native_decide
example : pairwiseHazardFree (broadcastPhase 4) = true := by native_decide

-- The shared-scratch eager form is not batchable for G > 2: two sources write the same buffer.
example : pairwiseHazardFree (reducePhaseSharedScratch 3) = false := by native_decide

end Ninfer.Ops.TensorParallel.Schedule
