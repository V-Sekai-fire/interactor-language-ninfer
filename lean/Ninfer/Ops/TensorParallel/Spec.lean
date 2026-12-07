-- SPDX-License-Identifier: Apache-2.0
/-!
# `Ninfer.Ops.TensorParallel.Spec` — tensor parallel, as arithmetic

What a tensor-parallel forward must compute, independent of how many ranks run it or how the
all-reduce moves bytes. A layer splits its matmuls across `G` ranks and reduces once per matmul:

* **Row-parallel out-projection + all-reduce.** The contraction (input) dimension is cut into `G`
  shards. Each rank holds its shard of the weight row and its shard of the activation, forms a
  partial dot, and the all-reduce adds the `G` partials. The result must equal the dense dot. That
  is `dot_flatten`: a dot over concatenated shards equals the sum of the per-shard dots. The
  all-reduce is any procedure that returns that sum (ring reduce-scatter/all-gather or
  host-accumulate both do), so `lsum` stands for it; `allreduce_correct` is the statement the
  kernel's parity gate checks against.
* **Column-parallel in-projection.** Output rows are partitioned across ranks with no exchange; the
  concatenation of each rank's rows is the dense output (`mv_append`).

Arithmetic is exact (`Int`): this fixes the *algorithm*, the invariant the float kernels are then
measured against (next-token KL ~ 0, top-1 identical). Float matmul is not associative, so the
equality here is the intended semantics, not a bit claim about the device.
-/

namespace Ninfer.Ops.TensorParallel

/-- A dot product over two vectors; a ragged tail contributes nothing. -/
def dot : List Int → List Int → Int
  | (a :: as), (b :: bs) => a * b + dot as bs
  | _, _ => 0

/-- The all-reduce result as arithmetic: the sum of the ranks' partials. Any transport that returns
this sum is correct, whatever order it adds in. -/
def lsum : List Int → Int := List.foldr (· + ·) 0

@[simp] theorem lsum_nil : lsum [] = 0 := rfl
@[simp] theorem lsum_cons (a : Int) (l : List Int) : lsum (a :: l) = a + lsum l := rfl

/-- Splitting the contraction dimension in two and adding the partial dots is the whole dot. This is
the two-rank row-parallel + all-reduce step. -/
theorem dot_append :
    ∀ (xs ws : List Int), xs.length = ws.length → ∀ (ys vs : List Int),
      dot (xs ++ ys) (ws ++ vs) = dot xs ws + dot ys vs
  | [], [], _, ys, vs => by simp [dot]
  | [], (_ :: _), h, _, _ => by simp at h
  | (_ :: _), [], h, _, _ => by simp at h
  | (x :: xs), (w :: ws), h, ys, vs => by
      have h' : xs.length = ws.length := by
        simpa [List.length_cons] using h
      simp only [List.cons_append, dot]
      rw [dot_append xs ws h' ys vs, ← Int.add_assoc]

/-- The all-reduce over `G` shards: a dot over the concatenated shards equals the sum of the
per-shard dots. `xss` are the activation shards, `wss` the weight-row shards, in rank order; the
shards of one rank have equal length. -/
theorem dot_flatten :
    ∀ (xss wss : List (List Int)), xss.map (·.length) = wss.map (·.length) →
      dot xss.flatten wss.flatten = lsum (List.zipWith dot xss wss)
  | [], [], _ => by simp [dot, lsum]
  | [], (_ :: _), h => by simp at h
  | (_ :: _), [], h => by simp at h
  | (x :: xs), (w :: ws), h => by
      have hpair : x.length = w.length ∧ xs.map (·.length) = ws.map (·.length) := by
        simpa [List.map_cons, List.cons.injEq] using h
      simp only [List.flatten_cons, List.zipWith_cons_cons, lsum_cons]
      rw [dot_append x w hpair.1 xs.flatten ws.flatten, dot_flatten xs ws hpair.2]

/-- `dot` is symmetric. -/
theorem dot_comm : ∀ (a b : List Int), dot a b = dot b a
  | [], [] => rfl
  | [], (_ :: _) => rfl
  | (_ :: _), [] => rfl
  | (x :: xs), (y :: ys) => by
      simp only [dot]; rw [dot_comm xs ys, Int.mul_comm]


/-- All-reduce correctness, stated as the gate reads it: for shards that partition the row and the
activation, the summed partials equal the dense dot. -/
theorem allreduce_correct (row x : List Int) (wss xss : List (List Int))
    (hrow : wss.flatten = row) (hx : xss.flatten = x)
    (hshape : xss.map (·.length) = wss.map (·.length)) :
    lsum (List.zipWith dot xss wss) = dot row x := by
  subst hrow; subst hx
  -- zipWith dot xss wss vs the row-major dot_flatten (wss, xss): dot is symmetric in shape here,
  -- so reorder the shards to match and reduce to dot_flatten.
  have hcomm : List.zipWith dot xss wss = List.zipWith dot wss xss := by
    clear hshape
    induction xss generalizing wss with
    | nil => cases wss <;> simp
    | cons a as ih =>
      cases wss with
      | nil => simp
      | cons b bs =>
        simp only [List.zipWith_cons_cons, ih bs]
        congr 1
        -- dot a b = dot b a
        exact dot_comm a b
  rw [hcomm, ← dot_flatten wss xss (by simpa using hshape.symm)]

/-- Dense matrix-vector product: each output row is its dot with the activation. -/
def mv (W : List (List Int)) (x : List Int) : List Int := W.map (fun row => dot row x)

/-- Column parallel: output rows partition across ranks with no exchange; concatenation is dense. -/
theorem mv_append (A B : List (List Int)) (x : List Int) :
    mv (A ++ B) x = mv A x ++ mv B x := by
  simp [mv, List.map_append]

/-- A smoke evaluation: three-way shard of a dot equals the dense dot. -/
example :
    lsum (List.zipWith dot [[1, 2], [3], [4, 5, 6]] [[7, 8], [9], [1, 2, 3]])
      = dot [1, 2, 3, 4, 5, 6] [7, 8, 9, 1, 2, 3] := by
  decide

end Ninfer.Ops.TensorParallel
