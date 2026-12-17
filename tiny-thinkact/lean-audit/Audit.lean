import Mathlib

/-!
# Lean audit of doc124/doc125/doc126 arithmetic and structural claims
Kernel-checked in Lean 4 + Mathlib (v4.9.0). `lake env lean Audit.lean` must exit 0
with no errors and no `sorry`. Claims are stated exactly as used in the docs;
see council judge round R60 for statement-fidelity assessment.
-/

namespace Audit

/-! ## A. Exact rational/integer audits of quoted numbers -/

/-- Parameter count of hr097-model48 TinyLM: tok + ln_f + head + 2 layers. -/
theorem param_count :
    13 * 64 + 64 + 13 * 64
      + 2 * (64 + 192 * 64 + 64 * 64 + 64 + 170 * 64 + 170 * 64 + 64 * 170)
      = 100032 := by
  norm_num

/-- fp32 KV-cache bytes ledger: 2 layers × {K,V} × 48 positions × 64 dims × 4 bytes. -/
theorem kv_bytes : 2 * 2 * 48 * 64 * 4 = 49152 := by norm_num

/-- Weight MACs per position per layer (qkv + out + gate + up + down). -/
theorem macs_per_layer : 192 * 64 + 64 * 64 + 170 * 64 + 170 * 64 + 64 * 170 = 49024 := by
  norm_num

/-- Binary-chain afterBinary per-seed accuracies (hundredths): 98, 99, 76, 100, 78. -/
theorem afters_sum :
    ((98 : ℚ) / 100 + 99 / 100 + 76 / 100 + 100 / 100 + 78 / 100) = 451 / 100 := by
  norm_num

/-- Haiku R59's afters-sum 3.51 is the same sum with the seed-9204 term (100/100) dropped. -/
theorem haiku_dropped_term :
    ((98 : ℚ) / 100 + 99 / 100 + 76 / 100 + 78 / 100) = 351 / 100 := by
  norm_num

/-- Binary-chain final bin44 per-seed accuracies sum to 1.93. -/
theorem finals_sum :
    ((79 : ℚ) / 100 + 385 / 1000 + 31 / 100 + 31 / 100 + 135 / 1000) = 193 / 100 := by
  norm_num

/-- Official retention ratio-of-means: 1.93 / 4.51 = 193/451. -/
theorem giq_ratio : (193 / 100 : ℚ) / (451 / 100) = 193 / 451 := by norm_num

/-- GIQ = ratio/5 lies strictly between 0.085 and 0.086 (quoted 0.0856 / 0.086). -/
theorem giq_value_bounds :
    (85 : ℚ) / 1000 < 193 / 451 / 5 ∧ (193 : ℚ) / 451 / 5 < 86 / 1000 := by
  norm_num

/-- Conditioned dose means (doc124): 27% mean 553/750, 10% mean 153/1000, diff 1753/3000 ≈ 0.5843. -/
theorem dose_means :
    (((109 : ℚ) / 1000 + 946 / 1000 + 1157 / 1000) / 3 = 553 / 750)
      ∧ (((113 : ℚ) / 1000 + 237 / 1000 + 109 / 1000) / 3 = 153 / 1000)
      ∧ ((553 : ℚ) / 750 - 153 / 1000 = 1753 / 3000) := by
  norm_num

/-- Dose diff rounds to 0.584 at 3dp (strictly between 0.584 and 0.585). -/
theorem dose_diff_bounds :
    (584 : ℚ) / 1000 < 1753 / 3000 ∧ (1753 : ℚ) / 3000 < 585 / 1000 := by
  norm_num

/-- joint@153600 ternFin mean is 622/625 = 0.9952. -/
theorem joint_mean :
    (((1 : ℚ) + 998 / 1000 + 982 / 1000 + 999 / 1000 + 997 / 1000) / 5 = 622 / 625) := by
  norm_num

/-- 0.9952 ≥ 0.92 (Luna threshold, doc122/doc124). -/
theorem joint_mean_ge : (92 : ℚ) / 100 ≤ 622 / 625 := by norm_num

/-- Bootstrap CI half-width: (0.1272 − 0.0531)/2 = 741/20000 = 0.03705;
    Haiku prediction (>0.03) holds and his falsifier (<0.01) fails. -/
theorem bootstrap_halfwidth :
    (((1272 : ℚ) / 10000 - 531 / 10000) / 2 = 741 / 20000)
      ∧ (3 : ℚ) / 100 < 741 / 20000
      ∧ ¬ ((741 : ℚ) / 20000 < 1 / 100) := by
  norm_num

/-- Ordered seed-resample tuples at n=5: 5^5 = 3125 (Haiku R59). -/
theorem ordered_resamples : 5 ^ 5 = 3125 := by norm_num

/-- Unordered multisets of size 5 from 5 seeds: C(9,5) = 126. -/
theorem unordered_resamples : Nat.choose 9 5 = 126 := by decide

/-! ## B. RoPE: attention logits depend only on relative distance -/

/-- Adjacent-pair rotation dot product expands to a function of (x − y) only:
    (e₁e₂ + o₁o₂)·cos(x−y) + (e₁o₂ − o₁e₂)·sin(x−y). This is the algebraic core of
    "RoPE scores depend only on relative position" used in doc126 §1/§4. -/
theorem rope_dot (e₁ o₁ e₂ o₂ x y : ℝ) :
    (e₁ * Real.cos x - o₁ * Real.sin x) * (e₂ * Real.cos y - o₂ * Real.sin y)
      + (e₁ * Real.sin x + o₁ * Real.cos x) * (e₂ * Real.sin y + o₂ * Real.cos y)
    = (e₁ * e₂ + o₁ * o₂) * Real.cos (x - y) + (e₁ * o₂ - o₁ * e₂) * Real.sin (x - y) := by
  rw [Real.cos_sub, Real.sin_sub]
  ring

/-- Corollary: equal relative distances give equal pair-dot-products, for any content. -/
theorem rope_dot_depends_only_on_diff (e₁ o₁ e₂ o₂ x y x' y' : ℝ) (h : x - y = x' - y') :
    (e₁ * Real.cos x - o₁ * Real.sin x) * (e₂ * Real.cos y - o₂ * Real.sin y)
      + (e₁ * Real.sin x + o₁ * Real.cos x) * (e₂ * Real.sin y + o₂ * Real.cos y)
    = (e₁ * Real.cos x' - o₁ * Real.sin x') * (e₂ * Real.cos y' - o₂ * Real.sin y')
      + (e₁ * Real.sin x' + o₁ * Real.cos x') * (e₂ * Real.sin y' + o₂ * Real.cos y') := by
  rw [rope_dot e₁ o₁ e₂ o₂ x y, rope_dot e₁ o₁ e₂ o₂ x' y', h]

/-- Rotation preserves each pair's norm (cos² + sin² = 1). -/
theorem rope_norm (e o θ : ℝ) :
    (e * Real.cos θ - o * Real.sin θ) ^ 2 + (e * Real.sin θ + o * Real.cos θ) ^ 2
      = e ^ 2 + o ^ 2 := by
  have hexp : (e * Real.cos θ - o * Real.sin θ) ^ 2 + (e * Real.sin θ + o * Real.cos θ) ^ 2
      = (e ^ 2 + o ^ 2) * (Real.cos θ ^ 2 + Real.sin θ ^ 2) := by ring
  rw [hexp, Real.cos_sq_add_sin_sq, mul_one]

/-! ## C. Causal truncation: masked sums do not depend on canvas length beyond the query -/

/-- If weights vanish for j > i (causal mask), the weighted sum over any canvas
    length N > i equals the sum truncated at i+1. Algebraic core of the
    padded-48 ≡ truncated-canvas exactness claim (doc126 §2/§3). -/
theorem masked_sum_truncation (w v : ℕ → ℚ) (i N : ℕ) (hN : i < N) :
    (∑ j ∈ Finset.range N, (if j ≤ i then w j * v j else 0))
      = ∑ j ∈ Finset.range (i + 1), (if j ≤ i then w j * v j else 0) := by
  refine (Finset.sum_subset (Finset.range_subset.mpr (by omega : i + 1 ≤ N)) ?_).symm
  intro j _hjN hjnot
  simp only [Finset.mem_range, not_lt] at hjnot
  exact if_neg (by omega)

/-- Softmax-normalizer specialization (values ≡ 1): the denominator of a causally
    masked softmax is likewise canvas-length invariant beyond the query position. -/
theorem masked_weight_truncation (w : ℕ → ℚ) (i N : ℕ) (hN : i < N) :
    (∑ j ∈ Finset.range N, (if j ≤ i then w j else 0))
      = ∑ j ∈ Finset.range (i + 1), (if j ≤ i then w j else 0) := by
  simpa using masked_sum_truncation w (fun _ => 1) i N hN

/-! ## D. RoPE full-score form and causal-operator composition (added after R60 judge review) -/

/-- Full head score: sum over rotary pairs of `rope_dot`, with angles specialized to
    query position m and key position n at per-pair frequencies θᵢ. The sum depends
    on positions only through ((m : ℝ) − n) — the specialization + summation steps
    both R60 judges flagged as missing from the per-pair identity. -/
theorem rope_score (ι : Type*) [Fintype ι] (e₁ o₁ e₂ o₂ θ : ι → ℝ) (m n : ℕ) :
    (∑ i, ((e₁ i * Real.cos ((m : ℝ) * θ i) - o₁ i * Real.sin ((m : ℝ) * θ i))
        * (e₂ i * Real.cos ((n : ℝ) * θ i) - o₂ i * Real.sin ((n : ℝ) * θ i))
      + (e₁ i * Real.sin ((m : ℝ) * θ i) + o₁ i * Real.cos ((m : ℝ) * θ i))
        * (e₂ i * Real.sin ((n : ℝ) * θ i) + o₂ i * Real.cos ((n : ℝ) * θ i))))
    = ∑ i, ((e₁ i * e₂ i + o₁ i * o₂ i) * Real.cos (((m : ℝ) - (n : ℝ)) * θ i)
      + (e₁ i * o₂ i - o₁ i * e₂ i) * Real.sin (((m : ℝ) - (n : ℝ)) * θ i)) := by
  apply Finset.sum_congr rfl
  intro i _
  rw [rope_dot (e₁ i) (o₁ i) (e₂ i) (o₂ i) ((m : ℝ) * θ i) ((n : ℝ) * θ i)]
  have hdiff : (m : ℝ) * θ i - (n : ℝ) * θ i = ((m : ℝ) - (n : ℝ)) * θ i := by ring
  rw [hdiff]

/-- Causality predicate for a sequence operator: output at i depends only on inputs ≤ i. -/
def Causal (F : (ℕ → ℚ) → ℕ → ℚ) : Prop :=
  ∀ x y i, (∀ j, j ≤ i → x j = y j) → F x i = F y i

/-- Composition of causal operators is causal — the induction step skeleton for
    layer-by-layer truncation invariance (attention instance: C1/C2 above;
    per-position RMSNorm/MLP locality is by code inspection of hr097). -/
theorem causal_comp (F G : (ℕ → ℚ) → ℕ → ℚ) (hF : Causal F) (hG : Causal G)
    (x y : ℕ → ℚ) (i : ℕ) (h : ∀ j, j ≤ i → x j = y j) :
    F (fun k => G x k) i = F (fun k => G y k) i := by
  apply hF
  intro j hj
  exact hG x y j (fun m hm => h m (le_trans hm hj))

/-- A causal operator's output at i is unchanged by truncating/zeroing inputs after i. -/
theorem causal_trunc (F : (ℕ → ℚ) → ℕ → ℚ) (hF : Causal F) (x : ℕ → ℚ) (i : ℕ) :
    F x i = F (fun j => if j ≤ i then x j else 0) i := by
  apply hF
  intro j hj
  simp [hj]

end Audit
