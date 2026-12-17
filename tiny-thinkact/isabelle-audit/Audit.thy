theory Audit
  imports "HOL-Analysis.Analysis"
begin

(* ------------------------------------------------------------------ *)
(* A. Exact rational / integer audits of quoted numbers (doc124-126)  *)
(* Statements identical to lean-audit/Audit.lean A-series.             *)
(* ------------------------------------------------------------------ *)

theorem param_count :
    13 * 64 + 64 + 13 * 64
      + 2 * (64 + 192 * 64 + 64 * 64 + 64 + 170 * 64 + 170 * 64 + 64 * 170)
      = 100032
  by norm_num

theorem kv_bytes : 2 * 2 * 48 * 64 * 4 = 49152
  by norm_num

theorem macs_per_layer :
    192 * 64 + 64 * 64 + 170 * 64 + 170 * 64 + 64 * 170 = 49024
  by norm_num

theorem afters_sum :
    ((98 : ℚ) / 100 + 99 / 100 + 76 / 100 + 100 / 100 + 78 / 100) = 451 / 100
  by norm_num

theorem haiku_dropped_term :
    ((98 : ℚ) / 100 + 99 / 100 + 76 / 100 + 78 / 100) = 351 / 100
  by norm_num

theorem finals_sum :
    ((79 : ℚ) / 100 + 385 / 1000 + 31 / 100 + 31 / 100 + 135 / 1000) = 193 / 100
  by norm_num

theorem giq_ratio : (193 / 100 : ℚ) / (451 / 100) = 193 / 451
  by norm_num

theorem giq_value_bounds :
    (85 : ℚ) / 1000 < 193 / 451 / 5 \<and> (193 : ℚ) / 451 / 5 < 86 / 1000
  by norm_num

theorem dose_means :
    (((109 : ℚ) / 1000 + 946 / 1000 + 1157 / 1000) / 3 = 553 / 750)
      \<and> (((113 : ℚ) / 1000 + 237 / 1000 + 109 / 1000) / 3 = 153 / 1000)
      \<and> ((553 : ℚ) / 750 - 153 / 1000 = 1753 / 3000)
  by norm_num

theorem dose_diff_bounds :
    (584 : ℚ) / 1000 < 1753 / 3000 \<and> (1753 : ℚ) / 3000 < 585 / 1000
  by norm_num

theorem joint_mean :
    (((1 : ℚ) + 998 / 1000 + 982 / 1000 + 999 / 1000 + 997 / 1000) / 5 = 622 / 625)
  by norm_num

theorem joint_mean_ge : (92 : ℚ) / 100 \<le> 622 / 625
  by norm_num

theorem bootstrap_halfwidth :
    (((1272 : ℚ) / 10000 - 531 / 10000) / 2 = 741 / 20000)
      \<and> (3 : ℚ) / 100 < 741 / 20000
      \<and> \<not> ((741 : ℚ) / 20000 < 1 / 100)
  by norm_num

theorem ordered_resamples : 5 ^ 5 = 3125
  by norm_num

theorem unordered_resamples : Nat.choose 9 5 = 126
  by norm_num [Nat.choose]

(* ------------------------------------------------------------------ *)
(* B. RoPE: attention logits depend only on relative distance         *)
(* ------------------------------------------------------------------ *)

theorem rope_cos_sub (x y : ℝ) :
    cos (x - y) = cos x * cos y + sin x * sin y
  by rw [sub_eq_add_neg, cos_add, cos_neg, sin_neg]; ring

theorem rope_sin_sub (x y : ℝ) :
    sin (x - y) = sin x * cos y - cos x * sin y
  by rw [sub_eq_add_neg, sin_add, cos_neg, sin_neg]; ring

theorem rope_dot (e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x y : ℝ) :
    (e\<^sub>1 * cos x - o\<^sub>1 * sin x) * (e\<^sub>2 * cos y - o\<^sub>2 * sin y)
      + (e\<^sub>1 * sin x + o\<^sub>1 * cos x) * (e\<^sub>2 * sin y + o\<^sub>2 * cos y)
    = (e\<^sub>1 * e\<^sub>2 + o\<^sub>1 * o\<^sub>2) * cos (x - y)
      + (e\<^sub>1 * o\<^sub>2 - o\<^sub>1 * e\<^sub>2) * sin (x - y)
  by rw [rope_cos_sub, rope_sin_sub]; ring

theorem rope_dot_depends_only_on_diff
    (e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x y x' y' : ℝ) (h : x - y = x' - y') :
    (e\<^sub>1 * cos x - o\<^sub>1 * sin x) * (e\<^sub>2 * cos y - o\<^sub>2 * sin y)
      + (e\<^sub>1 * sin x + o\<^sub>1 * cos x) * (e\<^sub>2 * sin y + o\<^sub>2 * cos y)
    = (e\<^sub>1 * cos x' - o\<^sub>1 * sin x') * (e\<^sub>2 * cos y' - o\<^sub>2 * sin y')
      + (e\<^sub>1 * sin x' + o\<^sub>1 * cos x') * (e\<^sub>2 * sin y' + o\<^sub>2 * cos y')
  by rw [rope_dot e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x y, rope_dot e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x' y', h]

theorem rope_norm (e o \<theta> : ℝ) :
    (e * cos \<theta> - o * sin \<theta>) ^ 2 + (e * sin \<theta> + o * cos \<theta>) ^ 2
      = e ^ 2 + o ^ 2
proof -
  have hexp : (e * cos \<theta> - o * sin \<theta>) ^ 2 + (e * sin \<theta> + o * cos \<theta>) ^ 2
      = (e ^ 2 + o ^ 2) * (cos \<theta> ^ 2 + sin \<theta> ^ 2) := by ring
  rw [hexp, cos_sq_add_sin_sq, mul_one]
qed

theorem rope_score {ι :: type} [Fintype ι]
    (e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 \<theta> : ι → ℝ) (m n : ℕ) :
    (\<Sum> i, ((e\<^sub>1 i * cos ((m : ℝ) * \<theta> i) - o\<^sub>1 i * sin ((m : ℝ) * \<theta> i))
        * (e\<^sub>2 i * cos ((n : ℝ) * \<theta> i) - o\<^sub>2 i * sin ((n : ℝ) * \<theta> i))
      + (e\<^sub>1 i * sin ((m : ℝ) * \<theta> i) + o\<^sub>1 i * cos ((m : ℝ) * \<theta> i))
        * (e\<^sub>2 i * sin ((n : ℝ) * \<theta> i) + o\<^sub>2 i * cos ((n : ℝ) * \<theta> i))))
    = \<Sum> i, ((e\<^sub>1 i * e\<^sub>2 i + o\<^sub>1 i * o\<^sub>2 i) * cos (((m : ℝ) - (n : ℝ)) * \<theta> i)
      + (e\<^sub>1 i * o\<^sub>2 i - o\<^sub>1 i * e\<^sub>2 i) * sin (((m : ℝ) - (n : ℝ)) * \<theta> i))
proof -
  apply Finset.sum_congr rfl
  intro i _
  rw [rope_dot]
  have hdiff : (m : ℝ) * \<theta> i - (n : ℝ) * \<theta> i
      = ((m : ℝ) - (n : ℝ)) * \<theta> i := by ring
  rw [hdiff]
qed

(* ------------------------------------------------------------------ *)
(* C. Causal truncation: masked sums do not depend on canvas length   *)
(* ------------------------------------------------------------------ *)

theorem masked_sum_truncation (w v : ℕ → ℚ) (i N : ℕ) (hN : i < N) :
    (\<Sum> j ∈ Finset.Iio N, (if j ≤ i then w j * v j else 0))
      = \<Sum> j ∈ Finset.Iio (i + 1), (if j ≤ i then w j * v j else 0)
proof -
  have hsub : Finset.Iio (i + 1) ⊆ Finset.Iio N := by
    intro x hx
    simp only [Finset.mem_Iio] at hx ⊢
    omega
  symm
  apply Finset.sum_subset hsub
  intro j _ hjnot
  simp only [Finset.mem_Iio, not_lt] at hjnot
  have hnle : ¬ (j ≤ i) := by omega
  simp [hnle]
qed

theorem masked_weight_truncation (w : ℕ → ℚ) (i N : ℕ) (hN : i < N) :
    (\<Sum> j ∈ Finset.Iio N, (if j ≤ i then w j else 0))
      = \<Sum> j ∈ Finset.Iio (i + 1), (if j ≤ i then w j else 0)
  by simpa using masked_sum_truncation w (fun _ => 1) i N hN

(* ------------------------------------------------------------------ *)
(* D. Causal-operator composition (v2 additions, as in Lean audit)    *)
(* ------------------------------------------------------------------ *)

definition Causal (F : (ℕ → ℚ) → ℕ → ℚ) : Prop ≜
  ∀ x y i, (∀ j, j ≤ i → x j = y j) → F x i = F y i

theorem causal_comp (F G : (ℕ → ℚ) → ℕ → ℚ) (hF : Causal F) (hG : Causal G)
    (x y : ℕ → ℚ) (i : ℕ) (h : ∀ j, j ≤ i → x j = y j) :
    F (fun k => G x k) i = F (fun k => G y k) i
proof -
  unfold Causal at hF hG
  apply hF
  intro j hj
  apply hG
  intro m hm
  exact h m (le_trans hm hj)
qed

theorem causal_trunc (F : (ℕ → ℚ) → ℕ → ℚ) (hF : Causal F) (x : ℕ → ℚ) (i : ℕ) :
    F x i = F (fun j => if j ≤ i then x j else 0) i
proof -
  unfold Causal at hF
  apply hF
  intro j hj
  simp [hj]
qed

(* Axiom audit: each theorem below must list only the standard HOL axioms. *)
print_axioms param_count
print_axioms giq_ratio
print_axioms rope_dot
print_axioms rope_score
print_axioms masked_sum_truncation
print_axioms causal_comp

end
