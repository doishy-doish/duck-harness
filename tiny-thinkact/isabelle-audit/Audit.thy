theory Audit
  imports "HOL-Analysis.Analysis"
begin

theorem param_count : "(13 :: nat) * 64 + 64 + 13 * 64 + 2 * (64 + 192 * 64 + 64 * 64 + 64 + 170 * 64 + 170 * 64 + 64 * 170) = 100032"
  by simp

theorem kv_bytes : "(2 :: nat) * 2 * 48 * 64 * 4 = 49152"
  by simp

theorem macs_per_layer : "(192 :: nat) * 64 + 64 * 64 + 170 * 64 + 170 * 64 + 64 * 170 = 49024"
  by simp

theorem afters_sum : "((98 :: rat) / 100 + 99 / 100 + 76 / 100 + 100 / 100 + 78 / 100) = 451 / 100"
  by (field_simp; ring)

theorem haiku_dropped_term : "((98 :: rat) / 100 + 99 / 100 + 76 / 100 + 78 / 100) = 351 / 100"
  by (field_simp; ring)

theorem finals_sum : "((79 :: rat) / 100 + 385 / 1000 + 31 / 100 + 31 / 100 + 135 / 1000) = 193 / 100"
  by (field_simp; ring)

theorem giq_ratio : "((193 :: rat) / 100) / (451 / 100) = 193 / 451"
  by (field_simp; ring)

theorem giq_value_bounds : "(85 :: rat) / 1000 < 193 / 451 / 5 \<and> (193 :: rat) / 451 / 5 < 86 / 1000"
  by (rule conjI; linarith)

theorem dose_means : "(((109 :: rat) / 1000 + 946 / 1000 + 1157 / 1000) / 3 = 553 / 750) \<and> (((113 :: rat) / 1000 + 237 / 1000 + 109 / 1000) / 3 = 153 / 1000) \<and> ((553 :: rat) / 750 - 153 / 1000 = 1753 / 3000)"
  by (repeat (rule conjI); field_simp; ring)

theorem dose_diff_bounds : "(584 :: rat) / 1000 < 1753 / 3000 \<and> (1753 :: rat) / 3000 < 585 / 1000"
  by (rule conjI; linarith)

theorem joint_mean : "(((1 :: rat) + 998 / 1000 + 982 / 1000 + 999 / 1000 + 997 / 1000) / 5 = 622 / 625)"
  by (field_simp; ring)

theorem joint_mean_ge : "(92 :: rat) / 100 \<le> 622 / 625"
  by linarith

theorem bootstrap_halfwidth : "(((1272 :: rat) / 10000 - 531 / 10000) / 2 = 741 / 20000) \<and> (3 :: rat) / 100 < 741 / 20000 \<and> \<not> ((741 :: rat) / 20000 < 1 / 100)"
  by (repeat (rule conjI); linarith)

theorem ordered_resamples : "((5 :: nat) ^ 5 = 3125)"
  by simp

theorem unordered_resamples : "Nat.choose 9 5 = 126"
  by simp [Nat.choose]

theorem rope_cos_sub (x y : ℝ) : "cos (x - y) = cos x * cos y + sin x * sin y"
  by rw [sub_eq_add_neg, cos_add, cos_neg, sin_neg]; ring

theorem rope_sin_sub (x y : ℝ) : "sin (x - y) = sin x * cos y - cos x * sin y"
  by rw [sub_eq_add_neg, sin_add, cos_neg, sin_neg]; ring

theorem rope_dot (e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x y : ℝ) : "(e\<^sub>1 * cos x - o\<^sub>1 * sin x) * (e\<^sub>2 * cos y - o\<^sub>2 * sin y) + (e\<^sub>1 * sin x + o\<^sub>1 * cos x) * (e\<^sub>2 * sin y + o\<^sub>2 * cos y) = (e\<^sub>1 * e\<^sub>2 + o\<^sub>1 * o\<^sub>2) * cos (x - y) + (e\<^sub>1 * o\<^sub>2 - o\<^sub>1 * e\<^sub>2) * sin (x - y)"
  by rw [rope_cos_sub, rope_sin_sub]; ring

theorem rope_dot_depends_only_on_diff (e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x y x' y' : ℝ) (h : "x - y = x' - y'") : "(e\<^sub>1 * cos x - o\<^sub>1 * sin x) * (e\<^sub>2 * cos y - o\<^sub>2 * sin y) + (e\<^sub>1 * sin x + o\<^sub>1 * cos x) * (e\<^sub>2 * sin y + o\<^sub>2 * cos y) = (e\<^sub>1 * cos x' - o\<^sub>1 * sin x') * (e\<^sub>2 * cos y' - o\<^sub>2 * sin y') + (e\<^sub>1 * sin x' + o\<^sub>1 * cos x') * (e\<^sub>2 * sin y' + o\<^sub>2 * cos y')"
  by rw [rope_dot e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x y, rope_dot e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 x' y', h]

theorem rope_norm (e o \<theta> : ℝ) : "(e * cos \<theta> - o * sin \<theta>) ^ 2 + (e * sin \<theta> + o * cos \<theta>) ^ 2 = e ^ 2 + o ^ 2"
proof -
  have hexp : "(e * cos \<theta> - o * sin \<theta>) ^ 2 + (e * sin \<theta> + o * cos \<theta>) ^ 2 = (e ^ 2 + o ^ 2) * (cos \<theta> ^ 2 + sin \<theta> ^ 2)" := by ring
  rw [hexp, cos_sq_add_sin_sq, mul_one]
qed

theorem rope_score {t :: type} [Fintype t] (e\<^sub>1 o\<^sub>1 e\<^sub>2 o\<^sub>2 \<theta> : t → ℝ) (m n : ℕ) : "(\<Sum> i, ((e\<^sub>1 i * cos ((m : ℝ) * \<theta> i) - o\<^sub>1 i * sin ((m : ℝ) * \<theta> i)) * (e\<^sub>2 i * cos ((n : ℝ) * \<theta> i) - o\<^sub>2 i * sin ((n : ℝ) * \<theta> i)) + (e\<^sub>1 i * sin ((m : ℝ) * \<theta> i) + o\<^sub>1 i * cos ((m : ℝ) * \<theta> i)) * (e\<^sub>2 i * sin ((n : ℝ) * \<theta> i) + o\<^sub>2 i * cos ((n : ℝ) * \<theta> i)))) = \<Sum> i, ((e\<^sub>1 i * e\<^sub>2 i + o\<^sub>1 i * o\<^sub>2 i) * cos (((m : ℝ) - (n : ℝ)) * \<theta> i) + (e\<^sub>1 i * o\<^sub>2 i - o\<^sub>1 i * e\<^sub>2 i) * sin (((m : ℝ) - (n : ℝ)) * \<theta> i))"
proof -
  apply Finset.sum_congr rfl
  intro i _
  rw [rope_dot]
  have hdiff : "(m : ℝ) * \<theta> i - (n : ℝ) * \<theta> i = ((m : ℝ) - (n : ℝ)) * \<theta> i" := by ring
  rw [hdiff]
qed

theorem masked_sum_truncation (w v : ℕ → rat) (i N : ℕ) (hN : "i < N") : "(\<Sum> j ∈ Finset.Iio N, (if j ≤ i then w j * v j else 0)) = \<Sum> j ∈ Finset.Iio (i + 1), (if j ≤ i then w j * v j else 0)"
proof -
  have hsub : "Finset.Iio (i + 1) ⊆ Finset.Iio N" := by
    intro x hx
    simp only [Finset.mem_Iio] at hx ⊢
    omega
  symm
  apply Finset.sum_subset hsub
  intro j _ hjnot
  simp only [Finset.mem_Iio, not_lt] at hjnot
  have hnle : "¬ (j ≤ i)" := by omega
  simp [hnle]
qed

theorem masked_weight_truncation (w : ℕ → rat) (i N : ℕ) (hN : "i < N") : "(\<Sum> j ∈ Finset.Iio N, (if j ≤ i then w j else 0)) = \<Sum> j ∈ Finset.Iio (i + 1), (if j ≤ i then w j else 0)"
  by simpa using masked_sum_truncation w (fun _ => 1) i N hN

definition Causal (F : (ℕ → rat) → ℕ → rat) : Prop ≜ "∀ x y i, (∀ j, j ≤ i → x j = y j) → F x i = F y i"

theorem causal_comp (F G : (ℕ → rat) → ℕ → rat) (hF : "Causal F") (hG : "Causal G") (x y : ℕ → rat) (i : ℕ) (h : "∀ j, j ≤ i → x j = y j") : "F (fun k => G x k) i = F (fun k => G y k) i"
proof -
  unfold Causal at hF hG
  apply hF
  intro j hj
  apply hG
  intro m hm
  exact h m (le_trans hm hj)
qed

theorem causal_trunc (F : (ℕ → rat) → ℕ → rat) (hF : "Causal F") (x : ℕ → rat) (i : ℕ) : "F x i = F (fun j => if j ≤ i then x j else 0) i"
proof -
  unfold Causal at hF
  apply hF
  intro j hj
  simp [hj]
qed

print_axioms param_count
print_axioms giq_ratio
print_axioms rope_dot
print_axioms rope_score
print_axioms masked_sum_truncation
print_axioms causal_comp

end
