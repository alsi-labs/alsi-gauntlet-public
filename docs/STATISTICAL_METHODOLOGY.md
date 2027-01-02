# Statistical Methodology & Power Audit (`v4.6.0`)

This document specifies the statistical inference, sample-size power analysis, multiplicity correction, and reporting discipline governing all evaluations published in `alsi-gauntlet-public`. Every figure below is computed directly from the sealed per-episode evaluation logs in `results/fortress_v45/STATISTICAL_RIGOR_AUDIT_v46.json` (`scipy.stats`).

---

## 1. Training-Seed vs. Evaluation-Seed Scope Disclosure

> **Mandatory Disclosure:** All fine-tuned policy checkpoints reported in `Fleet Apex v4` and `APEX v4.5` (both Perturbation-DR reinforcement learning checkpoints and fine-tuned open-weight VLA checkpoints) were trained with **a single training seed (`s2026`) per checkpoint** unless explicitly stated otherwise.
>
> Consequently, all Wilson confidence intervals, Fisher exact tests, and multiplicity-adjusted $p$-values quantify **evaluation-seed sampling uncertainty across unseen out-of-distribution (OOD) test episodes**, **not** variance across independent training runs. Multi-seed training variance ($k \ge 3$ independent training seeds) is planned for future hardware-in-the-loop waves.

---

## 2. A Priori Power Analysis ($n_{\min}$ per Arm, Two-Sided $\alpha = 0.05$, Power $1-\beta = 0.80$)

For binary episode pass rates $p_0$ vs. $p_1 = p_0 + \Delta$, the minimum number of independent OOD evaluation episodes per arm required to achieve $80\%$ statistical power at two-sided $\alpha = 0.05$ (unadjusted single test) is:

| Baseline Rate $p_0$ | Target Shift $\Delta$ | Alternative $p_1$ | Required $n_{\min}$ / arm (80% power) | Power at $n=50$ | Power at $n=200$ | Power at $n=500$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10% | +15 pp | 25% | **100** | 0.506 | 0.977 | 1.000 |
| 10% | +20 pp | 30% | **62** | 0.713 | 0.999 | 1.000 |
| 20% | +15 pp | 35% | **138** | 0.391 | 0.923 | 1.000 |
| 20% | +20 pp | 40% | **82** | 0.594 | 0.993 | 1.000 |
| 50% | +10 pp | 60% | **388** | 0.171 | 0.521 | 0.892 |
| 50% | +15 pp | 65% | **170** | 0.330 | 0.863 | 0.998 |
| 50% | +20 pp | 70% | **93** | 0.538 | 0.985 | 1.000 |
| 80% | +10 pp | 90% | **199** | 0.292 | 0.805 | 0.994 |
| 90% | +5 pp | 95% | **435** | 0.158 | 0.478 | 0.855 |

**Operational Rule (`v4.6.0`):**
- Evaluations at **$n = 50$** carry Wilson 95% half-widths up to $\pm 13.5$ pp and achieve $< 60\%$ power for a $+20$ pp shift from $20\%$ to $40\%$. Therefore, **$n = 50$ comparisons are treated strictly as exploratory / directional benchmarks**, never as statistically powered superiority claims.
- Evaluations at **$n = 500$** contract Wilson 95% half-widths to $\le \pm 4.3$ pp (and $\le \pm 2.9$ pp above $88\%$) and provide $\ge 85\%$ power even for $+5$ pp shifts near $90\%$.

---

## 3. Adequately Powered Comparisons: Simulated Perturbation Stress Test ($n = 500$, Family Size $m = 4$)

Two-sided Fisher exact tests with both **Holm-Bonferroni** (FWER control) and **Benjamini-Hochberg** (FDR control) across all $m = 4$ paired baseline-vs-fine-tuned comparisons on identical fresh seeds `[100001..104000]`:

| Embodiment (1 Training Seed) | Regime ($n=500$/arm) | v4 Baseline (Wilson 95% CI) | v4.5 Perturbation-DR (Wilson 95% CI) | Shift | Raw Fisher $p$ | Holm-Bonferroni $p_{\text{Holm}}$ | BH-FDR $q_{\text{BH}}$ | Achieved Power | Survives $\alpha=0.05$? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unitree G1 (29-DoF)** | Nominal ($n=500$) | 402/500 (80.4%, [76.7, 83.6]) | 476/500 (95.2%, [93.0, 96.8]) | **+14.8 pp** | $3.75 \times 10^{-13}$ | **$1.13 \times 10^{-12}$** | $7.51 \times 10^{-13}$ | 1.000 | **YES** |
| **Unitree G1 (29-DoF)** | Perturbation Stress ($n=500$) | 230/500 (46.0%, [41.7, 50.4]) | 366/500 (73.2%, [69.1, 76.9]) | **+27.2 pp** | $1.87 \times 10^{-18}$ | **$7.49 \times 10^{-18}$** | $7.49 \times 10^{-18}$ | 1.000 | **YES** |
| **Unitree Go2 (12-DoF)** | Nominal ($n=500$) | 493/500 (98.6%, [97.1, 99.3]) | 500/500 (100.0%, [99.2, 100.0]) | **+1.4 pp** | $0.0153$ | **$0.0153$** | $0.0153$ | 0.759 | **YES** |
| **Unitree Go2 (12-DoF)** | Perturbation Stress ($n=500$) | 369/500 (73.8%, [69.8, 77.5]) | 446/500 (89.2%, [86.2, 91.6]) | **+15.4 pp** | $3.75 \times 10^{-10}$ | **$7.51 \times 10^{-10}$** | $5.00 \times 10^{-10}$ | 1.000 | **YES** |

All four $n=500$ evaluation-seed shifts survive both Holm-Bonferroni and Benjamini-Hochberg multiplicity correction at $\alpha = 0.05$.

---

## 4. Exploratory Comparisons: Open-Weight Commercial VLA Benchmark ($n = 50$, Family Size $m = 21$)

Across all $m = 21$ pairwise v4-vs-v4.5 VLA comparisons (7 model-suite pairs $\times$ 3 regimes, $n = 50$ episodes/arm, 1 training seed per checkpoint), **zero comparisons survive Holm-Bonferroni or Benjamini-Hochberg correction at $\alpha = 0.05$**:

| Suite | Model | Regime ($n=50$/arm) | v4 (Wilson 95% CI) | v4.5 Extreme-DR FT (Wilson 95% CI) | Shift | Raw Fisher $p$ | $p_{\text{Holm}}$ ($m=21$) | $q_{\text{BH}}$ ($m=21$) | Power at $n=50$ | Status (`v4.6.0`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `P1B` | GR00T-N1.7-3B | DR Stress | 11/50 (22%, [12.8, 35.2]) | 2/50 (4%, [1.1, 13.5]) | -18.0 pp | 0.0147 | 0.3082 | 0.1303 | 0.793 | Exploratory (NS) |
| `V3_DEX` | XR-1 | Nominal | 30/50 (60%, [46.2, 72.4]) | 17/50 (34%, [22.4, 47.8]) | -26.0 pp | 0.0158 | 0.3155 | 0.1303 | 0.770 | Exploratory (NS) |
| `V3_DEX` | XR-1 | Extreme Visual DR | 11/50 (22%, [12.8, 35.2]) | 23/50 (46%, [33.0, 59.6]) | +24.0 pp | 0.0196 | 0.3716 | 0.1303 | 0.745 | Exploratory (NS) |
| `V3_DEX` | XR-1 | DR Stress | 27/50 (54%, [40.4, 67.0]) | 15/50 (30%, [19.1, 43.8]) | -24.0 pp | 0.0253 | 0.4553 | 0.1303 | 0.708 | Exploratory (NS) |
| `V3_DEX` | GR00T-N1.7-3B | Nominal | 4/50 (8%, [3.2, 18.8]) | 13/50 (26%, [15.9, 39.6]) | +18.0 pp | 0.0310 | 0.5272 | 0.1303 | 0.694 | Exploratory (NS — headline retired) |
| `P1B` | $\pi_{0.5}$ | Extreme Visual DR | 1/50 (2%, [0.4, 10.5]) | 5/50 (10%, [4.3, 21.4]) | +8.0 pp | 0.2044 | 1.0000 | 0.5364 | 0.388 | Exploratory (NS — headline retired) |

### Explicit Retraction of Underpowered `v4.5` Headlines
In `v4.6.0`, ALSI Labs **explicitly retires** all multiplicative headline claims computed from small-sample $n=50$ VLA counts (including "GR00T 3.25x jump 4→13", "$\pi_{0.5}$ 5x jump 1→5", and "XR-1 2.09x jump 11→23" as statistically significant headlines). All raw counts, Wilson 95% confidence intervals, and full $m=21$ adjusted $p$-values remain published transparently in `results/fortress_v45/STATISTICAL_RIGOR_AUDIT_v46.json`.
