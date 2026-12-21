# Structured SSMs, learned Bayesian filters, and how they relate: a basis for a fast BeliefMem with Bayesian semantics

How to read the source tags:
- **[opened]** means the method/experiment sections (or the abstract page where stated) were read this session through arXiv HTML/abs pages or the PDF.
- **[not opened; prior knowledge]** means the claim comes from my prior knowledge of the paper and was not re-verified this session. Check these before quoting numbers.
- Text under **Inferences** is my own reasoning, not a claim made by any source.

---

## Q1. How S4 / S5 / Mamba / Mamba-2 compute: recurrence, ZOH with variable Δ, irregular Δt in S5, parallel scan, and cost vs GRU/LSTM/Transformer

### Takeaway
All of these models compute a **linear** recurrence in the hidden state, h_t = Ā_t h_{t−1} + B̄_t x_t. The parameters may depend on the input but never on the state. That restriction is the only reason they parallelise. The update is a composition of affine maps, so it is associative and a parallel prefix scan gives O(T) work and O(log T) span. The online cost stays O(1) per step. Mamba-2/SSD also restricts A_t to a scalar times the identity, which turns the scan into chunked matmuls on tensor cores.

### Cited Findings
**S5** (Smith, Warrington, Linderman, ICLR 2023), [arXiv 2208.04933](https://arxiv.org/abs/2208.04933) [opened, HTML method + experiments]
- Continuous system: dx/dt = Ax + Bu, y = Cx + Du. A is diagonalised as A = VΛV⁻¹, which gives B̃ = V⁻¹B and C̃ = CV.
- ZOH discretisation (Eq. 6): Λ̄ = e^{ΛΔ}, B̄ = Λ⁻¹(Λ̄ − I)B̃, C̄ = C̃, D̄ = D. The paper also names Euler and bilinear as options. log Δ is initialised uniformly in [log 0.001, log 0.1).
- **Irregular sampling**: S5 handles it by "supplying a different Δt value to the discretization at each step", so each step has its own Ā_k. Only Λ̄ and B̄ depend on Δt; Λ, B̃, C̃ and D are fixed learned parameters. S4's convolution mode cannot do this because it needs a time-invariant system and a regular grid.
- **Scan operator** (Appendix A): the elements are pairs (Ā_k, B̄_k u_k), combined as (A_i, b_i) • (A_j, b_j) = (A_j A_i, A_j b_i + b_j). With diagonal Ā, the span is O(P log L), the space is O(PL) and the total work is O(PL), so the scan is work-efficient. With a dense P×P A, the span is O(P³ log L).
- **Cost**: offline, S5 costs O(H²L + HL) and S4 costs O(H²L + HL log L) because of its FFT. Online, S5 costs O(PH + P) per step and S4 costs O(H² + HN). Training on Path-X is 1.9× to 4.7× faster than S4D.
- **Irregular pendulum regression** (setup from Schirmer et al. 2022: 50 noisy 24×24 frames sampled irregularly; MSE ×10⁻³; relative speed in brackets):

  | Model | MSE ×10⁻³ | Relative speed |
  |---|---|---|
  | mTAND | 65.64 | 12.2× |
  | RKN | 8.43 | 1.9× |
  | RKN-Δt | 5.09 | 1.9× |
  | ODE-RNN | 7.26 | 1× |
  | CRU | 4.63; 3.94 in the S5 authors' rerun | 1× |
  | **S5** | **3.41 ± 0.27** | **86×** |

  The table has no GRU row.

**Mamba-2 / SSD** (Dao & Gu, ICML 2024), [arXiv 2405.21060](https://arxiv.org/abs/2405.21060) [opened, first ~100k characters; the Section 6 cost analysis was truncated]
- Recurrence: h_t = A_t h_{t−1} + B_t x_t, y_t = C_tᵀ h_t. A_t is a **scalar × identity**, whereas Mamba-1 uses a diagonal A. The head dimension is P = 64 to 128, against P = 1 in Mamba-1.
- The sequence map is a semiseparable matrix with M_ji = C_jᵀ A_j⋯A_{i+1} B_i. Its dual form is (L ∘ QKᵀ)V, where L is a 1-semiseparable mask built from cumulative products of scalars a_i ∈ [0, 1]. In other words, it is masked linear attention.
- The chunked algorithm combines the quadratic form inside chunks with the linear recurrence between chunks, so it runs on matmul units. It is 2–8× faster than Mamba-1's selective scan. It crosses FlashAttention-2 at around 2K tokens and is about 6× faster at 16K. It allows a state about 8× larger than Mamba-1's with little slowdown.
- The paper keeps Mamba-1's parameterisation and discretisation and works with the discrete (A, B) directly.
- The authors say the scalar-A restriction slightly reduces expressivity.

**Mamba-1** (Gu & Dao, 2023), [arXiv 2312.00752](https://arxiv.org/abs/2312.00752) [not opened; prior knowledge]
- **Selectivity**: Δ_t = softplus(Linear(x_t) + bias), and B_t and C_t are linear in x_t. A is diagonal, real and negative.
- Ā = exp(ΔA) uses ZOH. B̄ is in practice simplified to ΔB.
- **Theorem 1**: with N = 1, A = −1, B = 1, the selective SSM reduces to the gated recurrence h_t = (1 − g_t)h_{t−1} + g_t x_t with g_t = σ(Linear(x_t)). A large Δ resets the state onto the current input; a small Δ keeps the state and ignores the input.
- **Hardware-aware scan**: parameters are loaded into SRAM, discretisation and scan happen in SRAM, and only outputs are written to HBM. Intermediate states are recomputed in the backward pass.
- The paper reports about 5× higher inference throughput than a Transformer of similar size.

**S4** (Gu, Goel, Ré, ICLR 2022), [arXiv 2111.00396](https://arxiv.org/abs/2111.00396) [not opened; prior knowledge]
- A is HiPPO in NPLR/DPLR form with bilinear discretisation.
- It is LTI, so training uses an FFT convolution with an SSM kernel computed through a Cauchy kernel. Inference runs as a recurrence.
- It cannot be input-selective or use a variable Δt in convolution mode. S5 confirms this second point.

### Inferences
- **The key constraint is that parameters may depend on the input but not on the state.** Mamba's Δ_t, B_t and C_t are functions of x_t, which is the per-step input, so the recurrence is linear time-varying and scan-able. BeliefMem's GRU produces IMM parameters from its own recurrent hidden state, which makes the whole filter a nonlinear recurrence that has to run sequentially. That is the structural reason BeliefMem cannot train like Mamba.
- **S5's variable Δt carries over directly to tracking with dropped or irregular frames.** For a constant-velocity block, F(Δt) and Q(Δt) are closed-form in Δt. That is the same ZOH idea S5 uses with Λ̄_k = e^{ΛΔ_k}, applied to a physically meaningful A.
- **Cost vs GRU/LSTM.** A GRU step is a dense H×H matvec, about 3 × 2H² FLOPs, and a GRU cannot be parallelised over time without DEER/ELK-style methods (see Q2). A diagonal SSM step costs O(P) for the recurrence plus O(PH) for the projections.
- **Wall-clock implication.** For short sequences, such as nuScenes tracks of at most about 40 keyframes (20 s at 2 Hz; [nuScenes, arXiv 1903.11027](https://arxiv.org/abs/1903.11027) [not opened; prior knowledge]), the O(log T) span matters less than batching across tracks. Wall-clock speed is then dominated by kernel fusion and memory traffic, which is the point of Mamba's SRAM-resident scan, not by asymptotics.

### Gaps
- Mamba-2's exact FLOP and memory formulas (Section 6.3) were not read because the page was truncated.
- Mamba-1 numbers are from prior knowledge, not re-read.
- I did not verify Mamba-3 (2025/26; reportedly trapezoidal discretisation, complex states and MIMO) and do not report its details.
- I found no head-to-head CPU per-step latency comparison of a cuDNN GRU against a Mamba step at small hidden sizes in the sources I opened.

---

## Q2. Papers that explicitly connect SSMs / linear attention to Kalman filtering / Bayesian inference

### Takeaway
The exact Kalman filter **is** parallelisable. The covariance (Riccati) recursion is a linear-fractional (Möbius) map, so it composes by matrix multiplication, and the full filter/smoother has an associative operator (Särkkä & García-Fernández). Three papers make this practical:
- **KalMamba** (2024) puts a Kalman filter/smoother on top of Mamba-produced linear-Gaussian parameters.
- **Kalman Linear Attention, KLA** (2026) runs a diagonal Kalman filter in information form as a 2×2 Möbius scan inside an LM layer and beats Mamba and Gated DeltaNet on several synthetic tasks.
- **ELK** (2024) uses a parallel Kalman smoother to parallelise *nonlinear* RNN evaluation.

Deterministic SSMs such as S4 and Mamba carry no posterior uncertainty. Ghojogh et al. (2026) state this explicitly.

### Cited Findings
**Temporal parallelisation of Bayesian smoothers** (Särkkä & García-Fernández; IEEE TAC 2021), [arXiv 1905.13002](https://arxiv.org/abs/1905.13002)
- [opened, abstract only] The paper poses general Bayesian filtering and smoothing as all-prefix-sums operations and gives the linear-Gaussian elements and operators. This reduces the time complexity to logarithmic.
- [not opened; prior knowledge] Each filter element is a_k = (A_k, b_k, C_k, η_k, J_k). The combination involves (I + C_i J_j)⁻¹, so it needs a d×d solve per combine. Extensions exist to iterated EKF/sigma-point smoothers ([Yaghoobi et al., arXiv 2102.00514](https://arxiv.org/abs/2102.00514)) and to HMMs (Q4).

**KalMamba** (Becker, Freymuth, Neumann; ICML 2024 workshop/poster listing), [arXiv 2406.15131](https://arxiv.org/abs/2406.15131) [opened, HTML]
- Mamba processes the encoded observation/action sequence into m_t. A small network maps (m_t, a_t) to the latent LGSSM's A_t, b_t and Σ_t^dyn. These are diagonal, with eigenvalues of A constrained to [0.4, 0.99].
- The observation model is q(w_t|z_t) = N(w_t | z_t, Σ_t^w), with w_t and a diagonal Σ_t^w from the encoder.
- Filtering and smoothing use the Särkkä–García-Fernández parallel scan, and the diagonal structure makes the operations elementwise.
- Training uses an ELBO with smoothed beliefs, plus a Mahalanobis regulariser that pulls m_t towards the filtered mean.
- Runtime scales "near-logarithmically" with sequence length on an H100, against linear scaling for RSSM and VRKN. VRKN at length 256 hit a 24 h limit after about 650k steps.
- RL results: slightly worse than the baselines on image-based DMC; clearly better than RSSM on noisy state-based tasks and nearly as good as VRKN; it improves with sequence length up to 256.
- Stated limitations: small-scale experiments; no comparison with non-smoothing baselines such as R2I.

**Kalman Linear Attention (KLA)** (Shaj, Barker, Scannell, Szecsenyi, Crowley, Storkey; Edinburgh, Feb 2026), [arXiv 2602.10743](https://arxiv.org/abs/2602.10743), code at github.com/vaisakh-shaj/kalman-linear-attention [opened, HTML ~200k characters]
- **Model**: an OU-discretised prior z_t | z_{t−1} ~ N(ā_t ⊙ z_{t−1}, p̄_t), with ā_t = e^{−aΔt} and p̄_t = (p²/2a)(1 − e^{−2aΔt}).
- Token evidence is v_t | z_t ~ N(k_t ⊙ z_t, (Λ^v_t)⁻¹), and the readout is y_t = q_t ⊙ μ_t.
- a and p are **time-invariant**, unlike Mamba's token-dependent a_t. k_t, q_t, v_t and Λ^v_t come from the input.
- **Information form**: η_t = λ_t ⊙ μ_t.
  - Precision update (Theorem 1): λ_t = (α_t λ_{t−1} + β_t)/(γ_t λ_{t−1} + δ_t), a Möbius map. It composes by **2×2 matrix multiplication** of M_t = [[1 + p̄_t φ_t, ā_t² φ_t], [p̄_t, ā_t²]], with φ_t = k_t² Λ^v_t.
  - Mean update (Theorem 2): η_t = f_t η_{t−1} + k_t Λ^v_t v_t, with a **history-dependent forget gate** f_t = ā_t/(ā_t² + p̄_t λ_{t−1}).
  - Both are O(T) work and O(log T) depth, and this avoids the 5-tuple lifting of Särkkä & García-Fernández.
- State expansion N = 16 per channel. A custom CUDA Möbius-scan kernel is reported as about 350× faster than the recurrent Kalman update at T = 2048 (the recurrent version runs out of memory at 4096).
- **Stability**: process noise caps the precision; without it, precision "accumulates unbounded". Gradient clipping is set to 3.0.
- **Results**:
  - MAD compression: KLA 85.03, against Mamba 78.35, Gated DeltaNet 65.53 and GLA 49.45.
  - MAD fuzzy recall: 45.70, against 30.83, 37.04 and 18.22.
  - MAD selective copy: 90.67, against 80.60, 90.30 and 82.41.
  - MQAR: above 95% accuracy at dimension 256.
  - **A5 state tracking** is solved with 1–2 blocks, whereas linear SSMs and attention need depth that grows with length. KLA is the only parallel-trainable model in their comparison that does this.
  - Zero-shot average over 8 tasks: KLA 37.68 (45M) and 42.78 (180M), against Mamba 37.08 and 42.30, and GPT 34.78 and 42.20.
- **Limitations**: shallow and small-scale experiments; weaker LAMBADA scores and standalone long-context retrieval; "deliberately minimal, time-invariant dynamics". The authors do **not** claim calibrated uncertainty; the posterior variance is used only as a diagnostic plus an MC marginal-likelihood training signal.

**ELK / quasi-DEER** (Gonzalez, Warrington, Smith, Linderman; NeurIPS 2024), [arXiv 2407.19115](https://arxiv.org/abs/2407.19115) [opened, abstract]
- DEER ([Lim et al., arXiv 2309.12252](https://arxiv.org/abs/2309.12252) [not opened]) evaluates a nonlinear RNN by parallel Newton iterations over the whole trajectory, at a cost cubic in state size.
- ELK links Levenberg–Marquardt to **Kalman smoothing**, so each stabilised Newton step is a parallel-scan Kalman smoother. Quasi-DEER uses quasi-Newton approximations; my prior knowledge is that this means a diagonal Jacobian.
- Both are reported faster and lighter in memory than DEER. No numbers were on the abstract page.

**On the Relation of SSMs and HMMs** (Ghojogh, Sepanj, Ghojogh; Jan 2026), [arXiv 2601.13357](https://arxiv.org/abs/2601.13357) [opened]
- This is an expository paper with no theorems and no experiments.
- It states that "NLP SSMs require no probabilistic inference, as latent states are deterministic functions of inputs". They have no PGM and no latent uncertainty.
- It frames the Kalman filter as the continuous-state analogue of the HMM forward pass.
- It does not analyse selectivity.

**Found but not opened**:
- "Attention as an Adaptive Filter", [arXiv 2509.04154](https://arxiv.org/abs/2509.04154): attention as the ML solution for observations of a linear SDE.
- "Dynamical Kernel Attention", [arXiv 2610.24026](https://arxiv.org/abs/2610.24026): builds on KLA and frames attention as robust state estimation.
- Related "SSM as online learner" line [not opened; prior knowledge]:
  - Longhorn, [arXiv 2407.14207](https://arxiv.org/abs/2407.14207): SSM updates derived as closed-form solutions of online regression objectives.
  - Gated DeltaNet, [arXiv 2412.06464](https://arxiv.org/abs/2412.06464): S_t = S_{t−1} α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ.
  - Test-time regression, [arXiv 2501.12352](https://arxiv.org/abs/2501.12352): unifies linear attention, SSMs and DeltaNet as online regression, including recursive least squares. RLS is the Kalman filter for a static state.

### Inferences
- **Mamba is a Kalman filter without its variance memory.** The scalar random-walk Kalman filter (x_t = x_{t−1} + w, w ~ N(0, Q_t); y_t = x_t + v, v ~ N(0, R_t)) updates the mean as m_t = (1 − K_t)m_{t−1} + K_t y_t, with K_t = (P_{t−1} + Q_t)/(P_{t−1} + Q_t + R_t). Mamba's Theorem 1 gate has the same form, h_t = (1 − g_t)h_{t−1} + g_t x_t with g_t = 1 − e^{−Δ_t}, except that g_t is predicted from x_t alone. So Mamba amortises the gain and drops the Riccati state P_{t−1}, which is exactly what KLA's "history-dependent forget gate" f_t puts back. This supports a theorem-level claim for BeliefMem: a selective SSM equals a Kalman filter whose gain ignores accumulated evidence. Adding the Riccati recursion back via a Möbius scan keeps O(log T) span and gives a calibrated variance at no asymptotic cost.
- **The Riccati recursion is associative whenever F_t, Q_t, H_t and R_t depend only on inputs, not on the state estimate.** This is the classical Hamiltonian/Möbius form. For a d-dimensional block the element is a 2d×2d matrix; KLA's d = 1 case gives 2×2. For constant-velocity tracking per axis (d = 2, position and velocity), the element is 4×4, which is still tiny.
- **Two-pass training scheme.** (1) Scan the precision/covariance; this pass depends only on the inputs. (2) Scan the mean as a linear time-varying recurrence using the gains from pass 1. This keeps everything as first-order linear or Möbius scans with no d×d inverses inside the combine.
- **ELK is a fallback, not a route to speed.** It can parallelise the *current* nonlinear BeliefMem recursion without redesigning it, but it needs several Newton iterations, each a full scan. For T ≈ 40 that is unlikely to beat a sequential numba loop.

### Gaps
- KLA's throughput against Mamba/GDN per token and its perplexities were not in the text I read; Appendix E.3 was truncated.
- I did not verify the exact Särkkä–García-Fernández operator against the paper; the form above is from memory.
- I found no paper that proves calibration of the posterior variance of a learned selective Kalman layer. KLA explicitly disclaims calibration.

---

## Q3. Learned filters with Bayesian semantics: RKN, CRU, KalmanNet/Split-KalmanNet, DKF/DVBF, differentiable PFs, Kloss et al.

### Takeaway
Structured learned filters consistently beat GRU/LSTM on regression error and especially on NLL in small, noisy, irregular or occluded settings. Examples are RKN/CRU on pendulum, USHCN and Physionet, and Kloss et al.'s differentiable filters on pushing and KITTI. All the classical ones are **sequential**, because their transition depends on the current state estimate (RKN's coefficient network, KalmanNet's GRU-on-innovations) or on resampling (particle filters). S5 then beat CRU at 86× its speed with no Bayesian semantics at all. That is the gap a scan-able Bayesian filter can fill.

### Cited Findings
**RKN** (Becker, Pandya, Gebhardt, Zhao, Taylor, Neumann; ICML 2019), [arXiv 1905.07357](https://arxiv.org/abs/1905.07357)
- [opened, abstract] A high-dimensional, factorised latent state propagated by locally linear dynamics. The factorisation turns Kalman updates into scalar operations and avoids matrix inversions that are "hard to backpropagate, computationally heavy and potentially unstable".
- Training is end-to-end by backpropagation with no variational approximation. The abstract reports more accurate uncertainty than LSTM/GRU with "slightly improved prediction performance", and wins on image imputation.
- [not opened; prior knowledge] The transition is A_t = Σ_k α_k(μ_{t−1}^+) A^(k), with banded basis matrices. The mixture weights come from the **posterior mean**, which makes RKN state-dependent and sequential.

**CRU** (Schirmer, Eltayeb, Lessmann, Rudolph; ICML 2022), [arXiv 2111.11344](https://arxiv.org/abs/2111.11344) [opened, HTML]
- **Model**: a linear SDE dz = Az dt + G dβ with observation y_t ~ N(Hz_t, σ²_obs,t). The encoder outputs y_t and a per-element observation noise σ_obs,t (heteroscedastic).
- **Prediction**: the mean is propagated with exp(A(t − τ)); the covariance uses an analytic noise integral via matrix-fraction decomposition.
- **Update**: a standard Kalman update. The state is M = 2D with H = [I, 0] (observation part plus memory part, as in RKN), and the covariance is block-structured so the gain is elementwise.
- **f-CRU**: A^(k) = E D^(k) Eᵀ with a shared orthogonal eigenbasis, so the matrix exponential becomes elementwise. This costs flexibility.
- **Pendulum interpolation** (MSE ×10⁻³):

  | Model | MSE ×10⁻³ |
  |---|---|
  | CRU | 0.996 |
  | f-CRU | 1.386 |
  | RKN-Δt | 1.903 |
  | GRU-Δt | 2.073 |
  | ODE-RNN | 2.830 |
  | GRU | 5.086 |

- **Pendulum regression** (MSE ×10⁻³):

  | Model | MSE ×10⁻³ |
  |---|---|
  | CRU | 4.626 |
  | RKN-Δt | 5.092 |
  | GRU-Δt | 5.439 |
  | f-CRU | 6.155 |
  | GRU | 9.435 |

- **USHCN and Physionet** (MSE ×10⁻²):
  - USHCN interpolation: CRU 0.016, f-CRU 0.013, RKN-Δt 0.009, GRU 0.184.
  - USHCN extrapolation: CRU 1.273, against GRU 2.071 and GRU-D 1.718.
  - Physionet extrapolation: mTAND is best at 0.340, CRU 0.629, GRU 0.880.
- **Runtime** (s/epoch): USHCN CRU 122 and f-CRU 61; Physionet CRU 114 and GRU-D 5736.
- **Limitations**: locally linear dynamics that rely on the encoder and decoder for expressiveness; f-CRU is less flexible; untuned hyperparameters; batch size 1 removes the batching advantage.

**KalmanNet** (Revach, Shlezinger, Ni, Escoriza, van Sloun, Eldar; IEEE TSP 2022), [arXiv 2107.10043](https://arxiv.org/abs/2107.10043) [not opened; prior knowledge]
- The state-space functions f and h are assumed known, though possibly mismatched. A GRU maps innovation and difference features to the **Kalman gain** directly, and no covariance is propagated.
- It is robust to model mismatch and non-Gaussian noise compared with an EKF. It is sequential because the GRU runs over innovations, and it gives no native uncertainty output.
- Follow-up work extracts error covariance from the learned gain: Klein, Revach, Shlezinger, Eldar, "Uncertainty quantification in deep learning based Kalman filters", [arXiv 2309.03058](https://arxiv.org/abs/2309.03058) [not opened].

**Split-KalmanNet** (Choi, Park, Shlezinger, Eldar, Lee; 2022), [arXiv 2210.09636](https://arxiv.org/abs/2210.09636) [opened, abstract]
- The gain is computed from the measurement Jacobian plus **two RNNs** that learn the prior-state covariance and the innovation covariance separately. This compensates state-model and measurement-model mismatch independently.
- The abstract says it outperforms the EKF and KalmanNet on SLAM under mismatch, but gives no numbers. The abstract does not say whether the covariances are used as output uncertainty.

**Deep Kalman Filters / Structured Inference Networks** [not opened; prior knowledge]
- Krishnan, Shalit, Sontag: [arXiv 1511.05121](https://arxiv.org/abs/1511.05121) and AAAI 2017 [arXiv 1609.09869](https://arxiv.org/abs/1609.09869).
- Nonlinear Gaussian transition and emission networks, trained by ELBO with an RNN inference network. The variational posterior is sequential and there is no closed-form filter.

**DVBF** (Karl, Soelch, Bayer, van der Smagt; ICLR 2017), [arXiv 1605.06432](https://arxiv.org/abs/1605.06432) [not opened; prior knowledge]
- Locally linear transitions A_t = Σ_i α_t^(i) A^(i), with weights from a network on the **sampled latent state**. Process noise is reparameterised so gradients flow through the transition.
- Sequential and sampling-based.

**KVAE** (Fraccaro, Kamronn, Paquet, Winther; NeurIPS 2017), [arXiv 1710.05741](https://arxiv.org/abs/1710.05741) [not opened; prior knowledge]
- A latent LGSSM whose matrices are a mixture of K bases, with weights α_t from an LSTM over past latent samples. Given α, exact Kalman filtering and smoothing is used.
- It is the closest classical precursor of KalMamba. Here the LSTM is sequential; in KalMamba, Mamba replaces it.

**Differentiable particle filters** [not opened; prior knowledge]
- Jonschkowski, Rastogi, Brock (RSS 2018), [arXiv 1805.11122](https://arxiv.org/abs/1805.11122): learned motion and measurement models; no gradient through resampling. Beat LSTM on global localisation.
- Karkus et al., soft resampling, [arXiv 1805.08975](https://arxiv.org/abs/1805.08975).
- Corenflos, Thornton, Deligiannidis, Doucet (ICML 2021), [arXiv 2102.07850](https://arxiv.org/abs/2102.07850): fully differentiable resampling via entropy-regularised optimal transport (Sinkhorn). Costs O(N²) per step and is biased by the regularisation.
- All are sequential through resampling and need many particles.

**Kloss, Martius, Bohg, "How to train your differentiable filter"** (Autonomous Robots 2021), [arXiv 2012.14313](https://arxiv.org/abs/2012.14313) [opened, full PDF text]
- Compares four differentiable filters (dEKF, dUKF, dMCUKF, dPF) against hand-tuned filters and LSTMs.
- The differentiable filters "generally use fewer weights and achieve better results [than LSTMs], especially on complex tasks". The exception is the dPF with a learned likelihood, which did worse than the LSTM on planar pushing.
- End-to-end training of the sensor and process models "provides no advantages over training the models individually". It is, however, **essential for the noise models**.
- **Heteroscedastic** noise (full rather than diagonal covariance) "can significantly improve the tracking accuracy and uncertainty estimates". Heteroscedastic **observation** noise helps NLL much more than heteroscedastic process noise. Predicted observation noise correlates negatively with the number of visible object pixels, which is occlusion handling.
- The dPF with a learned observation likelihood was best on the simulated task because it relaxes the Gaussian assumption: "priors enforced by the algorithm choice can also be harmful".
- Recommends the dEKF as the most stable choice.
- Future work they suggest: a **switching Kalman filter** with a binary contact state, and detection of out-of-distribution inputs, since all filters failed on a high-speed KITTI trajectory.
- Main stated difficulty: training stability and many hyperparameters.

### Inferences
- Across RKN, CRU, Kloss et al. and KalmanNet, the reliable wins of Bayesian structure over GRU are small data, noise, occlusion/irregularity, and NLL rather than point error. This matches BeliefMem's existing advantage on occluded objects.
- BeliefMem's existence estimate only matches GRU. The Kloss finding points to *heteroscedastic, end-to-end-trained observation-side noise* (detection probability and clutter or false-alarm likelihood conditioned on visibility and score) as the main lever, rather than a richer process model.
- **Novelty for the lecturer's critique.** RKN, CRU, DVBF and KalmanNet are all sequential because their parameters are state-conditioned. KalMamba and KLA are scan-able but have no discrete switching and no existence variable, and KLA disclaims calibration. A parallel-scan, input-selective switching-plus-existence Bayesian filter with a calibration analysis would not duplicate any of them, as far as I found.

### Gaps
- Exact RKN numbers against LSTM/GRU, KalmanNet MSE tables, and DPF/OT-PF benchmark numbers were not opened this session.
- I did not open Younis & Sudderth (NeurIPS 2023) on stable differentiable mixture or particle filters with multiple posterior modes, and could not confirm its arXiv ID.

---

## Q4. Discrete latent switching (SLDS, rSLDS, neural switching) with parallel or efficient inference

### Takeaway
Three pieces exist. Pure discrete HMM forward-backward is exactly associative through matrix products: Hassan, Särkkä, García-Fernández. Given a fixed mode sequence, or mode weights, an LGSSM is exactly scan-able. The irSLDS uses a scan for its linear recurrence. What I did **not** find is any work that does parallel-scan inference for the *coupled* switching LDS posterior, which is what IMM approximates. The exact posterior has K^T Gaussian components, and the IMM/GPB collapse step (moment matching after mixing) is not associative.

### Cited Findings
- **rSLDS** (Linderman, Johnson, Miller, Adams, Blei, Paninski; AISTATS 2017), [arXiv 1610.08466](https://arxiv.org/abs/1610.08466) [search result, not opened]: the discrete switch depends on the continuous state through a stick-breaking logistic. Inference uses Pólya-gamma augmentation for block Gibbs, or mean-field VI. Code at [github.com/slinderman/recurrent-slds](https://github.com/slinderman/recurrent-slds).
- **irSLDS** (Geadah et al., ICLR 2024), [PDF](https://pillowlab.princeton.edu/pubs/Geadah2024iclr_iRSLDS.pdf) [search snippet only]: applies a parallel scan to the linear recurrence in its inference. The search snippet says the scan "cannot leverage" autograd.
- **REDSLDS** (explicit-duration rSLDS, 2024), [arXiv 2411.04280](https://arxiv.org/abs/2411.04280) [search result only]: Pólya-gamma augmentation with duration variables.
- **Temporal parallelisation of HMM inference** (Hassan, Särkkä, García-Fernández; IEEE TSP 2021), [arXiv 2102.05743](https://arxiv.org/abs/2102.05743) [not opened; prior knowledge]: forward-backward and Viterbi posed as associative scans over K×K matrices (transition × diag(likelihood)), giving O(log T) span.
- **SNLDS** (Dong, Seybold, Murphy, Bui; ICML 2020), [arXiv 1910.09588](https://arxiv.org/abs/1910.09588) [not opened; prior knowledge]: switching nonlinear dynamics with collapsed amortised VI. It runs forward-backward over discrete modes given RNN-inferred continuous states, which is sequential.
- **KVAE** (above) and **KalMamba** (above): soft mixtures of linear dynamics with weights from an *input-side* network. This makes the Gaussian part exact and scan-able, but the switching is deterministic given the weights rather than posterior over modes.
- **Kloss et al.** ([arXiv 2012.14313](https://arxiv.org/abs/2012.14313), opened) propose a switching Kalman filter as future work for contact dynamics.

### Inferences
- **The Bernoulli existence recursion is exactly a 2-state HMM forward pass.** The states are {absent, present}, with survival/birth transitions and an emission given by the detection/association likelihood. Joined with the 3 IMM motion modes, this gives a 4-state discrete chain {dead, alive-CV, alive-CT, alive-stop} (or whichever three regimes BeliefMem uses). Its filtering distribution is computable by an exact **log-space 4×4 matrix-product scan**, as long as the transition matrix and emission likelihoods depend on inputs and not on the continuous posterior.
- **What breaks associativity is the IMM interaction**: mode-conditioned means and covariances are mixed by posterior mode weights at every step. Three scan-able approximations follow, all my own proposals:
  - **(a) Mode bank without interaction (static multiple model / AMM).** Each mode's Kalman filter runs as its own scan, and the per-mode predictive likelihoods feed the discrete HMM scan. This is exact for a model where the mode is constant per segment, and it becomes approximate under switching. A per-step "reset towards a shared prior" through an input-driven process-noise inflation can mimic switching.
  - **(b) Amortised mode weights from the input side (KVAE/KalMamba-style).** w_t = q(s_t | inputs ≤ t) from a causal parallel network. Use F_t = Σ w F^k and a moment-matched Q_t = Σ w (Q^k + spread term), giving one LGSSM that is exactly scan-able. Then compute a posterior over modes as a second, exact HMM scan using per-mode likelihoods evaluated on the filtered single-Gaussian belief (an approximation).
  - **(c) Modes that differ only in noise (Q^k, R^k), not in F.** With a shared F the means stay linear, but the covariance mixture is still state-weighted. This falls back to (b).
- (a) and (b) both turn "IMM with GRU-produced parameters" into "selective SSM with Bayesian semantics". The theoretical content would be a stated approximation bound or a variational interpretation, for example (b) as a structured mean-field q(s)q(z) where q(s) is computed by an exact HMM scan.

### Gaps
- I found no published parallel-scan (O(log T)) algorithm for IMM/GPB2 or for the exact SLDS posterior, and no learned neural SLDS trained with a scan. This search is not exhaustive and needs a targeted follow-up.
- The irSLDS scan details (what is scanned, why autograd fails) were not read beyond the search snippet.

---

## Q5. A Bayesian-semantics memory that trains with an O(log T)-span scan and runs O(1) per step online

### Takeaway
Everything needed exists in parts:
- S5's ZOH with variable Δt;
- Mamba's input-only selectivity and SRAM-fused scan;
- the Riccati recursion as a Möbius/Hamiltonian matrix-product scan (KLA; Särkkä & García-Fernández), with process noise bounding precision;
- the HMM forward pass as a matrix-product scan (Hassan et al.);
- heteroscedastic, end-to-end-learned observation noise (Kloss, CRU).

The design rule is: **all filter parameters (F, Q, R, mode transitions, detection probability) must be functions of inputs and Δt only, never of the filter's own state.** The filter is then a cascade of associative scans for training and the same recursions run O(1) per step online. The concrete combination below is my inference.

### Cited Findings
Restated from the sources above, as building blocks:
- Input-dependent, state-independent parameters make the recurrence linear time-varying, so it can be scanned. Mamba (selective Δ, B, C) and S5 (Δ_k per step), [arXiv 2208.04933](https://arxiv.org/abs/2208.04933) [opened].
- Kalman precision composes by 2×2 Möbius matrix products, and the mean follows a linear scan with a history-dependent gate. O(T) work, O(log T) depth, O(1) per token online. A custom CUDA kernel is about 350× faster than the recurrent version at T = 2048. [arXiv 2602.10743](https://arxiv.org/abs/2602.10743) [opened].
- A Mamba-produced LGSSM plus a parallel Kalman filter/smoother scales near-logarithmically in runtime against linear scaling for RSSM/VRKN, [arXiv 2406.15131](https://arxiv.org/abs/2406.15131) [opened].
- A diagonal or factorised covariance makes Kalman updates elementwise and avoids unstable inverses. RKN, [arXiv 1905.07357](https://arxiv.org/abs/1905.07357) [opened abstract]; CRU's block-structured covariance, [arXiv 2111.11344](https://arxiv.org/abs/2111.11344) [opened].
- End-to-end-learned heteroscedastic observation noise gives the largest NLL gains and handles occlusion, [arXiv 2012.14313](https://arxiv.org/abs/2012.14313) [opened].
- SSD-style chunking turns scalar-decay scans into tensor-core matmuls, 2–8× over the Mamba-1 scan, [arXiv 2405.21060](https://arxiv.org/abs/2405.21060) [opened].

### Inferences
All points below are my own design reasoning, not claims from the sources.

**Proposed architecture: Selective Switching Bayesian SSM (working name).** Per track and per frame, the inputs are detection features u_t (box, score, visibility, association cost) and Δt_t.

1. **Input encoder (parallel over t).** Per-frame MLP or a short causal conv, or a small Mamba layer if context is needed. Outputs:
   - observation z_t and a heteroscedastic R_t (diagonal or 2×2 per axis);
   - mode-transition logits Π_t (4×4, covering existence plus 3 regimes);
   - detection probability p_D,t and clutter likelihood;
   - per-mode process-noise scales q_t^k.

   Nothing depends on the filter state, so training is fully parallel.
2. **Discrete scan (existence plus mode).** Log-space 4×4 matrix-product scan of Π_t · diag(ℓ_t), giving p(exist, mode | u_{≤t}). The emission ℓ_t is either input-only (detection score and gating) or, more faithfully, per-mode Kalman predictive likelihoods from step 3, which makes this a two-stage cascade. This is the exact Bernoulli/HMM recursion, so existence gains a real posterior with calibrated birth and death instead of a GRU sigmoid.
3. **Continuous scan per mode (K = 3, or one shared filter under option (b) in Q4).** Constant-velocity or constant-turn blocks with F(Δt) and Q(Δt) in closed form (the ZOH analogue of S5).
   - Pass A: covariance/precision via a Möbius/Hamiltonian scan, 4×4 per axis for 2-D position plus velocity. This pass depends only on inputs.
   - Pass B: the mean as a linear time-varying scan with the gains from pass A.
   - Missed detections (occlusion) are just steps with R_t → ∞, or with the update skipped. The prediction-only F, Q stays associative, so occluded spans are handled exactly.
4. **Readout.** The mixture over modes, weighted by the step 2 posterior, gives the position mean, covariance and NLL, plus the existence probability. Train on NLL plus existence BCE or a Brier-type score. Optionally add a marginal-likelihood term as in KLA and KalMamba.
5. **Online inference.** The same recursions run sequentially: for K = 3, about 3 × (4×4 Riccati update + 4-vector mean) + a 4×4 HMM step. That is a few hundred FLOPs per track-frame, against about 3 × 2H² for a GRU with H = 64, roughly 25k FLOPs.
   - Per-step cost should be at or below a small GRU's, provided the IMM's GRU (the parameter generator) is replaced by a per-frame MLP or encoder. Python and launch overheads also need to be removed by batching across tracks, numba or a fused kernel.
   - Today's 11 µs vs 4 µs gap is most likely the GRU parameter generator plus the IMM's 3×3 mixing with matrix inverses, not the Kalman algebra. Profiling is needed to confirm this.

**The theoretical results this design can actually claim (the "depth"):**
- (i) A selective SSM's gate equals a Kalman gain with the Riccati memory removed, so the proposed layer strictly generalises a Mamba channel. It reduces to Mamba when P_{t−1} is ignored.
- (ii) Exactness: with input-only parameters, the scan computes the exact posterior of a defined generative model (switching existence HMM × linear-Gaussian kinematics, under the chosen factorisation). That makes the semantics checkable, for example by calibration on synthetic data from the generative model.
- (iii) Associativity proofs for the coupled discrete and Möbius scans, with O(T) work, O(log T) span and O(1) online cost.
- (iv) A stated approximation for the IMM coupling (option (a) or (b) in Q4), with a KL bound or an ELBO interpretation.

**Risks:**
- Removing state-conditioning, by dropping the GRU, may cost accuracy, because RKN and DVBF chose state-dependent transitions for expressiveness. Mitigate by giving the input encoder enough context (a causal conv or Mamba over u_{≤t}), as KalMamba does.
- Möbius scans need process noise greater than 0 for stability (KLA), plus log-space for the HMM.
- With T ≈ 40, scan gains in training are modest. Throughput will come mostly from batching many tracks and fusing kernels.

### Gaps
- No source benchmarks a parallel-scan Bayesian filter against GRU/Mamba on multi-object tracking (nuScenes or similar), and none reports calibration of existence probabilities in such models.
- KLA's head-to-head throughput against Mamba/GDN was not readable in the truncated text.
- Whether option (a) or (b) loses meaningful accuracy relative to true IMM interaction on manoeuvring targets is untested in the literature I found.
