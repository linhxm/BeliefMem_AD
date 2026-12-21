# Irregularly sampled time series and continuous-time latent dynamics: what applies to remembering occluded objects

Scope: the main model families for sparse or irregular observations; how each one carries state and uncertainty across a gap; cost; benchmarks and reported numbers; uses in trajectory and tracking work; critiques; evaluation practice. Numbers come from the method and experiment sections of the papers, read as full text in this session (PDF text extraction) unless a line says "search snippet" or "abstract only". The knowledge cutoff is December 2026. Notation: Δt is the time since the last observation; the superscripts −/+ mean prior/posterior.

Primary sources opened in full text: GRU-D [arXiv:1606.01865](https://arxiv.org/abs/1606.01865); Latent ODE / ODE-RNN [arXiv:1907.03907](https://arxiv.org/abs/1907.03907); GRU-ODE-Bayes [arXiv:1905.12374](https://arxiv.org/abs/1905.12374); Neural CDE [arXiv:2005.08926](https://arxiv.org/abs/2005.08926); mTAN [arXiv:2101.10318](https://arxiv.org/abs/2101.10318); CRU [arXiv:2111.11344](https://arxiv.org/abs/2111.11344); NCDSSM [arXiv:2301.11308](https://arxiv.org/abs/2301.11308); S5 [arXiv:2208.04933](https://arxiv.org/abs/2208.04933); Mamba [arXiv:2312.00752](https://arxiv.org/abs/2312.00752); Neural Flows [arXiv:2110.13040](https://arxiv.org/abs/2110.13040); ContiFormer [arXiv:2402.10635](https://arxiv.org/abs/2402.10635); TIDES [arXiv:2605.09742](https://arxiv.org/abs/2605.09742); Beyond MSE / CSE [arXiv:2608.17293](https://arxiv.org/abs/2608.17293).

---

## Q1. Model families: how the state evolves in a gap, uncertainty, cost, and results against GRU baselines

### Takeaway
The families differ in what the hidden state does during a gap:
- **Discrete RNN with Δt as an input (GRU-Δt, RKN-Δt).** The state does not change during the gap; Δt only enters at the next update.
- **Decaying RNN (GRU-D).** The state decays exponentially toward zero or toward the mean.
- **ODE flow (ODE-RNN, Latent ODE, GRU-ODE).** A neural ODE carries the state forward, which needs a sequential solver.
- **Closed-form linear-Gaussian SDE (CRU, NCDSSM-LTI/LL, S5-style SSMs).** The state moves through a matrix exponential, and in CRU/NCDSSM a covariance moves with it.
- **Attention or interpolation over time (mTAN, ContiFormer, NCDE's spline).**

Only the Kalman-type models (CRU, NCDSSM, GRU-ODE-Bayes to some degree, RKN) carry an explicit predictive variance through the gap and report likelihoods. In both the CRU and the S5 benchmarks, closed-form or parallel-scan models matched or beat the ODE models and ran much faster. CRU is the published model closest to BeliefMem: a continuous-discrete Kalman filter whose transition is a locally linear mixture with weights produced by a network.

### Cited Findings

**GRU-D (Che et al.; arXiv 2016, Sci. Rep. 2018)**
- Gap mechanism: a learned decay rate γ_t = exp{−max(0, W_γ δ_t + b_γ)}, applied to the inputs (toward the empirical mean) and to the hidden state. δ is the time since the variable was last observed. The decay rates are learned per variable — [Che et al., arXiv:1606.01865](https://arxiv.org/abs/1606.01865)
- In the Rubanova et al. taxonomy, the hidden state of GRU-D and RNN-Decay between observations is h_{t_{i−1}}·e^{−τΔt}. A standard RNN keeps h_{t_{i−1}} unchanged — [Rubanova et al., arXiv:1907.03907, Table 2](https://arxiv.org/abs/1907.03907)
- MIMIC-III mortality AUC: GRU-D 0.8527 ± 0.003; GRU-simple 0.8380; GRU-mean 0.8192; RF-simple 0.8294 — [Che et al.](https://arxiv.org/abs/1606.01865)
- Uncertainty: the paper has no predictive-variance mechanism. GRU-D is a deterministic classifier or regressor (from reading its method section).

**ODE-RNN and Latent ODE (Rubanova, Chen, Duvenaud, NeurIPS 2019)**
- ODE-RNN: between observations h(t) = ODESolve(f_θ, h_{i−1}, (t_{i−1}, t)). At each observation a GRU updates the state — [arXiv:1907.03907, Table 2](https://arxiv.org/abs/1907.03907)
- Latent ODE: an ODE-RNN encoder runs backwards over the sequence to give q(z_0 | x_{0..N}). The latent trajectory is then the deterministic solution of an ODE from z_0. The only uncertainty is in the initial state. Observation times can also be modeled with a Poisson process, since "the absence of observations itself can be informative" — [arXiv:1907.03907](https://arxiv.org/abs/1907.03907)
- PhysioNet test MSE (×10⁻³), interpolation:

  | Model | MSE |
  |---|---|
  | ODE-RNN | 2.361 |
  | RNN GRU-D | 3.384 |
  | RNN-Decay | 3.215 |
  | RNN-Δt | 3.520 |

  Encoder-decoder models, interpolation / extrapolation:

  | Model | Interpolation | Extrapolation |
  |---|---|---|
  | Latent ODE (ODE encoder) | 2.118 | 2.231 |
  | Latent ODE + Poisson | 2.789 | 2.208 |
  | RNN-VAE | 5.930 | 3.055 |

  PhysioNet AUC: ODE-RNN 0.833, Latent ODE (ODE encoder) 0.829, GRU-D 0.818 — [arXiv:1907.03907, Tables 4–6](https://arxiv.org/abs/1907.03907)

**GRU-ODE-Bayes (De Brouwer et al., NeurIPS 2019)**
- Two parts:
  - GRU-ODE: a continuous-time GRU that moves the hidden state forward between observations.
  - GRU-Bayes: a Bayesian-inspired update network that processes sporadic observations, including ones that observe only some dimensions.
- The authors claim the model encodes a "continuity prior" and "can exactly represent the Fokker-Planck dynamics" of processes driven by a multidimensional SDE — [arXiv:1905.12374](https://arxiv.org/abs/1905.12374)
- On a 2-D Ornstein-Uhlenbeck process, the model outputs means and 95% intervals. It learns that variance shrinks at an observation, and that a jump in an observed dimension implies a jump in a correlated unobserved one — [arXiv:1905.12374, Fig. 1](https://arxiv.org/abs/1905.12374)
- Forecasting results:

  | Model | USHCN MSE | USHCN NegLL | MIMIC-III MSE | MIMIC-III NegLL |
  |---|---|---|---|---|
  | GRU-ODE-Bayes | 0.43 | 0.84 | 0.48 | 0.83 |
  | GRU-D | 0.53 | 0.99 | 0.79 | 1.16 |
  | T-LSTM | 0.59 | 1.67 | 0.62 | 1.02 |
  | NeuralODE-VAE | 0.96 | 1.46 | 0.89 | 1.35 |

  [arXiv:1905.12374, Table 1](https://arxiv.org/abs/1905.12374)
- Ablation against a discretized version (GRU-Discretized-Bayes), MIMIC MSE:
  - Full data: 0.46 (discretized) vs 0.48 (GRU-ODE-Bayes).
  - 1,000 patients: 0.87 (discretized) vs 0.77 (GRU-ODE-Bayes).

  So the continuous-time version helps only in the small-data regime — [arXiv:1905.12374, Table 2](https://arxiv.org/abs/1905.12374)

**Neural CDE (Kidger et al., NeurIPS 2020)**
- The observations are interpolated by a natural cubic spline X with knots at (x_i, t_i). The state follows z_t = z_0 + ∫ f_θ(z_s) dX_s. Informal theorem from the paper: any ODE of the form ∫ h_θ(z_s, X_s) ds, which includes the "GRU-ODE", can be written as a Neural CDE, but not the reverse — [arXiv:2005.08926](https://arxiv.org/abs/2005.08926)
- CharacterTrajectories with 30/50/70% of points dropped:
  - Neural CDE is the best model, its accuracy stays roughly constant as more data is dropped, and it uses about an order of magnitude less memory.
  - GRU-ODE does "consistently poorly" (92.6% / 86.7% / 89.9%).
  - GRU-D: 94.2% / 90.2% / 91.9%.

  [arXiv:2005.08926, Table 1](https://arxiv.org/abs/2005.08926)
- PhysioNet sepsis AUC:
  - With observational intensity: NCDE 0.880, GRU-Δt 0.878, ODE-RNN 0.874, GRU-D 0.871.
  - Without it: NCDE 0.776, which is below GRU-D 0.850 and GRU-Δt 0.840.

  [arXiv:2005.08926, Table 2](https://arxiv.org/abs/2005.08926)
- The model is deterministic, with no predictive-variance output in the original paper.

**mTAN (Shukla & Marlin, ICLR 2021)**
- A learned time embedding plus multi-time attention turns a variable set of (t, x) observations into values at fixed reference time points. The authors call it "fundamentally continuous-time interpolation-based" — [arXiv:2101.10318](https://arxiv.org/abs/2101.10318)
- PhysioNet interpolation MSE (×10⁻³), mTAN's own protocol: mTAND-Full 4.139 vs L-ODE-ODE 6.721 vs L-ODE-RNN 8.132 at 50% of points observed — [arXiv:2101.10318, Table 1](https://arxiv.org/abs/2101.10318)
- Speed: more than 85× faster than ODE-RNN and more than 100× faster than L-ODE-ODE per epoch. The authors attribute the slowness of ODE models to the solver and to the need to take "the union of all observation time points in a batch" — [arXiv:2101.10318](https://arxiv.org/abs/2101.10318)
- A learned time embedding beats fixed positional encoding: PhysioNet AUC 0.858 vs 0.845 — [arXiv:2101.10318, Table 3](https://arxiv.org/abs/2101.10318)

**Continuous Recurrent Units, CRU (Schirmer et al., ICML 2022)** — the closest published analogue to BeliefMem
- Structure: an encoder, a continuous-discrete Kalman filter in latent space, and a decoder. The latent state follows a linear SDE. Prediction between observations is closed form:
  - mean: μ⁻_t = exp(A_t (t − τ(t))) μ⁺_{τ(t)}
  - covariance: propagated through the matrix exponential.

  The update is a Kalman gain step with the observation variance produced by the encoder — [arXiv:2111.11344](https://arxiv.org/abs/2111.11344)
- Locally linear transition: A_t = Σ_k α^{(k)} A^{(k)}, where the weights α^{(k)} come from a network. This is a learned blend of K basis dynamics, comparable to BeliefMem's IMM modes but blended rather than run as a mixture of hypotheses. The diffusion is diagonal and learned (G = I) — [arXiv:2111.11344, §3.4.1](https://arxiv.org/abs/2111.11344)
- f-CRU: the basis matrices share orthogonal eigenvectors, A^{(k)} = E D^{(k)} Eᵀ, so the matrix exponential becomes element-wise, μ⁻_t = E exp(Σ_k α^{(k)} D^{(k)} Δt) Eᵀ μ⁺. The covariance also has an analytic eigenbasis solution. Training is up to 50% faster than CRU — [arXiv:2111.11344, §3.4.2, App. A.1](https://arxiv.org/abs/2111.11344)
- Factorized covariance (taken from RKN): the latent state splits into an observation part and a memory part with diagonal blocks. The Kalman gain then reduces to element-wise division, k^u = σ^{u,−} ⊘ (σ^{u,−} + σ^{obs}) — [arXiv:2111.11344, App. B](https://arxiv.org/abs/2111.11344)
- Results on USHCN and PhysioNet (MSE ×10⁻² and seconds per epoch):

  | Model | USHCN interp | PhysioNet interp | USHCN extrap | PhysioNet extrap | s/epoch (USHCN / PhysioNet) |
  |---|---|---|---|---|---|
  | CRU | 0.016 | 0.182 | 1.273 | 0.629 | 122 / 114 |
  | f-CRU | 0.013 | 0.194 | 1.569 | 0.714 | 61 / 62 |
  | RKN-Δt | **0.009** | 0.186 | 1.491 | 0.703 | 94 / 39 |
  | GRU | 0.184 | 0.364 | 2.071 | 0.880 | 3 / 5 |
  | GRU-Δt | 0.090 | 0.271 | 2.081 | 0.870 | 3 / 5 |
  | GRU-D | 0.944 | 0.338 | 1.718 | 0.873 | 292 / 5736 |
  | Latent ODE | 1.798 | 0.212 | 2.034 | 0.725 | 110 / 791 |
  | ODE-RNN | 0.831 | 0.236 | 1.955 | 0.467 | 81 / 299 |
  | GRU-ODE-B | 0.841 | 0.521 | 5.437 | 0.798 | 389 / 90 |
  | mTAND | 1.766 | 0.208 | 2.360 | **0.340** | 7 / 10 |

  CRU is not best on PhysioNet extrapolation, and RKN-Δt is best on USHCN interpolation — [arXiv:2111.11344, Table 1](https://arxiv.org/abs/2111.11344)
- Pendulum images (50 irregular steps), MSE ×10⁻³:

  | Model | Interpolation | Regression |
  |---|---|---|
  | CRU | 0.996 | 4.626 |
  | f-CRU | 1.386 | 6.155 |
  | RKN-Δt | 1.903 | 5.092 |
  | GRU-Δt | 2.073 | 5.439 |
  | ODE-RNN | 2.830 | 7.256 |
  | GRU-ODE-B | 9.144 | 9.783 |
  | Latent ODE | 15.06 | 15.70 |

  [arXiv:2111.11344, Table 2](https://arxiv.org/abs/2111.11344)
- Pendulum regression, Gaussian NLL: CRU −5.49, f-CRU −5.46, GRU-Δt −5.45, RKN-Δt −5.26, GRU −4.78. GRU-Δt with a Gaussian head is almost as good on NLL — [arXiv:2111.11344, App. Table 3](https://arxiv.org/abs/2111.11344)
- The authors give three reasons for CRU's speedup over ODE models:
  1. It is closed form, with no solver.
  2. It does not have to solve "in sync for the union of all timestamps in a minibatch". On PhysioNet that can mean up to B times more steps for ODE models, where B is the batch size.
  3. Encoder and decoder cost can cancel the gain.

  The latent dimension is limited by the matrix inversion and the matrix exponential — [arXiv:2111.11344, §4.3, §3.4](https://arxiv.org/abs/2111.11344)
- The norm of the Kalman gain tracks observation noise and sparsity: partially observed inputs get lower gain. The authors present this as an interpretable uncertainty gate — [arXiv:2111.11344, §4.4](https://arxiv.org/abs/2111.11344)

**Neural Continuous-Discrete State Space Models, NCDSSM (Ansari et al., ICML 2023)**
- Structure: a latent SDE (linear time-invariant LTI, locally linear LL, or non-linear NL) with continuous-discrete Bayesian filtering. Between observations, the mean and covariance ODEs are integrated numerically; for NL this uses linearization of the drift. At each observation there is a Bayesian update on a low-dimensional auxiliary variable, which "disentangles recognition from dynamics" — [arXiv:2301.11308](https://arxiv.org/abs/2301.11308)
- Critique of prior work, from the paper:
  - ODE models "employ deterministic latent dynamics and/or encode the entire context window into an initial state, creating a restrictive bottleneck".
  - SDE-based models use posterior SDEs that "incorporate new observations in an ad-hoc manner".
  - GRU-ODE-B and NJ-ODE add a "Bayesian-inspired" update step.

  [arXiv:2301.11308](https://arxiv.org/abs/2301.11308)
- Cost is O(N_int·C_int + T_obs·h³). The extra cubic term for the update makes it slower than ODE-only models, which the authors list as a limitation. They also list Gaussian linearization as a limitation and suggest sigma-point or unscented methods as future work — [arXiv:2301.11308, §5–6](https://arxiv.org/abs/2301.11308)
- Damped pendulum, 0% missing, forecast MSE: NCDSSM-NL 0.011, NCDSSM-LL 0.025, LatentODE 0.097, LatentSDE 0.046, GRUODE-B 0.244, NCDSSM-LTI 0.282. At 80% missing, imputation MSE: NCDSSM-NL 0.033, GRUODE-B 0.064, LatentODE 0.206 — [arXiv:2301.11308, Table 1](https://arxiv.org/abs/2301.11308)
- CMU MoCap walking, forecast MSE in setup 2: NCDSSM-LL 4.74, LatentSDE 9.52, LatentODE 31.62 — [arXiv:2301.11308, Table 2](https://arxiv.org/abs/2301.11308)
- USHCN forecast MSE:

  | Model | MSE |
  |---|---|
  | NCDSSM-NL | 0.34 |
  | VSDN-F | 0.37 |
  | ODE-RNN | 0.39 |
  | GRUODE-B | 0.43 |
  | GRU-D | 0.53 |
  | LatentODE | 0.77 |

  [arXiv:2301.11308, Table 3](https://arxiv.org/abs/2301.11308)
- Box and Pong (Pymunk video) forecast, earth mover's distance (Box / Pong):

  | Model | Box | Pong |
  |---|---|---|
  | NCDSSM-LL | 0.632 | 1.891 |
  | NCDSSM-NL | 0.692 | 1.714 |
  | LatentODE | 1.792 | 4.543 |
  | LatentSDE | 1.925 | 3.505 |

  [arXiv:2301.11308, Table 4](https://arxiv.org/abs/2301.11308)

**Neural Flows (Biloš et al., NeurIPS 2021)**
- The network models the ODE solution curve directly, so a single forward pass gives the state at any time and no solver is needed. The GRU-flow variant "mostly outperforms GRU-ODE" and needs about 60% less time per training epoch — [arXiv:2110.13040](https://arxiv.org/abs/2110.13040)

**S5 and Mamba with a variable step**
- S5 is a diagonal continuous-time linear SSM, ẋ = Ax + Bu, discretized per step and run with a parallel scan. It "can efficiently handle time-varying SSMs and irregularly sampled observations", which is "intractable with the convolution implementation of S4" — [Smith et al., arXiv:2208.04933](https://arxiv.org/abs/2208.04933)
- On the CRU pendulum regression benchmark (MSE ×10⁻³): S5 3.41 ± 0.27, CRU (S5 authors' run) 3.94 ± 0.21, CRU (reported) 4.63, RKN-Δt 5.09, ODE-RNN 7.26. S5 is 86× faster than CRU on the same hardware — [arXiv:2208.04933, Table 3](https://arxiv.org/abs/2208.04933)
- Mamba uses zero-order-hold discretization, Ā = exp(ΔA), B̄ = (ΔA)⁻¹(exp(ΔA) − I)·ΔB. The authors note discretization connects to "resolution invariance" — [Gu & Dao, arXiv:2312.00752](https://arxiv.org/abs/2312.00752)
- In Mamba, Δ̃ = softplus(W_Δ u) depends on the input, so it is a learned gate and no longer the physical sampling interval. Irregular timestamps then have to be appended as features. TIDES instead keeps Δ equal to the physical gap and makes Re(Λ), B and C depend on the input, still with a parallel scan — [Soydan et al., arXiv:2605.09742](https://arxiv.org/abs/2605.09742)
- TIDES results:
  - Fading-flash diagnostic, trained on Δ ∈ [0.5, 1.5] and tested on Δ from 0.1 to 2.0: Mamba with Δ as an input channel drifts outside the training range, TIDES stays robust, and S5 cannot represent three decay regimes. These results are qualitative.
  - EigenWorms random drop, trained at a drop rate of 0.5: TIDES stays flat as the test drop rate goes to 0.9, while Mamba with Δ input falls to about 0.4 accuracy at 0.9.
  - UEA average accuracy: TIDES 66.1%, LogNCDE 64.3%, Mamba last.
  - Physiome-ODE (50 datasets): best average rank, 2.40 vs 2.62 for LinODEnet.
  - No calibration or uncertainty evaluation.

  [arXiv:2605.09742](https://arxiv.org/abs/2605.09742)
- Δt-Mamba3D (medical imaging, AAAI 2026) keeps Mamba's content-aware step and adds a decay or accumulation of memory driven by Δt — search snippet, [arXiv:2510.19003](https://arxiv.org/abs/2510.19003)

**ContiFormer (Chen et al., NeurIPS 2023)**
- Attention is computed between continuous-time latent trajectories, each defined by an ODE per observation. Per-layer cost is O(N²·S·d²), where S is the number of function evaluations, compared with O(N²·d) for a Transformer — [arXiv:2402.10635, Table 1](https://arxiv.org/abs/2402.10635)
- 2-D spirals, RMSE ×10⁻²:

  | Model | Interpolation | Extrapolation |
  |---|---|---|
  | ContiFormer | 0.49 | 0.64 |
  | Transformer | 1.37 | 1.36 |
  | Latent ODE | 2.09 | 1.59 |

  [arXiv:2402.10635, Table 2](https://arxiv.org/abs/2402.10635)
- UEA irregular classification, average accuracy over 20 datasets at 30% / 70% of points dropped:

  | Model | 30% dropped | 70% dropped |
  |---|---|---|
  | ContiFormer | 0.8126 | 0.7749 |
  | TST | 0.8089 | 0.7297 |
  | S5 | 0.7854 | 0.7401 |
  | mTAN | 0.7381 | 0.6955 |
  | ODE-RNN | 0.7304 | 0.6594 |
  | GRU-Δt | 0.7298 | 0.6795 |
  | GRU-D | 0.7284 | 0.6725 |
  | Neural CDE | 0.7142 | 0.6753 |

  [arXiv:2402.10635, Table 3](https://arxiv.org/abs/2402.10635)
- Training time on RacketSports relative to S5 (= 1×):

  | Model | RK4 step 0.1 | RK4 step 0.01 |
  |---|---|---|
  | TST | 0.14× | – |
  | ContiFormer | 1.88× | 5.87× |
  | ODE-RNN | 2.47× | 14.64× |
  | Neural CDE | 3.48× | 25.03× |

  [arXiv:2402.10635, Table 6](https://arxiv.org/abs/2402.10635)

**Other 2024–2026 work (partly from search snippets or abstracts)**
- Uncertainty Propagation Networks (Neurocomputing 2026): coupled ODEs for the mean and covariance with learnable state-dependent process noise. The abstract claims "well-calibrated confidence intervals" and handling of irregular sampling. No metrics appear in the abstract. Abstract only: [arXiv:2508.16815](https://arxiv.org/abs/2508.16815)
- ProFITi (AAAI 2025) is a conditional normalizing flow for the joint predictive distribution of irregular multivariate series. It reports an average log-likelihood gain of 2.0 over the previous state of the art — search snippet, [arXiv:2402.06293](https://arxiv.org/abs/2402.06293). MOSES argues that ProFITi is not marginalization-consistent — search snippet, [arXiv:2406.07246](https://arxiv.org/abs/2406.07246)
- Neural Jump ODE: the state jumps at observations and flows with an ODE in between. It is framed as consistent continuous-time prediction and filtering — search snippet, [arXiv:2006.04727](https://arxiv.org/abs/2006.04727)

### Inferences
- **Mapping to BeliefMem.** CRU (and NCDSSM-LL) is in effect a continuous-time version of BeliefMem's GRU-parameterized Kalman filter. The changes needed are:
  - Replace the fixed 0.5 s transition F and noise Q with exp(A·Δt) and the closed-form integral of the covariance.
  - Make the mode weights α a function of the encoder state.

  f-CRU's shared eigenbasis gives element-wise exponentials, so the cost per step does not depend on Δt. For a physical motion model (constant velocity or constant turn rate), F(Δt) and Q(Δt) are already known in closed form, so the CRU machinery is needed only for any learned latent part.
- **Where GRU-family models stand.** In the tables above, a plain GRU-Δt with a Gaussian head is a strong baseline for NLL (pendulum NLL −5.45 vs CRU −5.49). The gains from continuous-time machinery are largest in interpolation from images and in the small-data regime (GRU-ODE-Bayes Table 2). BeliefMem's ablations should therefore include a GRU-Δt or RKN-Δt baseline, not only a fixed-step GRU.
- **Cost.** Sequential ODE solvers (ODE-RNN, Latent ODE, GRU-ODE-B, NCDE, NCDSSM-NL) are 1–2 orders of magnitude slower than closed-form or scan models. ODE solvers also suffer from the batch "union of timestamps" problem. Closed-form linear-Gaussian models (CRU, S5, TIDES) avoid both problems. For real-time driving, closed-form or scan is the only family that fits a frame budget easily.
- **Uncertainty.** Of the families, only Kalman-type models give a covariance that grows during a gap by construction (P⁻ = e^{AΔt} P e^{AᵀΔt} + Q(Δt)):
  - Latent ODE: uncertainty only in z₀.
  - mTAN-VAE: a VAE posterior.
  - GRU-D and NCDE: none.

  This is the property needed to keep a belief over an occluded object.

### Gaps
- I did not extract GRU-ODE-Bayes's exact equations (dh/dt = (1 − z) ⊙ (g − h) is recalled, not re-verified in this session). I also did not get its NLL appendix.
- I did not capture NCDE's own CharacterTrajectories accuracy numbers. The snippet was cut off after the ODE-RNN row.
- None of the core papers report calibration in the strict sense (coverage of intervals, reliability diagrams, ECE for regression, CRPS). CRU and GRU-ODE-Bayes report Gaussian NLL only. UPN claims calibration in its abstract, without verified metrics.
- I did not open the published versions of S5 or Mamba variants specifically for irregular sampling with uncertainty, beyond TIDES. I found no SSM or Mamba paper that propagates a predictive covariance through gaps.
- I found no work in this literature that models a Bernoulli existence probability through gaps. The closest is the Poisson observation-time process in Latent ODE, which models when observations occur, not whether the object exists.

---

## Q2. Use on trajectory, tracking, or motion data with occlusion

### Takeaway
The irregular-time-series models are evaluated mostly on clinical data, climate data, physics simulations (pendulum, bouncing ball, Box/Pong), mocap, and handwriting trajectories. Driving-trajectory work that uses neural ODEs (MTP-GO) uses them as differentially constrained motion models on regular grids. It does not use them for occlusion gaps. The occlusion and missing-position line in trajectory prediction (GC-VRNN) uses discrete recurrent VAEs with masks rather than continuous-time filters. I found no paper that combines a continuous-discrete neural filter with multi-object tracking under occlusion.

### Cited Findings
- Benchmarks closest to "motion with gaps" in the core papers:
  - Pendulum images with 50 irregular steps and half the frames removed (CRU, S5).
  - Bouncing ball and damped pendulum with 30–80% of steps missing, plus forecasts beyond the training horizon (NCDSSM).
  - CMU MoCap walking (NCDSSM).
  - Box/Pong video forecasting (NCDSSM).
  - CharacterTrajectories pen-tip handwriting with 30–70% of points dropped (NCDE, ContiFormer).

  Sources: [arXiv:2111.11344](https://arxiv.org/abs/2111.11344), [arXiv:2208.04933](https://arxiv.org/abs/2208.04933), [arXiv:2301.11308](https://arxiv.org/abs/2301.11308), [arXiv:2005.08926](https://arxiv.org/abs/2005.08926), [arXiv:2402.10635](https://arxiv.org/abs/2402.10635)
- MTP-GO (graph-based probabilistic multi-agent trajectory prediction):
  - Temporal GNN scene encoding feeds neural-ODE motion models.
  - Multimodal outputs come from mixture density networks combined with Kalman filtering.
  - Evaluated on highD and rounD.
  - The search snippet does not say whether it handles irregular sampling.

  Search snippet / abstract: [arXiv:2302.00735](https://arxiv.org/abs/2302.00735); follow-up on differentially constrained motion models: [arXiv:2304.05116](https://arxiv.org/abs/2304.05116)
- GC-VRNN (CVPR 2023) imputes and predicts trajectories jointly, noting that "agent positions could be missing at any time due to occlusion, sensor failure". It is a graph recurrent VAE, not a continuous-time model — search snippet, [CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Xu_Uncovering_the_Missing_Pattern_Unified_Framework_Towards_Trajectory_Imputation_and_CVPR_2023_paper.pdf)
- TrajODE (IJCAI 2021) applies latent neural ODEs to spatial trajectories with latent variables for uncertainty — search snippet, [IJCAI 2021](https://ijcai.org/proceedings/2021/0207.pdf)
- UPN abstract lists "trajectory prediction in both stable and chaotic dynamical systems" as an application, but these are synthetic dynamical systems, not vehicles — [arXiv:2508.16815](https://arxiv.org/abs/2508.16815)

### Inferences
- The setting BeliefMem targets is open in this literature: real driving tracks, variable-length occlusion gaps, calibrated belief over position and existence, and frame-rate agnosticism. Pendulum and bouncing-ball interpolation are the nearest controlled proxies. NCDSSM's bouncing-ball forecasting at 80% missing is a reasonable synthetic sanity check before nuScenes.
- MTP-GO shows that "neural ODE + Kalman filter + mixture" is accepted in driving trajectory prediction, which supports an IMM-plus-continuous-time design. Its role is to predict the future, though, not to fill occlusion gaps.

### Gaps
- I did not open MTP-GO, GC-VRNN, or TrajODE in full, so I have no numbers for them.
- I found no work that evaluates CRU, NCDSSM, S5, or Latent ODE on nuScenes, Argoverse, Waymo, or multi-object-tracking benchmarks with occlusion.
- I did not search specifically for "Social ODE" (ECCV 2022), and the one search that included it did not surface it. Its existence and claims are unverified here.

---

## Q3. Known critiques

### Takeaway
The critiques found in this session are:
1. ODE-based models are slow, because of sequential solvers and the batch union of timestamps.
2. Latent ODEs squeeze all context into z₀ and have deterministic dynamics, so uncertainty does not grow during gaps.
3. Posterior-SDE models fold in observations in an ad-hoc way.
4. Discretized or closed-form alternatives often match ODE models.
5. Benchmark results are fragile: reproducibility problems, rankings within one standard deviation, and MSE that rewards how timestamps were sampled.
6. Input-dependent Δ in Mamba breaks the physical meaning of time and fails to extrapolate to new sampling regimes.

### Cited Findings
- **Slowness:**
  - mTAN is more than 85–100× faster than ODE-RNN and L-ODE-ODE, and ODE models need "the union of all observation time points in a batch" — [arXiv:2101.10318](https://arxiv.org/abs/2101.10318)
  - CRU makes the same union-of-timestamps argument, with up to B× more steps — [arXiv:2111.11344](https://arxiv.org/abs/2111.11344)
  - S5 is 86× faster than CRU — [arXiv:2208.04933](https://arxiv.org/abs/2208.04933)
  - The ContiFormer timing table shows NCDE at 25× S5 with step 0.01 — [arXiv:2402.10635](https://arxiv.org/abs/2402.10635)
  - Neural Flows use about 60% less time per epoch than GRU-ODE — [arXiv:2110.13040](https://arxiv.org/abs/2110.13040)
  - t-PatchGNN claims at least 65× faster training and 15× faster inference than ODE-based irregular forecasting models — search snippet, [OpenReview PDF](https://openreview.net/pdf/26ecf742654574c09c3d4eb3e5e1047594f026cd.pdf)
- **Bottleneck and determinism:** ODE models "employ deterministic latent dynamics and/or encode the entire context window into an initial state, creating a restrictive bottleneck", and posterior SDEs incorporate observations "in an ad-hoc manner" — [NCDSSM, arXiv:2301.11308](https://arxiv.org/abs/2301.11308)
- **Continuous vs discretized:**
  - GRU-ODE-Bayes's own ablation shows its discretized version matches it on full data — [arXiv:1905.12374](https://arxiv.org/abs/1905.12374)
  - In CRU's tables, GRU-Δt or RKN-Δt beat several ODE models: USHCN interpolation, and pendulum, where GRU-Δt 2.07 beats ODE-RNN 2.83 — [arXiv:2111.11344](https://arxiv.org/abs/2111.11344)
  - NCDE says GRU-ODE "does consistently poorly" — [arXiv:2005.08926](https://arxiv.org/abs/2005.08926)
- **Is the ODE needed at all?** The Physiome-ODE benchmark built GraFITi-C, a variant that ignores query times. On MIMIC-III the best ODE model beats it only within one standard deviation. The paper argues that PhysioNet, MIMIC, and USHCN are weak tests of continuous-time modeling — search snippet, [arXiv:2502.07489](https://arxiv.org/abs/2502.07489)
- **Reproducibility:** a re-run of t-PatchGNN gave higher test errors than reported on 3 of 4 tasks, and top models are within one standard deviation of each other — search snippet, [arXiv:2502.11816](https://arxiv.org/abs/2502.11816)
- **Mamba:** an input-dependent Δ "ceases to represent a physical sampling interval". With Δ as an input channel, Mamba fails outside the training Δ range and at high drop rates — [TIDES, arXiv:2605.09742](https://arxiv.org/abs/2605.09742)
- **Self-reported limits:**
  - NCDSSM's O(T_obs·h³) update is slower, and Gaussian linearization limits it — [arXiv:2301.11308](https://arxiv.org/abs/2301.11308)
  - CRU's latent size is limited by the matrix exponential and inversion, and its transitions are linear — [arXiv:2111.11344](https://arxiv.org/abs/2111.11344)
  - NCDE needs a cubic spline over the observations — [arXiv:2005.08926](https://arxiv.org/abs/2005.08926)

### Inferences
- The natural cubic spline in NCDE uses future knots, so the original NCDE is not causal for online filtering. That alone rules it out for a tracker (a later "online" interpolation fix exists but was not opened here).
- Calibration of ODE models is criticized mostly indirectly, through the "deterministic dynamics / z₀ bottleneck" argument. I found no paper in this session that measures coverage for Latent ODE against Kalman-type models.

### Gaps
- I did not find or open a direct empirical calibration study (coverage, ECE, PIT) comparing ODE, SDE, Kalman, and SSM families.
- Physiome-ODE, the Mixer-network paper, and t-PatchGNN were seen only in search snippets.

---

## Q4. Evaluation practice

### Takeaway
The standard protocol, from Rubanova et al. and reused by CRU, mTAN, and others, is:
- **Interpolation:** reconstruct held-out points inside the observed window, with 50–90% of points kept, or the whole sequence on PhysioNet and USHCN.
- **Extrapolation or forecasting:** use the first half (PhysioNet: the first 24 h) to predict the second half.
- **Classification:** AUC on PhysioNet and MIMIC mortality, accuracy on UEA with 30/50/70% of points dropped.

MSE dominates; Gaussian NLL appears in CRU, GRU-ODE-Bayes, and the flow-based probabilistic forecasters. Calibration metrics and CRPS are rare. A 2026 paper shows that MSE on irregular timestamps can reverse model rankings.

### Cited Findings
- **CRU protocol:**
  - Pendulum: half the frames removed at random, interpolate the full sequence.
  - USHCN and PhysioNet: reconstruct the whole series (following Rubanova).
  - Extrapolation: PhysioNet first 24 h → 48 h, USHCN first half → full.
  - 5 runs, 80/20 split.

  [arXiv:2111.11344](https://arxiv.org/abs/2111.11344)
- **NCDSSM protocol:**
  - Imputation of 30/50/80% missing steps.
  - Forecasts beyond the training horizon (20 s / 10 s).
  - USHCN: forecast the next 3 measurements from 3 years of context.
  - Forecasts are made from the last filtered distribution, averaged over 50 sample trajectories.
  - Earth mover's distance (EMD) for video.

  [arXiv:2301.11308](https://arxiv.org/abs/2301.11308)
- **Metrics:**
  - GRU-ODE-Bayes reports MSE and NegLL — [arXiv:1905.12374](https://arxiv.org/abs/1905.12374)
  - CRU reports MSE, plus Gaussian NLL in an appendix — [arXiv:2111.11344](https://arxiv.org/abs/2111.11344)
  - ProFITi reports joint log-likelihood — search snippet, [arXiv:2402.06293](https://arxiv.org/abs/2402.06293)
- **The "Beyond MSE" paper:**
  - MSE on irregular samples estimates an observation-distribution risk, not the continuous-time risk; densely sampled periods dominate.
  - Proposed Continuous-time Squared Error (CSE): importance weights from a leave-one-out kernel density estimate of the timestamp density.
  - Five of eight real datasets show rank inversions under CSE, and the top model changes on MIMIC-III and RepoHealth.
  - On Synthetic-Regime at α = 0.9, relative error vs the true continuous risk is 80.6% for MSE and 34.7% for CSE.
  - The paper covers no probabilistic metrics.

  [arXiv:2608.17293](https://arxiv.org/abs/2608.17293)
- **Surveys:** Shukla & Marlin (NeurIPS 2020 workshop) group methods into discretization, interpolation, recurrence, attention, and structural invariance — [arXiv:2012.00168](https://arxiv.org/abs/2012.00168). A September 2024 survey on continuous time series covers GRU-D, Phased-LSTM, Latent ODE, and NDE models; I did not open it — search snippet, [arXiv:2409.09106](https://arxiv.org/abs/2409.09106)

### Inferences
- For BeliefMem, evaluation should report results by gap length, which this literature rarely does:
  - NLL or CRPS of position during occlusion, binned by gap duration.
  - Interval coverage (for example 68% / 95% ellipses).
  - Brier score for existence.
  - Results under different test frame rates or subsampling, to measure frame-rate agnosticism the way TIDES varies Δ or the drop rate.
- The CSE result implies that, on nuScenes with occlusion, plain per-frame averages over-weight densely observed segments. Weighting by time, or binning by gap length, fixes this.

### Gaps
- I found no standard benchmark in this literature that measures calibration through gaps of controlled length.
- I did not verify whether any 2025–2026 survey dedicated to irregular time series exists beyond arXiv:2409.09106.
- I did not verify the PCD paper (arXiv:2610.41506, "Predictive Coding Dynamics for Irregularly Sampled Time Series"), which appeared only as a search-result title.
