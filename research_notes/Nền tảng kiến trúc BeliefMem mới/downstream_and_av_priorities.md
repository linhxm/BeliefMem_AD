# Downstream use of an occlusion memory (prediction, risk, traffic flow) and real-AV system priorities

Scope note: this covers how a per-object occlusion belief (existence probability r + Gaussian-mixture state over motion regimes) can feed trajectory prediction, risk/hazard assessment and traffic-flow control, plus what real AV stacks prioritise. Object-permanence trackers, filter theory, SSMs and generic benchmarks are covered by other researchers. State of knowledge: December 2026. Most sources were read at abstract / search-summary level; where only a search summary was available this is flagged. "Inference" bullets are my own judgement.

## Q1. Motion forecasting with occluded or partially observed agents, and end-to-end perception-to-prediction

### Takeaway
There is solid evidence that upstream tracking errors and gaps damage forecasting a lot, by up to an order of magnitude versus ground-truth histories, and that models which keep track or perception uncertainty in the loop recover a large share of that loss (34% to 60%, up to 88% in hard cases). Almost no work feeds a calibrated existence-plus-mixture belief for currently hidden agents into a forecaster. That gap is both open and measurable on nuScenes with the existing metrics (minADE/FDE, MR, EPA).

### Cited Findings
**How much tracking and history quality matter for prediction**
- MTP (Weng, Ivanovic, Pavone): forecasters that take tracked trajectories as input can drop sharply in performance, "even order of magnitude", compared with ground-truth past trajectories. Reasoning over multiple tracking hypotheses improves prediction by up to 34.2% on nuScenes over the single-hypothesis tracking-then-prediction pipeline (KITTI and nuScenes). — [arXiv 2110.09481](https://arxiv.org/abs/2110.09481) (search summary)
- "Whose Track Is It Anyway?" (Weng et al., CVPR 2022) predicts directly from detections plus cross-frame affinity matrices instead of committed tracklets. It reports up to 60.2% lower overall prediction error than tracklet-input pipelines, and up to 88.2% lower in hard scenarios with tracking errors. Paperswithcode lists 88.6%, a minor conflict. — [NVIDIA research page](https://research.nvidia.com/labs/avg/publication/weng.ivanovic.etal.cvpr2022); [paperswithcode](https://astro.paperswithcode.com/paper/whose-track-is-it-anyway-improving-robustness)
- PnPNet (Liang et al., Uber ATG, CVPR 2020) puts tracking inside the end-to-end perception-and-prediction loop and uses trajectory-level features. It reports more complete trajectories (fewer ID switches and fragments), "quicker occlusion recovery" (shorter track-initialisation and gap durations) and better forecasts on nuScenes and ATG4D. The evaluation explicitly includes "totally occluded objects". In its ablation, longer track memory (T=16) leaves perception similar but improves prediction. — [arXiv 2005.14711](https://arxiv.org/abs/2005.14711); [CVPR paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Liang_PnPNet_End-to-End_Perception_and_Prediction_With_Tracking_in_the_Loop_CVPR_2020_paper.html) (search summary; numeric tables not checked)
- Propagating State Uncertainty Through Trajectory Forecasting (Ivanovic, Lin, Shrivastava, Chakravarty, Pavone; ICRA 2022): most forecasters take only the most-likely upstream state, which makes them overconfident. Simply adding uncertainty as an input is not enough because of "structural pitfalls" in how generative forecasters are trained. They add a statistical-distance loss so that predicted uncertainty matches upstream perception uncertainty, and get more calibrated predictions on simulated and large real-world data. — [arXiv 2110.03267](https://arxiv.org/abs/2110.03267); [NVIDIA page](https://research.nvidia.com/publication/2022-05_propagating-state-uncertainty-through-trajectory-forecasting)

**Forecasting with corrupted, hidden or incomplete histories**
- ObsBridge (Wang et al., arXiv, 24 Nov 2026, no venue yet) targets ego-view pedestrian forecasting where "occlusion, limited visibility, and tracking errors corrupt observed motion histories". It uses a frozen history-recovery estimator that takes visibility states as input, plus a curriculum that gradually swaps clean teacher histories for recovered ones (so the predictor adapts to imperfect recovery), plus a residual adapter that re-injects the raw observation evidence. It reports −6.5% minADE@20 and −8.7% minFDE@20 versus prior SOTA on EgoTraj-TBD. It also argues that predictors trained on clean histories are fragile at deployment. — [arXiv 2611.32447](https://arxiv.org/abs/2611.32447)
- Cooperative Probabilistic Trajectory Forecasting under Occlusion (arXiv 2312.03296) estimates an occluded pedestrian's state in the ego frame using relative pose shared by connected agents, then forecasts probabilistically. It reports results close to the no-occlusion ground-truth case. — [arXiv 2312.03296](https://arxiv.org/abs/2312.03296) (search summary)
- "Is Anyone There? Learning a Planner Contingent on Perceptual Uncertainty" (Packer, Rhinehart et al., PMLR vol. 205) learns a predictive model over the possible existence, intentions and positions of unobserved agents, and uses it for contingency planning. The headline: the method reaches optimal closed-loop performance, while baselines that ignore possibly-hidden agents are either over- or under-confident. Venue conflict: the search summary says "CoRL 2023", but PMLR 205 is the CoRL 2022 proceedings, to my knowledge. — [PMLR](https://proceedings.mlr.press/v205/packer23a.html); [U. Toronto page](https://leaf.utias.utoronto.ca/publication/packer-2023-anyone/)
- Qiu and Fridovich-Keil infer occluded-agent behaviour in dynamic games using two hypotheses (occluded agent exists or not), validated by Monte Carlo simulation. — [arXiv 2303.09744](https://arxiv.org/abs/2303.09744v3) (search summary)
- A secondary source claims an occlusion-aware prediction method cut endpoint error for occluded agents by 25%, but it does not clearly identify the method. It also argues that a perception interface passing only one position and velocity per object cannot represent occlusion ambiguity. Unverified. — [drpress FCIS](https://drpress.org/ojs/index.php/fcis/article/download/35594/34767)

**End-to-end stacks (how they handle hidden agents, speed, metrics)**
- ViP3D (Gu et al., CVPR 2023) runs camera-only end-to-end prediction via persistent 3D agent queries. It introduced EPA (End-to-end Prediction Accuracy) because minADE/minFDE match predictions to ground truth and ignore false positives. EPA bipartite-matches predicted to GT agents with a 2.0 m current-position cutoff, scores hits minus a false-positive penalty, normalises by the GT count and averages over classes. Official repo reference (R50, 3 frames): minADE 1.47, minFDE 2.21, MR 0.237, EPA 0.245, AMOTA 0.291. — [arXiv 2208.01582](https://arxiv.org/pdf/2208.01582); [GitHub](https://github.com/Tsinghua-MARS-Lab/ViP3D)
- SparseDrive (2024): SparseDrive-S runs at 9.0 FPS versus UniAD's 1.8 FPS on nuScenes (5.0× faster). A community results table lists VAD at 4.5 FPS. Open-loop average collision rates are UniAD ≈0.61%, VAD ≈0.21%, SparseDrive-S 0.08%, SparseDrive-B 0.06%. The authors later found a bug in their collision-rate code, so released-code numbers differ from the paper, and FPS was measured on different GPUs across papers. — [arXiv 2405.19620](https://arxiv.org/html/2405.19620v2); [gitee mirror of README](https://gitee.com/shual/SparseDrive); [arXiv 2409.18341](https://arxiv.org/pdf/2409.18341)
- UniAD's reported numbers depend on the protocol: about 1.03 m average L2 and 0.77% average collision in one comparison. UniAD drops pedestrians from the GT occupancy used for collision checks, which lowers its collision rate. UniAD and VAD also aggregate over frames differently (latest-plus-max versus average). — [arXiv 2409.18341](https://arxiv.org/pdf/2409.18341); [UncAD arXiv 2504.12826](https://arxiv.org/html/2504.12826v1)
- "Rethinking the Open-Loop Evaluation of End-to-End AD in nuScenes" (arXiv 2305.10430) is widely cited for showing that nuScenes open-loop L2 and collision metrics are unreliable for judging planners (AD-MLP baseline). — [arXiv 2305.10430](https://arxiv.org/pdf/2305.10430) (seen in search results; not opened)
- UncAD adds online map uncertainty to end-to-end planners and reports up to 26% lower collision rate and up to 42% fewer drivable-area conflicts. This is a precedent that feeding calibrated upstream uncertainty into an end-to-end planner helps. — [arXiv 2504.12826](https://arxiv.org/html/2504.12826v1) (search summary)
- MomADv2 (Song et al., 2026) addresses temporal planning memory that "may become invalid and mislead decisions when the driving command changes". It uses a selective state-space memory query plus a flow-matching residual refiner. It reports 15.6% lower average collision rate than MomAD at 6 s horizons, evaluated on NAVSIM, Bench2Drive and nuScenes. This is planning-query memory, not object memory. — [arXiv 2608.23405](https://arxiv.org/abs/2608.23405)

**Benchmark metrics**
- Argoverse 2 ranks entries by brier-minFDE, which adds (1−p)² for the chosen mode's probability. Miss rate counts sequences whose error exceeds a threshold. A NeurIPS 2026 paper argues the Brier term can be driven to zero without estimating any probability, so "the probability term ... is not a calibration score". — [TENET ar5iv](https://ar5iv.arxiv.org/html/2207.00170); [NeurIPS 2026](https://neurips.cc/virtual/2026/178385)
- Waymo Open Motion ranks by Soft mAP averaged over 3, 5 and 8 s and over object types, with miss rate as a secondary metric. — [Waymo challenge 2024](https://waymo.com/open/challenges/2024/motion-prediction/)

### Inferences
- The strongest measurable hook for BeliefMem is the gap MTP and Whose-Track document: forecasting from real tracks is far worse than from ground-truth histories. A memory that bridges occlusion gaps (fills history during hiding, keeps the same ID at reappearance, and reports a calibrated r) attacks exactly that gap. A clean nuScenes experiment: CenterPoint tracks → {no memory, baseline tracker coast, BeliefMem} → the same lightweight forecaster. Report minADE/FDE/MR on the subset of agents with an occlusion gap in their history, plus EPA, which rewards correct existence and penalises ghosts and therefore directly uses r.
- Ivanovic et al. warn that naively appending uncertainty as an input does not propagate it. BeliefMem's mixture should be used either through sampling or moment-matching into the forecaster, or through a distribution-matching loss. Otherwise calibration gains upstream may vanish downstream.
- End-to-end stacks (UniAD, VAD, SparseDrive) keep agent queries but expose no explicit, calibrated existence for hidden agents. A BeliefMem-style module could be framed as a drop-in "interpretable agent memory" for query-based stacks. Proving it there needs GPUs (camera BEV backbones).

### Gaps
- No paper found that evaluates forecasting specifically on currently fully-hidden agents on nuScenes with a calibrated existence probability. This looks open, but I could not exhaustively verify it.
- PnPNet's exact occlusion-recovery and prediction numbers, and Packer et al.'s tables, were not read.
- No source found reporting minADE/FDE stratified by "history contained an occlusion gap" on public leaderboards.

## Q2. Risk and hazard prediction under occlusion

### Takeaway
Occlusion-aware risk work spans three styles: worst-case or set-based (RSS, Koschi & Althoff), probabilistic phantom agents (reachability with distributions), and learned risk maps. The central trade-off is safety (collision rate) versus over-conservatism (traversal time, freezing). Existing phantom-agent methods mostly use a heuristic or implicit existence prior rather than a learned, calibrated one, and that is where a calibrated r could pay off. The evaluations are mostly custom CARLA scenarios or WOMD with TTC metrics, not a standard occlusion leaderboard.

### Cited Findings
- Park et al. (IEEE RA-L 2023, "Occlusion-aware Risk Assessment and Driving Strategy ... Simplified Reachability Quantification"):
  - **Phantom-agent model.** Phantom vehicles stay on lanes with any speed uniform on [0, v_max] and uniform position along the occluded lane segment. Lateral offset is Gaussian. Phantom pedestrians walk straight toward the route.
  - **Existence.** One phantom vehicle is assumed per phantom-vehicle set, with no explicit existence probability. Risk scales with the occluded segment length as a proxy.
  - **Policy.** Risk is mapped to a speed limit.
  - **Setup.** CARLA, five scenarios × 500 randomised runs, plus a real-vehicle test of two of them.
  - **Results versus no occlusion awareness.** Collision rate up to 6.14× lower and discomfort up to 5.03× lower, but traversal 1.48× longer.
  - **Results versus the over-approximation baseline (Koschi & Althoff).** Up to 1.58× faster traversal, with a collision rate 0.4 percentage points higher. Scenario 1: proposed 6.00% collision / 20.63 s / 0% freeze; no-awareness 15.80% / 14.22 s; over-approximation 0% / 31.54 s / 70% freeze.
  - **Compute.** About 1.3 to 2.7 ms per step, versus 19 to 40 ms for the particle-based method of Yu et al. — [arXiv 2306.07004](https://arxiv.org/html/2306.07004v4)
- Prior lines cited by Park et al.:
  - Yu et al. 2019 (sampling hidden-vehicle positions) and Yu et al. 2020 (backward reachable sets of forward-reachable particles).
  - Koschi & Althoff, set-based prediction under occlusion and traffic rules.
  - Orzechowski et al., set-based safety verification.
  - Althoff & Magdici, set-based prediction on arbitrary road networks.
  - Over-approximation treats every phantom as certainly present, a special case of the probabilistic method. — [arXiv 2306.07004](https://arxiv.org/html/2306.07004v4)
- Bidirectional reachability (forward plus backward) locates risk-inducing agents and regions under occlusion at urban intersections. — [arXiv 1909.08059](https://arxiv.org/pdf/1909.08059) (search summary)
- Learned Unified Risk Map (Jia et al., IEEE RA-L, arXiv May 2026) argues that reachability methods overestimate risk by considering all reachable states, while trajectory predictors fail under high occlusion uncertainty. It learns a spatiotemporal "traffic-flow risk + collision risk" map, uses a diffusion generator for adversarial occluded scenarios, and evaluates on the Waymo Open Motion Dataset with min TTC and average TTC. It reports improvements of 0.78× (min TTC) and 1.67× (avg TTC) over the SOTA occlusion-aware baseline, as worded in the abstract. — [arXiv 2605.22189](https://arxiv.org/abs/2605.22189)
- Mobileye RSS: rule 4 builds a "visibility area" and computes a "reasonable worst case" so the vehicle anticipates pedestrians emerging from blind spots, for example by giving parked cars a wider berth or slowing in low-visibility areas. Mobileye argues worst-case reasoning "removes the need to estimate road user intentions" and that its worst-case calculations are open and could be approved by regulators. — [Mobileye RSS page](https://www.mobileye.com/responsibility-sensitive-safety/); [Mobileye blog on pedestrian safety](https://www.mobileye.com/blog/avs-and-the-drive-for-pedestrian-safety/); [RSS paper arXiv 1708.06374](https://arxiv.org/pdf/1708.06374v6)
- TU Braunschweig (Gassmann, 2022 workshop) derives "reasonably foreseeable worst-case assumptions" for occluded road users within RSS. — [slides PDF](https://www.tu-braunschweig.de/fileadmin/Redaktionsgruppen/Institute_Fakultaet_5/EVSAV/BerndGassmann_Handling_residual_risk_in_traffic_situations_with_occluded_road_users.pdf)
- Pad-AI (arXiv 2409.17618) learns occlusion-aware decisions via active perception and reports 37%, 46% and 77% lower collision rates than an EMP baseline that ignores occlusion uncertainty, across its scenarios. — [arXiv 2409.17618](https://arxiv.org/pdf/2409.17618) (search summary)
- "Safe Driving in Occluded Environments" (2025) proposes a probabilistic safety certificate that keeps "latent risk" from potential hidden road users within tolerance. — [arXiv 2510.13114](https://arxiv.org/pdf/2510.13114) (search summary)
- Integrating occlusion awareness in urban motion prediction (2024) notes that ignoring occlusions is hazardous and that some occlusion-aware methods become overly conservative. — [arXiv 2406.19798](https://arxiv.org/pdf/2406.19798) (search summary)
- Waymo-assigned patents describe estimating the probability that an object is hidden in an occluded region and planning a safe trajectory accordingly. Patents may not reflect deployed systems. — [US 12397780](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12397780)

**Closed-loop metrics and benchmarks**
- **NAVSIM PDMS** = NC × DAC × (5·TTC + 5·EP + 2·Comfort)/12.
  - NC (no at-fault collision) gives 0.5 for collisions with static objects.
  - DAC (drivable-area compliance) is binary.
  - EP (ego progress) is measured against the PDM-Closed upper bound.
  - Scoring follows a 4 s non-reactive simulation with an LQR-tracked ego, while other agents replay their logged futures.
  - The TTC threshold differs across write-ups (<1 s versus >0.9 s), so check the devkit.
  — [NAVSIM arXiv 2406.15349](https://arxiv.org/pdf/2406.15349); [PDMS metrics doc](https://huggingface.co/XDimLab/ICCV2025-RealADSim-ClosedLoop-SubmissionDemo/blob/main/docs/metrics.md)
- **Bench2Drive** has 220 short routes (about 150 m) in CARLA, each with one safety-critical scenario. Its 44 scenarios are grouped into 5 skills: merging, overtaking, emergency brake, give way, traffic sign. It reports Driving Score (route completion × infraction penalties), Success Rate and per-skill scores. One critique: models see Town 12 during training, so it acts more like a "training" benchmark. — [arXiv 2406.03877](https://arxiv.org/html/2406.03877v3); [critique in arXiv 2505.15111](https://arxiv.org/pdf/2505.15111)
- **nuPlan.** "Parting with Misconceptions about Learning-based Vehicle Motion Planning" (Dauner, Hallgarten, Geiger, Chitta; CoRL 2023) found that open-loop ego-forecasting and closed-loop planning in nuPlan are "fundamentally misaligned". Simple rule-based priors such as centerline selection help a lot, and their "extremely simple and efficient planner" won the nuPlan 2023 challenge. — [arXiv 2306.07962](https://arxiv.org/abs/2306.07962)

### Inferences
- **Where a calibrated r fits.** Park et al. assume exactly one phantom per occluded segment. Over-approximation assumes certain presence. RSS assumes the reasonable worst case. None uses a learned, calibrated per-object existence probability for previously seen, now-hidden objects. BeliefMem's niche: for an object that was seen and then disappeared, replace the generic phantom with a tracked belief (r, regime mixture). Generic phantoms stay for never-seen space. The expected effect is less over-conservatism (fewer freezes, shorter traversal) at equal collision rate, which is precisely the trade-off Park's tables quantify.
- **Collision probability.** A Gaussian mixture × r gives a closed-form or cheap-sampling collision probability against the ego's swept path. This is millisecond-level compute, in line with Park's 1 to 3 ms, so it stays real-time.
- **Benchmark fit.** NAVSIM is non-reactive and replays logged agents. An occluded agent that later appears is in the log, so a planner that benefits from remembering it could show TTC/NC gains. The ground-truth-perception variants of planners, though, already "see" everything, so the evaluation would need to feed planners detections plus memory rather than GT. That setup is non-standard.

### Gaps
- I found no standard public benchmark with a leaderboard specifically for occluded-pedestrian or phantom-agent risk. Most evaluations are custom CARLA scenarios or WOMD with TTC.
- Hardware and runtime requirements of Bench2Drive/CARLA and full NAVSIM evaluations were not found in sources.
- RSS's exact occlusion formulas and parameters were not retrieved.

## Q3. Traffic-flow control and cooperative (V2X / RSU) perception

### Takeaway
V2X datasets, especially DAIR-V2X / V2X-Seq, keep track IDs through full occlusion and already show that infrastructure views raise recall of occluded objects. Signal-control research has studied "partial detection" for years, but it models missing vehicles via connected-vehicle penetration rates, not via calibrated per-object existence beliefs. Linking an occlusion memory to flow control is largely unexplored and would be judged on simulator metrics (delay, queue length).

### Cited Findings
- **V2X-Seq** (CVPR 2023) extends DAIR-V2X with track IDs. It is split into a sequential perception set (SPD) and a trajectory-forecasting set, and is described as the first large-scale sequential V2X dataset. SPD is about 15,000 frames at 10 Hz across 95 scenarios, with tasks of detection, tracking and trajectory prediction. — [CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Yu_V2X-Seq_A_Large-Scale_Sequential_Dataset_for_Vehicle-Infrastructure_Cooperative_Perception_and_CVPR_2023_paper.pdf); [arXiv 2305.05938](https://arxiv.org/pdf/2305.05938); [survey arXiv 2404.14022](https://arxiv.org/pdf/2404.14022)
- Annotators keep a unique tracking ID "even when it is completely occluded". — [search summary of V2X-Seq sources](https://arxiv.org/pdf/2305.05938)
- **Collaborative joint perception-and-prediction on DAIR-V2X-Seq** (2026; PointPillars + AB3DMOT + MTR): infrastructure-assisted association before tracking adds detections of hidden objects and mainly improves recall for partially and fully occluded objects. — [arXiv 2608.09541](https://arxiv.org/pdf/2608.09541) (search summary)
- A CVPR 2025 workshop challenge on V2X-Seq-SPD had a cooperative temporal perception track and a cooperative end-to-end planning track, with 30+ teams. — [ICCV 2025W paper](https://openaccess.thecvf.com/content/ICCV2025W/DriveX/papers/Hao_Research_Challenges_and_Progress_in_the_End-to-End_V2X_Cooperative_Autonomous_ICCVW_2025_paper.pdf) (search summary)
- TUMTraf-V2X shows roadside sensors revealing objects hidden behind trucks. — [arXiv 2403.01316](https://arxiv.org/html/2403.01316)
- **Latency in cooperative perception.** One infrastructure-perception study uses Mobileye's 100 ms end-to-end budget and reaches a 57 ms average, with perception about 37 ms and planning about 11 ms; planning scales with vehicle count. AutoCast reports about 80 ms end-to-end and cites 10 fps sensors as the binding constraint. — [arXiv 2207.08930](https://arxiv.org/pdf/2207.08930); [arXiv 2112.14947](https://arxiv.org/pdf/2112.14947)
- **Signal control with partial detection.**
  - RL signal control under partial vehicle detection still cuts waiting time at low detection rates, and improves as the equipped share rises. — [arXiv 1807.01628](https://arxiv.org/abs/1807.01628)
  - DQN signal control with partial detection cites benefits at connected-vehicle penetration as low as 20%. — [arXiv 2109.14337](https://ar5iv.labs.arxiv.org/html/2109.14337)
  - Penetration-rate estimators use, for example, the stop position of the last connected vehicle in a queue. — [HKU PDF](https://hub.hku.hk/bitstream/10722/366520/1/content.pdf)
  - Data-driven estimation of approaching vehicles at unknown penetration rate. — [PMC8703385](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8703385/)
- A CARLA/SUMO co-simulation of cooperative perception with max-pressure signal control reports an "equivalent connected-vehicle penetration rate". It notes that perception-based data misses occluded vehicles, and cites 20 to 30% as the critical penetration for real-time use. Another source puts it at about 10% for adaptive control. — [arXiv 2208.02792](https://arxiv.org/pdf/2208.02792.pdf); [NSF PAR](https://par.nsf.gov/servlets/purl/10634645)

### Inferences
- The most direct, measurable traffic-side use: RSU perception + BeliefMem → vehicle counts and queue estimates that include occluded vehicles, weighted by r → signal controller (max-pressure or actuated) in SUMO. Metrics would be delay, queue length and throughput versus a detections-only controller. Arxiv 2208.02792 explicitly names occluded vehicles as a loss in perception-based counting. SUMO runs on CPU (general knowledge; not sourced here), so this is CPU-feasible.
- Calibrated r matters here mainly as expected counts (Σ r). Miscalibration biases queue estimates, which is a clean, testable link between calibration and downstream flow metrics.
- V2X-Seq's ID-through-occlusion labels make it a natural dataset to evaluate whether a memory keeps identities through full occlusion. Note, though, that BeliefMem is trained on nuScenes with CenterPoint, so domain transfer to DAIR-V2X sensors would be extra work.

### Gaps
- I found no study combining calibrated per-object existence beliefs with signal control or intersection management.
- I found no occlusion-specific leaderboard metric on V2X-Seq.
- OPV2V and V2V4Real details were not retrieved in this pass.

## Q4. System priorities for real AVs: latency, compute, safety standards, interpretability

### Takeaway
The commonly cited envelope is a 100 ms end-to-end reaction budget at 10 Hz or more, judged by tail latency (99th to 99.99th percentile), not the mean. Perception takes most of that budget. Research end-to-end models run at about 2 to 9 FPS on GPUs, below 10 Hz. The standards (ISO 21448 SOTIF, UL 4600) are goal-based. They require arguing about perception limitations and triggering conditions such as occlusion, and about existence uncertainty (missed and ghost objects), but they do not prescribe a method. So a small, interpretable, calibrated module has a clear role. No source found ranks "lightweight" against "calibrated uncertainty" directly. Real-time is a hard constraint, while calibration and interpretability are what make a safety case arguable.

### Cited Findings
- Lin et al., "The Architectural Implications of Autonomous Driving: Constraints and Acceleration" (ASPLOS 2018):
  - An AD system should process traffic within 100 ms latency at a rate of at least once every 100 ms.
  - Performance should be judged by tail latency (99th or 99.99th percentile), not averages.
  - Under that target, CPUs were ruled out for detection and tracking, and accelerators cut tail latency by 169× (GPU), 10× (FPGA) and 93× (ASIC).
  - Lowest tail latency came from a GPU for detection plus ASICs for tracking and localisation.
  - GPUs draw a lot of power. — [blog summary (acolyer)](https://blog.acolyer.org/2018/04/20/the-architectural-implications-of-autonomous-driving-constraints-and-acceleration/); [paper PDF mirror](https://people.computing.clemson.edu/%7Ejmarty/projects/lowLatencyNetworking/papers/EmergingApplicationSystems/AutonomousVehicles/AutonomousCarConstraints.pdf); [researchr](https://researchr.org/publication/LinZHSHTM18). Sources conflict slightly on the FPGA claim; verify against the ACM text.
- A 100 ms end-to-end budget attributed to Mobileye. Measured: 57 ms average, with perception about 37 ms as the dominant share. — [arXiv 2207.08930](https://arxiv.org/pdf/2207.08930)
- A modular diffusion planner fits a 100 ms CPU planning cycle, while the monolithic variant exceeds 119 ms. — [arXiv 2603.01023](https://arxiv.org/pdf/2603.01023) (search summary)
- SlackDrive argues that the compute available in a fixed control period varies at runtime, so the model should choose its compute budget per inference. — [arXiv 2609.28064](https://arxiv.org/pdf/2609.28064) (search summary)
- Patent examples allocate about 25 ms each to perception, prediction and planning. These are illustrative, not measured. — [USPTO 11194939](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11194939)
- End-to-end research stacks: UniAD 1.8 FPS, VAD 4.5 FPS, SparseDrive-S 9.0 FPS, all on GPUs, with the GPU model differing between papers. — [arXiv 2405.19620](https://arxiv.org/html/2405.19620v2); [gitee](https://gitee.com/shual/SparseDrive); [arXiv 2409.18341](https://arxiv.org/pdf/2409.18341)
- **ISO 21448 (SOTIF)** gives requirements and recommendations for analysing triggering conditions and performance limitations, with a non-exhaustive list of scenario factors, but no concrete method for discovering new triggering conditions. Occlusion is cited as a factor affecting lidar perception. "Presence of a pedestrian in an occluded area" is given as an example triggering condition, and including occlusion scenarios in ML training data is recommended. — [arXiv 2210.08724](https://ar5iv.labs.arxiv.org/html/2210.08724); [arXiv 2303.04037](https://ar5iv.labs.arxiv.org/html/2303.04037)
- **ISO/PAS 8800** (AI in road vehicles) requires re-evaluating safety considerations for AI-based perception components. — [arXiv 2602.05157](https://arxiv.org/html/2602.05157v1) (search summary)
- **UL 4600** is goal-based. It specifies what a safety case must argue, not which engineering methods to use. Its claims cover sensing, perception and ML in Sections 8.3 to 8.5, without prescribing concrete perception tests. A 2026 paper says ANSI/UL 4600 explicitly identifies DNN challenges (adversarial vulnerability, non-determinism) and covers existence uncertainty, meaning false negatives (missed objects) and false positives (ghosts). — [Koopman 2023 UL 4600 safety case](https://users.ece.cmu.edu/~koopman/pubs/Koopman2023_UL4600_Safety_Case.pdf); [perception-testing review arXiv 2102.08460](https://arxiv.org/pdf/2102.08460); [arXiv 2604.20895](https://arxiv.org/html/2604.20895v1)
- **ISO 26262**: no source retrieved in this pass on what it says about uncertainty or occlusion. It addresses functional safety (E/E faults). Performance limitations of the intended function are the domain of SOTIF (general knowledge; unsourced here).
- **Industry framing.** Mobileye promotes transparent, formal worst-case rules (RSS) whose parameters "can even be approved by regulators", which is an interpretability argument. — [Mobileye RSS](https://www.mobileye.com/responsibility-sensitive-safety/)
- Waymo's public safety methodology (2020; Kusano & Smith 2023, "Building a Credible Case for Safety") frames deployment as absence of unreasonable risk. The retrieved excerpts did not mention occlusion handling. — [NHTSA docket PDF](https://static.nhtsa.gov/odi/inv/2024/INRD-PE24016-19621.pdf) (search result only)

### Inferences
- **Priorities, ordered (my synthesis).**
  1. Bounded worst-case latency inside the roughly 100 ms, 10 Hz loop. This is non-negotiable.
  2. Safety-relevant recall: not losing hidden agents. Existence uncertainty (missed versus ghost) is named in UL 4600 commentary, and occlusion is a canonical SOTIF triggering condition.
  3. Calibration and interpretability: needed to argue the safety case and set thresholds.
  4. Raw accuracy, such as minADE.
- **Where BeliefMem fits.** BeliefMem is a per-object Bayesian or mixture update, which is cheap: about microseconds to milliseconds per object on CPU, my estimate and to be measured. It sits after the GPU detector, so it adds little to the budget, and its outputs (r, regime weights, covariance) are human-readable, which suits UL 4600 and SOTIF argumentation.
- **Lightweight versus calibrated.** The evidence suggests not choosing between them. Latency is a gate (pass or fail at the tail percentile), while calibrated uncertainty is what downstream risk logic and the safety case consume. A paper should report p99 latency per frame together with calibration (ECE or NLL of r and of the state) and downstream safety metrics.

### Gaps
- No primary Waymo, NVIDIA or Mobileye technical document was found stating per-module millisecond budgets or how occluded objects are represented in production.
- The UL 4600 clause text on occlusion was not accessible (paywalled).
- No empirical study was found that directly compares the value of lower latency against better-calibrated uncertainty for safety outcomes.

## Q5. Which downstream task has a public, CPU-feasible benchmark where an occlusion memory could show a large measurable gain?

### Takeaway
My inference: the most CPU-feasible, high-signal choice is nuScenes motion forecasting from CenterPoint tracks with occlusion-stratified metrics plus EPA. That is directly supported by the documented large drop from tracked to ground-truth histories (MTP, Whose-Track). Second is SUMO signal control from RSU-style perception. Occlusion-risk evaluation with phantom agents is light on compute but lacks a standard benchmark. Closed-loop end-to-end benchmarks (NAVSIM sensor-based, Bench2Drive/CARLA, UniAD/SparseDrive) need GPUs.

### Cited Findings
- Prediction from real tracks degrades sharply versus ground-truth histories, and better tracking hypotheses or affinities recover 34% to 60%, up to about 88% in hard cases. — [arXiv 2110.09481](https://arxiv.org/abs/2110.09481); [NVIDIA CVPR 2022 page](https://research.nvidia.com/labs/avg/publication/weng.ivanovic.etal.cvpr2022)
- EPA penalises false positives and missed agents, which minADE and minFDE do not. — [ViP3D arXiv 2208.01582](https://arxiv.org/pdf/2208.01582)
- Occlusion-aware risk via reachability runs in about 1.3 to 2.7 ms per step, but is evaluated in custom CARLA scenarios. — [arXiv 2306.07004](https://arxiv.org/html/2306.07004v4)
- NAVSIM is non-reactive and scores 4 s rollouts with PDMS. — [arXiv 2406.15349](https://arxiv.org/pdf/2406.15349)
- Bench2Drive runs closed loop in CARLA. — [arXiv 2406.03877](https://arxiv.org/html/2406.03877v3)
- nuScenes open-loop planning metrics are considered unreliable. — [arXiv 2305.10430](https://arxiv.org/pdf/2305.10430); [arXiv 2306.07962](https://arxiv.org/abs/2306.07962)
- V2X-Seq keeps IDs through full occlusion, and infrastructure views raise occluded-object recall. — [arXiv 2305.05938](https://arxiv.org/pdf/2305.05938); [arXiv 2608.09541](https://arxiv.org/pdf/2608.09541)

### Inferences (all plausibility judgements are mine)
- **Tier A: CPU-feasible, strong expected gain.**
  - **nuScenes prediction (val) from CenterPoint tracks.** Compare a lightweight forecaster (constant-velocity or regime-mixture rollout, or a small MLP/GRU) on {raw tracks, tracker coasting, BeliefMem}. Metrics: minADE/FDE@k, MR, NLL, and EPA, each also on an "occluded-in-history / currently-hidden" stratum. Detections are precomputed, so no GPU is needed for perception.
  - **Expected gain.** Largest on agents that reappear after a gap: ID continuity plus filled history. MTP and Whose-Track suggest double-digit percentage gains are realistic on that stratum. The overall average may move little, because occluded agents are a minority, so stratified reporting is essential.
- **Tier B: CPU-feasible, but you build the evaluation.**
  - **Occlusion-risk assessment.** Compute collision probability or a speed limit from (r, mixture) on nuScenes scenes where an agent re-emerges. Metrics: risk AUROC or Brier score for "hidden agent re-emerges within X m of the ego path", TTC-based alarms, false-alarm rate. This is novel but non-standard, so reviewers may want a closed-loop result.
  - **SUMO signal control** with perception-derived counts including occluded vehicles (Σ r). Metrics: delay, queue, throughput. CPU-only. The link from nuScenes-trained beliefs to intersection RSU geometry needs a synthetic occlusion model.
- **Tier C: needs a GPU or simulator.**
  - **NAVSIM PDMS.** Feasible only if the planner consumes object lists. Sensor-based baselines need a GPU, and the dataset is large (size not verified here).
  - **Bench2Drive / CARLA closed loop.** Needs a GPU for rendering and models.
  - **End-to-end stacks** (UniAD, VAD, SparseDrive, ViP3D retraining). Need GPUs.
  - **V2X-Seq cooperative pipelines.** These need training detectors. A CPU-only route might exist with provided detections or labels, but this is not verified.
- **Recommended "complete project" framing (inference).**
  - BeliefMem → (a) forecasting on nuScenes, as the main quantitative claim → (b) closed-form collision-probability or risk layer with a speed-limit policy (Park-style), compared against phantom-agent and over-approximation baselines in a lightweight 2D replay or simulation, reporting collision rate, traversal time and freeze rate → (c) an optional SUMO traffic-flow demo.
  - Report p99 latency per frame, plus calibration (ECE/NLL) for r and the state, to cover the system-priority axis.

### Gaps
- Not verified: whether NAVSIM or OpenScene provide object-level inputs usable on CPU, and NAVSIM's dataset and compute footprint.
- Not verified: whether DAIR-V2X / V2X-Seq ship baseline detections usable without GPU training.
- No source quantifies what fraction of nuScenes prediction agents have an occlusion gap in their history. This needs to be computed from data.
