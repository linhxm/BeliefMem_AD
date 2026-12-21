# How AD perception handles occluded / temporarily unobserved objects (object permanence, 3D MOT memory, streaming detection memory, occluded agents in prediction/planning)

Scope note: state of knowledge as of Dec 2026. Every source listed was opened in this session, unless it is marked "(search snippet only)". Papers read in full from the PDF: BeyondSight (arXiv 2607.09138) and Liu & Caesar (arXiv 2310.01288). The rest were read from arXiv abstract or HTML pages. "Inferences" are my own reasoning and are not claims made by the sources.

## Q1. Object permanence in AD: PermaTrack, BeyondSight + nuScenes-Permanence, Liu & Caesar offline tracking, follow-ups

### Takeaway
BeyondSight (ECCV 2026) is the strongest and most directly relevant work. It is the first to supervise and evaluate fully unobservable actors on nuScenes (nuScenes-Permanence, mAP_unobs, TPR/FDR_unobs). Its persistence is a learned latent query, not a calibrated belief. Its own numbers show the result is very high false persistence (FDR_unobs 0.85–0.98). The authors name "uncertainty-aware memory" as future work. Liu & Caesar's earlier work shows the official nuScenes devkit penalises recovered occluded boxes. They use an "All-boxes" evaluation instead.

### Cited Findings

**BeyondSight (Papais, Wang, Jain, Rezaei, Waslander; U. Toronto + Qualcomm; accepted ECCV 2026)**: [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- Motivation and statistic: "approximately 30% of actors are fully unobservable at each timestep" in nuScenes, "including many within close proximity to the ego vehicle". Most E2E stacks "implicitly couple actor existence to instantaneous observations". Standard training and evaluation filter GT with zero LiDAR points, "effectively removing fully occluded actors from supervision and evaluation" — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- Formalism: observability o_t^i ≈ 𝟙(n_pts > 0), counting LiDAR and radar returns. Object permanence means: if o_t^i = 0 and the actor was observed at some t' < t, then a representation r_t^i must exist in R_t — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- Mechanism: built on SparseDrive, a camera-only sparse-query E2E model whose Sparse4D-style detection head has 900 anchors. Actor queries are updated in three "filtering-inspired" stages:
  - The Temporal Prior Decoder D_prior(q_{t-1}) does not use image features. It fuses historical detection queries with motion-predicted queries through an MLP and then applies query self-attention.
  - The Observation Decoder D_obs(F_t, q_prior) is the standard SparseDrive decoder and is supervised only on observable GT.
  - The Posterior Fusion Decoder keeps, "for each actor", whichever proposal has the higher classification confidence and then refines it.
  - The posterior also predicts an observability state ô, trained with BCE.
  - Loss: L'_det = L_det(G_all) + λ_obs·L_obs (λ_obs = 1). Motion loss is extended to all actors, observable and unobservable.
  - Source: [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- The authors state explicitly that "prior, observation, and posterior… denote learned latent query representations… rather than calibrated probability distributions" — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- The baseline head itself already has memory: "temporal attention over up to 600 propagated instances with confidence decay". The motion module keeps an InstanceQueue of the top-50 agents over 4 frames — [arXiv 2607.09138, supp. A](https://arxiv.org/abs/2607.09138)
- **nuScenes-Permanence construction:** nuScenes annotations are extended from 932k to 1.33M boxes (+30%). The added boxes, as shares of all 1.33M boxes:
  - Retained zero-point GT boxes: 266k (20%). These are real human annotations that the devkit normally drops.
  - Interpolated gap states: 11k (1%), using a CTRA model in SE(2) constrained by both endpoints.
  - Extrapolated terminal states: 119k (9%). These cover actors that never reappear and are produced by a pretrained SparseDrive-derived forecaster (GT boxes and map, 6 s horizon). Stationary or low-confidence cases fall back to kinematic propagation.
  - Each label carries a provenance tag: observable / zero-point / interpolated / extrapolated. The scope is "approximately continuous actor motion"; abrupt hidden manoeuvres are excluded.
  - Source: [arXiv 2607.09138, Sec. 5, supp. C](https://arxiv.org/abs/2607.09138)
- Label quality, from a holdout study that masks observable intervals and reconstructs them. Generated labels: mean L2 0.50 m, P90 1.04 m, BEV IoU 0.77. Extrapolated: 0.56 m / 1.15 m. Error grows with gap length: 0–2 s 0.14 m; 2–4 s 0.52 m; 4–6 s 1.11 m (P90 3.22 m). By class: vehicles 0.73 m (P90 1.92 m), straight-moving 1.09 m, stationary 0.05 m — [arXiv 2607.09138, Table 10](https://arxiv.org/abs/2607.09138)
- **Evaluation protocol:** GT is split into G_obs and G_unobs. Each metric has a target set G and an ignore set I. Predictions are matched to G with standard nuScenes matching. Leftover predictions that match I are removed before FP accumulation, a "symmetric ignore rule". Metrics are mAP_obs / mAP_unobs / mAP_all (and NDS, minADE, EPA for each subset). Matching uses an adaptive threshold d_match = d_nuScenes(ℓ) + d̂_ℓ(v,a,t), which grows with unobserved duration t and is calibrated from the reconstruction errors — [arXiv 2607.09138, Sec. 5.2, supp. D](https://arxiv.org/abs/2607.09138)
- TPR_unobs is "the fraction of unobservable actors that are maintained". FDR_unobs is "the fraction of maintained unobservable predictions that do not match a valid unobservable actor" — [arXiv 2607.09138, supp. B](https://arxiv.org/abs/2607.09138)
- **Main results, nuScenes val, R50, SparseDrive → BeyondSight:**
  - Official protocol: mAP 0.415 → 0.427; NDS 0.526 → 0.536; AMOTA 0.372 → 0.401; minADE 0.610 → 0.610; EPA 0.492 → 0.502; planning L2avg 0.61 → 0.54; CRavg 0.08% → 0.07%.
  - The authors say the persistent model "does not incur additional false positives under the official nuScenes evaluation protocol".
  - Source: [arXiv 2607.09138, Tables 1–2](https://arxiv.org/abs/2607.09138)
- **Permanence results (Table 3):**
  - mAP_unobs 0 → 0.249
  - NDS_unobs 0.255 → 0.306
  - minADE_unobs 0.615 → 0.479
  - EPA_unobs 0 → 0.285
  - mAP_all 0.389 → 0.413
  - mAP_obs 0.415 → 0.421
  - Source: [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- **Ablation (Table 4)** — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138):
  - Trained on standard annotations, every variant has mAP_unobs = 0.000, including the temporal prior alone. So architecture alone gives no permanence; supervision is required.
  - Trained on nuScenes-Permanence, the mAP_unobs progression is:
    - plain SparseDrive: 0.021
    - + temporal prior: 0.126
    - + posterior fusion: 0.194
    - + unobs. supervision: 0.213
    - full: 0.249
  - R101 results (Table 5): mAP_unobs 0.274 and AMOTA 0.501 → 0.539.
- **Occlusion-duration breakdown (Table 8):**

  | Time occluded | mAP_unobs | TPR_unobs | FDR_unobs |
  |---|---|---|---|
  | 0–2 s | 0.307 | 0.62 | 0.85 |
  | 2–4 s | 0.230 | 0.53 | 0.89 |
  | 4–6 s | 0.219 | 0.35 | 0.98 |

  The authors call long-duration occlusion "a key remaining challenge" — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- Planning on a high-occlusion subset: 600 val samples with occluded dynamic agents whose futures come within 12 m of the ego plan over 4 s. SparseDrive gets L2 0.64 / CR 0.163; BeyondSight gets L2 0.56 / CR 0.08 — [arXiv 2607.09138, Sec. 6.4](https://arxiv.org/abs/2607.09138)
- Cost: less than 5% extra parameters; 6.1 → 6.0 FPS on an RTX 3090 — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- **Stated limitations and future work:**
  - Hypotheses "can become stale during long occlusions, leading to false persistence or localization drift".
  - The labels do not capture sudden hidden stops, turns or intent changes.
  - "Future work should explore uncertainty-aware memory, simulation-based unobservable annotations with privileged labels, and multi-observer datasets."
  - Source: [arXiv 2607.09138, Sec. 7](https://arxiv.org/abs/2607.09138)
- Code and data: the project page [beyondsight-eccv.github.io](https://beyondsight-eccv.github.io) links a code repo at [github.com/TRAILab/BeyondSight](https://github.com/TRAILab/BeyondSight). The page gives no release status and no download link for the nuScenes-Permanence labels — [project page](https://beyondsight-eccv.github.io)
- Related works cited by BeyondSight from the same group, as permanence-adjacent trackers: SWTrack (multi-hypothesis sliding-window 3D MOT, ICRA 2024), SCATr (track-query dropout / second-chance assignment, WACV 2026), and ForeSight (streaming joint detection and forecasting with shared memory, ICCV 2025) — [arXiv 2607.09138, refs](https://arxiv.org/abs/2607.09138)

**Offline Tracking with Object Permanence (Liu & Caesar, IEEE IV 2024)**: [arXiv 2310.01288](https://arxiv.org/abs/2310.01288)
- Pipeline:
  - An online tracker (CenterPoint, with intra-class NMS at IoU 0.1).
  - A Re-ID module that matches history tracklets to future tracklets. It combines a motion branch and a vectorised-map (lane-graph) branch: C = 0.5·C_map + 0.5·C_motion, with greedy matching and a 0.9 threshold.
  - A track-completion module that regresses the poses in the gap from time queries [t, t/T], refined with a lane-attention module and a Bi-GRU.
  - It handles vehicles only. It is trained on GT tracks with random "pseudo-occlusions".
  - Source: [arXiv 2310.01288](https://arxiv.org/abs/2310.01288)
- Statement on the devkit: "The standard MOT evaluation on nuScenes could punish the fully occluded predictions since the evaluation code filters out all the GT boxes with no points inside and then linearly interpolates the GT tracks… some of the bounding boxes recovered from occlusion could be regarded as false positives." Their fix is an **"All-boxes setup"** that does not filter any GT boxes — [arXiv 2310.01288](https://arxiv.org/abs/2310.01288)
- Re-ID only, nuScenes **test**, official protocol, vehicle classes, with CenterPoint detections:
  - AMOTA 73.4, AMOTP 0.532, IDS 204.
  - Comparison rows in their table: CenterPoint 69.8 / IDS 340; SimpleTrack 70.0 / 259; ImmortalTracker 70.5 / 155; NEBP 70.8 / 93; 3DMOTFormer++ 72.3 / 210; ShaSTA 73.1 / 185.
  - "The improvement brought by the Re-ID model is upper bound by the number of occlusions."
  - Source: [arXiv 2310.01288, Table I](https://arxiv.org/abs/2310.01288)
- Track completion (val, All-boxes): AMOTA gains of +2.2 (CenterPoint 70.2 → 72.4; IDS 254 → 183), +1.0 (SimpleTrack), +1.0 (VoxelNeXt), +0.6 (ShaSTA). A gap counts as an occlusion when it is >3 m or >1.8 s; shorter gaps are left to devkit linear interpolation — [arXiv 2310.01288, Table II](https://arxiv.org/abs/2310.01288)
- Pseudo-occlusion setup (GT tracklets, 1.5–12.5 s masks):
  - Re-ID association accuracy: CVM 58.7%; map 89.6%; motion 90.1%; motion+map 90.3%.
  - Completion over a 6 s gap: ADE 0.667 m, MR 13.3%, versus 0.814 m / 24.3% for HOME.
  - Source: [arXiv 2310.01288, Tables III–IV](https://arxiv.org/abs/2310.01288)
- Real nuScenes occlusions "only take a relatively small portion of the dataset… and the occlusion duration is typically short". This is why they create pseudo-occlusions. Future work: "unify the Re-ID and track completion modules into an end-to-end model" and add point-cloud geometry affinity — [arXiv 2310.01288](https://arxiv.org/abs/2310.01288)

**PermaTrack (Tokmakov, Li, Burgard, Gaidon; ICCV 2021)**: [arXiv 2103.14258](https://arxiv.org/abs/2103.14258), [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2103.14258)
- Mechanism:
  - Extends CenterTrack to arbitrary-length video with a ConvGRU spatial memory (256 channels, 7×7).
  - A visibility head scores each location as visible or fully occluded. Occluded objects are positives for localisation and negatives for visibility, and only visible boxes are output.
  - Invisible-object supervision comes from the synthetic Parallel Domain (PD) dataset. Real data uses constant-velocity 3D pseudo-labels for occluded objects.
  - Source: [ar5iv 2103.14258](https://ar5iv.labs.arxiv.org/html/2103.14258)
- Results:
  - KITTI test Car: HOTA 78.0, MOTA 91.3 (CenterTrack 73.0 HOTA). Person: 48.6 HOTA (CenterTrack 40.4).
  - PD val track mAP: 62.2 with naive supervision of all objects; 65.9 filtered; 67.0 with 3D CV pseudo-labels; 67.9 with 2D post-processing.
  - MOT17 val (private detections): IDF1 68.2 vs 64.2.
  - Source: [ar5iv 2103.14258](https://ar5iv.labs.arxiv.org/html/2103.14258)
- Limitations:
  - It needs large synthetic data, because KITTI alone is insufficient.
  - Fine-tuning on real data alone erodes the occlusion behaviour.
  - The nuScenes 3D results are "preliminary", owing to the low frame rate and label noise.
  - Partially occluded objects get low initial confidence and are lost.
  - Source: [ar5iv 2103.14258](https://ar5iv.labs.arxiv.org/html/2103.14258)

**Other follow-ups surfaced (search snippet only, not opened):** "Training Object Permanence in World Models" ([arXiv 2609.28654](https://arxiv.org/pdf/2609.28654)) is a permanence benchmark for video world models, not AD tracking. MemoBench ([arXiv 2606.27537](https://arxiv.org/pdf/2606.27537)) is a world-modeling benchmark in changing environments. "Tracking through Containers and Occluders in the Wild" ([arXiv 2305.03052](https://arxiv.org/pdf/2305.03052)) and OPNet ([arXiv 2003.10469](https://arxiv.org/pdf/2003.10469)) are general-vision permanence works. Secondary coverage of BeyondSight on aicerts.ai also mentions Waymo experiments, but the paper itself reports nuScenes only — [search result](https://www.aicerts.ai/news/autonomous-driving-ai-gains-object-permanence-edge/). This looks unreliable.

### Inferences
- **The headline gap for BeliefMem.** BeyondSight already holds the "permanence on nuScenes" position, with an ECCV paper, a benchmark, and E2E planning gains. Its weak spot is quantified in its own Table 8: at a TPR of 0.35–0.62, 85–98% of maintained unobservable hypotheses are false. Its "posterior" is uncalibrated, and the observability head is a plain BCE classifier. A calibrated Bernoulli existence r_t paired with a covariance that grows during occlusion is a direct answer to their stated future work ("uncertainty-aware memory"). It could be measured on their own metrics: FDR_unobs at fixed TPR_unobs, mAP_unobs ranked by existence × detection score, and the per-duration curve. The 4–6 s bin (FDR 0.98) is where a principled existence decay has the most room.
- An IMM covariance also matches their *adaptive matching tolerance*, which grows with occlusion duration. A memory that reports Σ_t could additionally be scored with NLL/coverage against the provenance-tagged labels.
- **Caution on label circularity.** Extrapolated terminal labels (119k; 30% of the added boxes) come from a learned forecaster. Interpolated labels come from CTRA. A memory whose motion prior resembles those generators gets rewarded partly for matching the label generator. The cleanest subset to report is the **zero-point boxes** (266k; 67% of the added boxes). They are human-annotated, so they are real ground truth that the devkit drops. Results should be stratified by provenance tag.
- BeyondSight is camera-only (SparseDrive R50 at 704×256). With LiDAR CenterPoint detections plus a tracker, the official AMOTA has much less headroom: Liu & Caesar's gains are +0.6 to +2.2 AMOTA in All-boxes and are bounded by the number of occlusions. This is consistent with the Poly-MOT plug-in result the user observed.
- Liu & Caesar's "All-boxes setup" and BeyondSight's "symmetric ignore" protocol are two citable precedents for evaluating BeliefMem without the devkit filtering and interpolation artefacts.

### Gaps
- Release status of nuScenes-Permanence labels and of BeyondSight code/weights: the repo URL exists, but I did not open it, so the contents are unconfirmed.
- The exact form of the adaptive tolerance d̂_ℓ(v,a,t): the text was cut off in the extracted supplement.
- The task's "FDR_unobs" exists in BeyondSight only in the supplement (Table 8); it does not appear in the main tables. No overall (unstratified) FDR_unobs or TPR_unobs is reported.
- I found no 2024–2026 LiDAR-based 3D MOT paper that evaluates on fully unobserved (zero-point) GT apart from Liu & Caesar's All-boxes setup. The search was not exhaustive.

## Q2. 3D MOT trackers: missed detections, occlusion, track lifetime, SOTA numbers, and how much comes from occlusion handling

### Takeaway
Leading LiDAR trackers (Poly-MOT, Fast-Poly, MCTrack) handle missed detections with heuristic per-category max-age plus score decay over a Kalman prediction. They output almost none of the coasted boxes, because the nuScenes devkit treats them as FP. Identity errors are already small (IDS about 250–330 against FN about 16–20k on the test set). So occlusion memory moves AMOTA little on LiDAR. Camera and end-to-end trackers have 3–4× more IDS and much lower AMOTA, which leaves more headroom.

### Cited Findings
- **ImmortalTracker** (arXiv 2021): "premature tracklet termination is the main cause of identity switches". Tracklets are never terminated; a plain Kalman filter predicts through occlusion, with no learned parameters. It avoids 96% of vehicle IDS caused by premature termination, and its Waymo test mismatch ratio is at the 0.0001 level, "tens of times lower" than prior work — [arXiv 2111.13672](https://arxiv.org/abs/2111.13672). Waymo test MOTA: ImmortalTracker 60.92 vs CenterPoint 58.67 vs SimpleTrack 60.18 — [MCTrack Table 3, arXiv 2409.16149](https://arxiv.org/html/2409.16149v2)
- **SimpleTrack**: splits 3D MOT into pre-processing, association, motion model, and life-cycle management, and analyses failure cases per component — [arXiv 2111.09621](https://arxiv.org/abs/2111.09621). The abstract page gives no lifecycle numbers.
- **Poly-MOT** (arXiv 2307.16675):
  - Count-based deletion with per-category max-age: bicycle 10, motorcycle 20, bus 10, car 15, trailer 10, truck 20, pedestrian 10 frames.
  - Tracks that are not deleted keep living but are confidence-penalised with α_pun = 0.05 (exponential decay).
  - **Only N_pun = 1 frame of a penalised (predicted) state is written to the output**, and NMS at θ = 0.08 is applied to the outputs.
  - Results: test AMOTA 75.4 / IDS 292 (LargeKernel3D); val 73.1 / 281 (CenterPoint); val 75.2 / 252 (LK3D-L).
  - No ablation isolates the lifecycle components.
  - Source: [arXiv 2307.16675](https://arxiv.org/html/2307.16675)
- **Fast-Poly**: 75.8% AMOTA on nuScenes ("1st on the NuScenes Tracking benchmark" at submission), 63.6% MOTA on Waymo, 34.2 FPS on a personal CPU. Code: github.com/lixiaoyu2000/FastPoly — [arXiv 2403.13443](https://arxiv.org/abs/2403.13443)
- **MCTrack** (Megvii):
  - nuScenes **test** AMOTA 76.3, TP 103,327, FP 19,643, FN 15,996, IDS 242 (LargeKernel3D).
  - KITTI test HOTA 80.78 online and 82.56 offline (VirConv). The text says 82.46, which conflicts with the table.
  - Waymo test MOTA 73.44 (CTRL detections).
  - Lifecycle: "different lifecycles for different categories". Values are deferred to the code, with no ablation.
  - Source: [arXiv 2409.16149](https://arxiv.org/html/2409.16149v2)
- nuScenes **test** leaderboard rows reproduced in MCTrack's Table 2 (AMOTA / IDS):

  | Tracker (detector) | AMOTA | IDS |
  |---|---|---|
  | SimpleTrack (CenterPoint) | 66.8 | 575 |
  | 3DMOTFormer (CenterPoint) | 68.2 | 438 |
  | ShaSTA | 69.6 | 473 |
  | VoxelNeXt | 71.0 | 654 |
  | FocalFormer3D-F | 73.9 | 824 |
  | BEVFusion | 74.1 | 506 |
  | NEBP-V3 | 74.6 | 377 |
  | CAMO-MOT (BEVFusion + FC) | 75.3 | 324 |
  | Poly-MOT | 75.4 | 292 |
  | Fast-Poly | 75.8 | 326 |
  | MCTrack | 76.3 | 242 |
  | ADA-Track (DETR3D, camera, end-to-end) | 45.6 | 834 |

  Source: [arXiv 2409.16149](https://arxiv.org/html/2409.16149v2)
- KITTI car test HOTA, online (MCTrack table): CAMO-MOT 79.95 (IDS 23), LEGO 80.75, MCTrack 80.78. Offline: BiTrack 82.39, MCTrack 82.56 — [arXiv 2409.16149](https://arxiv.org/html/2409.16149v2)
- **PF-Track** (CVPR 2023, camera, end-to-end): "Past reasoning" cross-attends to queries from previous frames. "Future reasoning" predicts trajectories, which lets it maintain "object positions and enables re-association by integrating motion predictions" during long occlusion. It reduces ID switches by about 90% versus prior camera trackers. Code: TRI-ML/PF-Track — [arXiv 2302.03802](https://arxiv.org/abs/2302.03802)
- Newer reported numbers (search snippet only):
  - FutrTrack: 74.7 AMOTA test, camera–LiDAR fusion — [arXiv 2510.19981](https://arxiv.org/pdf/2510.19981v2)
  - LiDAR MOT-DETR: 0.722 LiDAR-only test AMOTA — [arXiv 2505.12753](https://arxiv.org/pdf/2505.12753)
  - IMM-MOT (IMM filter tracker): 73.8 val AMOTA — [arXiv 2502.09672](https://arxiv.org/html/2502.09672v1)
  - JDT3D (LiDAR tracking-by-attention): 0.574 test AMOTA — [arXiv 2407.04926](https://arxiv.org/html/2407.04926v2)
  - ByteTrackV2: first LiDAR method at 70 AMOTA — [arXiv 2303.15334](https://arxiv.org/pdf/2303.15334)
  - GNN-PMB, a Poisson multi-Bernoulli tracker — [arXiv 2206.10255](https://arxiv.org/pdf/2206.10255)
- Liu & Caesar: an offline occlusion Re-ID on top of CenterPoint reaches test AMOTA 73.4, and track completion adds +0.6 to +2.2 AMOTA (All-boxes) — [arXiv 2310.01288](https://arxiv.org/abs/2310.01288)

### Inferences
- **Most leading LiDAR MOT gains do not come from occlusion handling.** For MCTrack on test, IDS = 242 while FN = 15,996 and FP = 19,643. Identity errors are about 1% of total errors, and AMOTA is dominated by detection recall and precision. Poly-MOT's ablations credit pre-processing (score filter + NMS: 68.6/71.8 → 73.1) rather than lifecycle. ImmortalTracker's near-elimination of IDS on Waymo raised MOTA only about 2 points over CenterPoint. This explains why plugging BeliefMem's existence into Poly-MOT did not move AMOTA.
- Poly-MOT outputs only 1 predicted frame per missed track. In effect, SOTA trackers already "optimise against" the devkit's zero-point filtering: coasted boxes beyond one frame mostly count as FP. A permanence-aware memory cannot show value under that protocol by design. This supports moving to All-boxes or observability-conditioned evaluation.
- In the sources read, every LiDAR tracker's track existence is heuristic (max-age counters and fixed exponential score decay). None reports a calibrated existence probability for coasted tracks. RFS trackers (PMB/GNN-PMB, NEBP's belief propagation) do carry Bernoulli existence by construction. I did not open them, so whether they report calibration is unverified.
- Camera and end-to-end trackers sit at AMOTA 0.37–0.65 with IDS around 800–1,000 or more (ADA-Track 834; StreamPETR 1,037, see Q3). A large share of their IDS likely comes from query loss during occlusion, as PF-Track's ~90% reduction suggests. A principled memory would show larger AMOTA and IDS gains there than in LiDAR tracking-by-detection.

### Gaps
- I did not open the CAMO-MOT, 3DMOTFormer, MUTR3D, DQTrack, ADA-Track or SimpleTrack full texts, so their per-component occlusion ablations are not covered here.
- There is no current (Dec 2026) official nuScenes leaderboard snapshot; the search did not return one. HOTA on nuScenes and Waymo is not covered.
- None of the sources read provides an occlusion-stratified MOT metric (for example IDS split by gap length) for LiDAR trackers.

## Q3. Streaming / temporal detectors with memory (StreamPETR, Sparse4D v3, QTNet, SOLOFusion): handling of occluded objects, effects, cost

### Takeaway
Query-propagation detectors keep a short, score-ranked FIFO memory. StreamPETR uses 4 frames × top-256 queries; the Sparse4D/SparseDrive head propagates up to 600 instances with confidence decay. This memory is designed to improve current-frame detection and tracking, not to represent unobservable objects. Objects whose score drops while occluded fall out of the top-K. BeyondSight showed that this memory by itself gives mAP_unobs = 0.

### Cited Findings
- **StreamPETR** (ICCV 2023):
  - Memory queue of N = 4 frames × K = 256 objects, FIFO. Each frame pushes the **top-K foreground queries by classification score**, with time interval, embedding, centre, velocity and ego pose. "2 frames… already saturate accuracy"; 4 frames are used to reduce forgetting.
  - Motion-aware layer norm encodes ego motion, Δt and velocity. Explicit motion compensation alone did nothing (0.378 → 0.380 mAP); MLN with time and velocity reached 0.402.
  - Results:
    - nuScenes val R50: 43.2 mAP / 54.0 NDS at 27.1 FPS.
    - Test ViT-L: 62.0 mAP / 67.6 NDS.
    - Tracking test: AMOTA 65.3, AMOTP 0.876, recall 73.3, IDS 1,037.
    - Lightweight variant is about 1.8× faster than SOLOFusion.
  - Memory cost is negligible: 0 → 4 frames moves FPS from 27.7 to 27.1.
  - The paper motivates temporal fusion by occluded objects but does not describe handling objects that leave view or stay occluded. Its failure cases are distant FPs and duplicates.
  - Source: [arXiv 2303.11926](https://arxiv.org/html/2303.11926)
- **Sparse4D v3**:
  - Adds temporal instance denoising, quality estimation and decoupled attention, and assigns track IDs at inference with no tracking-specific training.
  - With R50 it gains +3.0 mAP / +2.2 NDS / +7.6 AMOTA, reaching 46.9 / 56.1 / 49.0. Its best model reaches 71.9 NDS and 67.7 AMOTA on nuScenes.
  - Source: [arXiv 2311.11722](https://arxiv.org/abs/2311.11722) (via search summary of the abstract)
- SparseDrive's Sparse4D-style head uses "temporal attention over up to 600 propagated instances with confidence decay". Trained on standard annotations, it scores mAP_unobs = 0.000 even with an added temporal-prior decoder — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- BeyondSight's related-work assessment: in streaming and query-propagation methods, "query survival is still largely driven by recent observations and evaluation is typically defined only where ground truth remains observable" — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)

### Inferences
- In StreamPETR, Sparse4D and SparseDrive, memory retention is a function of classification score (top-K, confidence decay). That score is trained against observable-only GT, so an occluded object's score is pushed down and the object is evicted. This is a structural reason why "memory" in streaming detectors does not equal permanence.
- A calibrated existence variable could replace the top-K score as the retention criterion. This would be a principled, cheap change, since memory cost here is about 0.6 FPS.

### Gaps
- QTNet and SOLOFusion full papers were not opened. I have no sourced statement on how they treat occluded or out-of-view objects, or what they cost; only StreamPETR's relative-speed claim versus SOLOFusion is sourced.
- Sparse4D v3's handling of disappearing instances (decay rate, number of frames kept) was not read from the primary text.

## Q4. Occluded-agent reasoning in motion forecasting and planning

### Takeaway
Two separate lines exist. (a) Forecasting from incomplete or noisy history (history recovery or imputation), mostly evaluated by masking or simulating missing points. (b) Planning with phantom or hidden agents in occluded regions, using reachability, POMDP or learned occlusion models, where the recurring tension is worst-case conservatism. Neither line is coupled to a tracked-object memory with calibrated existence. BeyondSight's high-occlusion planning subset is the only E2E benchmark number found.

### Cited Findings
- BeyondSight extends motion supervision to unobservable actors. minADE_unobs improves from 0.615 to 0.479 and EPA_unobs from 0 to 0.285. On the high-occlusion planning subset, collision rate falls from 0.163 to 0.08 — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- Forecasting with missing history (search snippet only):
  - **RMP-YOLO** adds a history-recovery stage to MTR and placed 3rd in the Waymo Motion Prediction Challenge 2024. It notes that agents with flawed observations are usually excluded from both training and evaluation — [arXiv 2409.11696](https://arxiv.org/html/2409.11696v1)
  - **Target-driven Self-Distillation** is a plug-in for partially observed trajectories — [arXiv 2501.16767](https://arxiv.org/html/2501.16767v2)
  - **GC-VRNN** jointly imputes and predicts, with Vehicle-TIP, Basketball-TIP and Football-TIP benchmarks — [arXiv 2303.16005](https://www.arxiv.org/pdf/2303.16005)
  - **TrajImpute** is a pedestrian missing-coordinate dataset — [arXiv 2411.00174](https://arxiv.org/html/2411.00174v1)
  - **HiMAP** recovers history from per-frame occupancy without relying on track IDs, and argues that most forecasters assume reliable tracking — [arXiv 2602.17231](https://www.arxiv.org/pdf/2602.17231)
  - **OcclusionFormer** (TU Delft thesis) uses an occlusion simulator plus an occlusion-map input — [TU Delft repository](https://repository.tudelft.nl/record/uuid:a168eb7b-fc6b-475f-9280-934d1dbc54cd)
- Phantom and hidden agents in planning (search snippet only):
  - "From Shadows to Safety" (Moller et al., 2025) models diverse phantom agents with sequential reasoning over occluded areas — [arXiv 2504.01408](https://arxiv.org/abs/2504.01408v1)
  - Park et al. (RA-L 2023) do occlusion-aware risk assessment using reachability of phantom agents, and set the speed limit from phantom risk — [arXiv 2306.07004](https://arxiv.org/pdf/2306.07004)
  - BiVO (Christianos et al., 2022) learns an occlusion model integrated into planning, and notes that worst-case bounds give "prohibitively conservative plans" — [arXiv 2210.14584](https://ar5iv.labs.arxiv.org/html/2210.14584)
  - "Don't double it: Efficient Agent Prediction in Occlusions" (2026) — [arXiv 2601.21504](https://arxiv.org/pdf/2601.21504)

### Inferences
- Phantom-agent planners reason about **never-seen** agents in occluded regions. Object permanence is about **previously-seen** agents. A belief memory sits between the two, giving a per-object existence plus state distribution for previously-seen agents that planners could consume in place of worst-case phantoms for those agents. That is a measurable planning-level claim: collision rate or L2 on occlusion subsets, à la BeyondSight Sec. 6.4.
- Robust-forecasting work evaluates by artificially masking history. BeliefMem's coasted state and covariance could be fed to a forecaster as an imputed history, scored with minADE_unobs / EPA_unobs on nuScenes-Permanence.

### Gaps
- None of the forecasting or planning papers above was opened in full. Their numbers, datasets and limitations are unverified here.
- I found no standard public benchmark for forecasting under occlusion on nuScenes or Waymo beyond these ad-hoc masking protocols and BeyondSight's subset.

## Q5. Cross-cutting: explicit calibrated existence / uncertainty for unseen objects, stated open problems, and where a principled memory could make a large measurable difference

### Takeaway
None of the AD works read here outputs a calibrated existence probability for unobserved objects:
- PermaTrack: a visibility head, but invisible boxes are not output.
- BeyondSight: an observability BCE head and a latent "posterior" that the authors explicitly call uncalibrated.
- Poly-MOT, MCTrack: heuristic max-age and score decay.
- ImmortalTracker: never deletes.
- StreamPETR, Sparse4D: score-ranked FIFO.

The open problems the authors list are stale or false persistence in long occlusions, abrupt hidden manoeuvres, label quality for unobserved intervals, and "uncertainty-aware memory". The best place for a measurable contribution is nuScenes-Permanence-style evaluation (FDR/TPR_unobs by duration, mAP_unobs, planning on occlusion subsets), not official AMOTA.

### Cited Findings
- BeyondSight: "learned latent query representations… rather than calibrated probability distributions". Long-occlusion FDR_unobs is 0.98 at 4–6 s. Future work: "uncertainty-aware memory, simulation-based unobservable annotations with privileged labels, and multi-observer datasets" — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- PermaTrack's visibility head treats occluded objects as positives for localisation and negatives for visibility, and only visible boxes are output. Its limitations are the sim-to-real gap and dependence on synthetic invisible labels — [ar5iv 2103.14258](https://ar5iv.labs.arxiv.org/html/2103.14258)
- Poly-MOT uses heuristic score decay (α_pun = 0.05) and outputs 1 predicted frame — [arXiv 2307.16675](https://arxiv.org/html/2307.16675). ImmortalTracker never terminates tracks — [arXiv 2111.13672](https://arxiv.org/abs/2111.13672). MCTrack sets lifecycles per category with no ablation — [arXiv 2409.16149](https://arxiv.org/html/2409.16149v2)
- The devkit penalises recovered occluded boxes because zero-point GT is filtered and gaps are linearly interpolated — [arXiv 2310.01288](https://arxiv.org/abs/2310.01288). Standard E2E training and evaluation filter zero-point GT — [arXiv 2607.09138](https://arxiv.org/abs/2607.09138)
- Real nuScenes occlusions are relatively few and short ([arXiv 2310.01288](https://arxiv.org/abs/2310.01288)). Yet about 30% of actors are fully unobservable at each timestep, and 266k annotated boxes have zero points ([arXiv 2607.09138](https://arxiv.org/abs/2607.09138)).

### Inferences
These are concrete, benchmarkable angles for BeliefMem. All are my inference, not claims from the sources.
1. **Calibrated permanence on nuScenes-Permanence.** Report TPR_unobs–FDR_unobs curves by occlusion duration, mAP_unobs, and ECE / reliability of existence on G_obs ∪ G_unobs. The baseline to beat is BeyondSight's FDR 0.85/0.89/0.98 at TPR 0.62/0.53/0.35. This works with LiDAR CenterPoint detections, since the protocol is detector-agnostic. Use the provenance tags and report the zero-point subset separately, because that is human GT.
2. **Uncertainty quality.** Score NLL and coverage of the IMM covariance against unobserved labels, and compare against BeyondSight's calibrated adaptive tolerance, which already encodes how uncertainty grows with duration.
3. **Retention policy for streaming detectors.** Replace top-K-by-score or confidence decay in StreamPETR/Sparse4D-style memories with existence-based retention, and measure mAP_unobs plus official mAP/AMOTA. Camera trackers have IDS around 800–1,000 or more, which gives much more headroom than LiDAR (IDS about 250).
4. **Downstream.** Feed memory states (with existence) to a forecaster or planner. Measure minADE_unobs / EPA_unobs and collision rate on a high-occlusion subset, following BeyondSight's 600-sample protocol (SparseDrive CR 0.163 vs BeyondSight 0.08).
5. **Auto-labeling / offline.** Use Liu & Caesar's All-boxes AMOTA and pseudo-occlusion Re-ID accuracy as a secondary benchmark (CVM 58.7%, their model 90.3%).
- Risk: under the official devkit, permanence cannot be rewarded (see Q2). Any claim of "AMOTA improvement" will remain small on LiDAR. The lecturer's "not benchmarkable" concern is answered by adopting the observability-conditioned protocol, which now has an ECCV 2026 precedent, rather than by the official leaderboard.

### Gaps
- Whether any RFS-based or belief-propagation AD tracker (PMB, GNN-PMB, NEBP) reports existence calibration (ECE) was not verified.
- Whether nuScenes-Permanence labels are publicly downloadable is unknown. If they are not, the protocol would need re-implementation from the paper description (zero-point retention + CTRA interpolation + forecaster extrapolation + symmetric ignore + adaptive tolerance).
- Waymo or Argoverse equivalents of an observability-conditioned benchmark: none found.
