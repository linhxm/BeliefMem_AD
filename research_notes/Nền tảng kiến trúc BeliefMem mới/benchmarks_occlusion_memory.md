# Benchmarks and metrics that can measure the value of remembering occluded / unobserved objects in AD (state as of Dec 2026)

Scope note: each fact below has a source; "(snippet)" means the fact came from a search-result summary and the page itself was not opened. Everything under "Inferences" is my reasoning, not a source claim. Plausibility estimates of gains are inference only.

## Q1. Tracking metrics (HOTA / IDF1 / IDSW / MOTA / AMOTA): how they treat occluded tracks, which datasets use them, and SOTA

### Takeaway
Standard tracking benchmarks score only GT that the sensors can see. nuScenes deletes GT boxes with zero LiDAR/radar points and linearly interpolates gaps in both GT and predicted tracks. So keeping an occluded track buys nothing during the occlusion and can cost false positives. The only remaining benefit is fewer ID switches or fragmentations at re-appearance, which AMOTA weights weakly and which mature trackers such as Poly-MOT already capture with long track lifetimes. This explains the null AMOTA result. No standard tracking benchmark can show a large gain from occlusion memory.

### Cited Findings
- **nuScenes tracking devkit rules.**
  - GT is filtered: "All boxes (GT) without lidar or radar points in them are removed." Predicted boxes are *not* filtered by point count.
  - Tracks are interpolated: because filtering fragments tracks, "we linearly interpolate GT and predicted tracks". No maximum gap length is given.
  - Track scores are averaged: "We average over frame level scores to compute the track level score."
  - AMOTA/AMOTP integrate MOTA/MOTP over 40 recall points, excluding recall below 0.1. Matching uses 2 m centre distance. MOTAR = max(0, 1 − (IDS_r + FP_r + FN_r + (1−r)P)/(rP)).
  - Class ranges are 40 m (ped/bike/motorcycle) and 50 m (car/bus/truck/trailer). Boxes inside bike racks are removed.
  - Secondary metrics: MOTA, MOTP, FAF, MT, ML, FP, FN, IDS, Frag, plus TID (average track-initialisation duration) and **LGD (average longest gap duration, in seconds)**.
  - Source: [nuScenes tracking README](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md)
- **Historic nuScenes leaderboard (from the same README).** The latest listed challenge is the AI Driving Olympics at ICRA 2021: MLPMOT and CBMOT+ 68.1 AMOTA, OGR3MOT 65.6, StanfordIPRL-TRI-Multi-Modal 65.5. — [nuScenes tracking README](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md)
- **Recent nuScenes test SOTA claims (snippets, not peer-reviewed).** Fusion-Poly (arXiv, Mar 2026) claims 76.5 AMOTA on the nuScenes test set, best among tracking-by-detection methods. FutrTrack claims 74.7 AMOTA on test. 3DMOTFormer reports 71.2 (val) / 68.2 (test) AMOTA with CenterPoint detections. — search results listing [arXiv 2603.08199](https://arxiv.org/pdf/2603.08199v1) and [arXiv 2603.01485](https://arxiv.org/pdf/2603.01485). I did not open them, so I cannot say which ID is Fusion-Poly. FutrTrack is from the [HOTA/3D MOT search](https://arxiv.org/pdf/2510.19981v2) (snippet).
- **Argoverse 2 val (snippet).** Poly-MOT 73.1 AMOTA, GRU-Kalman (semi-supervised) 73.2 AMOTA. — [arXiv 2411.08433](https://arxiv.org/pdf/2411.08433)
- **Argoverse 2 3D tracking competition 2023 (test).**
  - Le3DE2E: 56.19 HOTA, 19.53 AMOTA.
  - AIDrive (2nd): 44.36 HOTA, 17.47 AMOTA.
  - Baseline: 39.98 HOTA, 7.1 AMOTA.
  - I found no 2024–2026 AV2 tracking leaderboard.
  - Source: [AIDrive tech report CVPRW23](https://www.argoverse.org/assets/pdfs/aidrive_techreport_cvprw23.pdf) (snippet)
- **KITTI tracking (car, HOTA) on the official page (snippet).** Rank 3 is LearnTrack at 82.75%, followed by AGTrack 82.72% and BiTrack 82.70%. Ranks 1–2 were not in the snippet. HybridTrack reports 82.72 HOTA, and SG-LKF reports 82.03 HOTA on KITTI 3D MOT. — [KITTI tracking eval](https://cvlibs.net/datasets/kitti/eval_tracking.php), [HybridTrack](https://arxiv.org/html/2501.01275v2), [SG-LKF](https://arxiv.org/html/2508.00358v1)
- **HOTA (snippet).**
  - HOTA is the geometric mean of DetA and AssA, averaged over localisation thresholds α. AssA is the average alignment between matched trajectories, averaged over all detections.
  - The HOTA paper notes that IDF1 "exhibits unintuitive and non-monotonic behaviour in regards to detection".
  - Source: [HOTA paper, IJCV 2020](https://link.springer.com/article/10.1007/s11263-020-01375-2) / [arXiv 2009.07736](https://arxiv.org/pdf/2009.07736v2.pdf)
  - Standard definitions, consistent with that paper: MOTA = 1 − (FN + FP + IDSW)/GT, and IDF1 = 2·IDTP/(2·IDTP + IDFP + IDFN).
- **Waymo (snippets).**
  - LEVEL_2 difficulty covers labels with 1–5 LiDAR points, or objects manually rated L2.
  - One paper says 3D labels without any points are ignored. I did not confirm this against the official Waymo docs.
  - Waymo tracking leaderboards use MOTA/L2.
  - Sources: [CenterFormer](https://arxiv.org/pdf/2209.05588), [PCT (mono3D)](https://arxiv.org/pdf/2108.05793), [1st place WOD tracking 2020](https://arxiv.org/pdf/2006.15506)
- **Argoverse 2 (snippet).** The AV2 paper describes labels only for objects in range and not occluded, so missing history is part of the data. — [AV2 paper](https://arxiv.org/pdf/2301.00493). The exact AV2 sensor-dataset visibility rule was not verified.
- **Coasting and memory ablations.** I found no published analysis isolating how track coasting or memory length changes AssA, IDF1 or AMOTA on nuScenes. The [3D MOT search](https://arxiv.org/html/2603.06034) returned none.

### Inferences
- **Why AMOTA cannot reward memory on nuScenes.**
  - (a) Fully occluded frames have no GT after the zero-point filter, so a coasted box there is either unmatched (an FP) or harmless only once the devkit's own interpolation has already filled the gap.
  - (b) Interpolation of *predicted* tracks gives every tracker free gap-filling.
  - (c) Track-mean scores remove any per-frame existence-probability signal, which is BeliefMem's Bernoulli existence output.
  - What is left is IDS/Frag at re-appearance. IDS is small on nuScenes, and AMOTA is dominated by FP/FN.
  - Expected AMOTA gain is therefore at most a few tenths of a point. This matches the observed null result.
- **HOTA and IDF1 on KITTI or AV2.** These reward fewer ID switches across occlusions, since AssA counts identity consistency for every matched detection. Any gain is bounded because the occluded frames themselves are not in the GT. A memory module could plausibly add about 0.5–1.5 AssA on long-occlusion sequences, but this is not a "large, recognised gain".
- **LGD is worth reporting on nuScenes.** LGD (longest gap duration) is already computed by the devkit and directly measures gap bridging, so it is a cheap secondary number to show.

### Gaps
- Exact current top-1 entries of the nuScenes, KITTI and AV2 tracking leaderboards; the live pages were not opened.
- The official Waymo rule for zero-point labels was not verified from Waymo docs.
- No source quantifies how occlusion handling changes HOTA, IDF1 or AMOTA on 3D AD datasets.

## Q2. Occlusion-specific / object-permanence benchmarks (nuScenes-Permanence, PermaTrack PD, occupancy with temporal masks, Waymo occupancy flow)

### Takeaway
**nuScenes-Permanence (BeyondSight, arXiv 2607.09138, ECCV 2026 project page)** is the closest thing to a recognised benchmark that directly scores hidden actors (mAP_unobs, TPR_unobs, FDR_unobs).
- The current SOTA is only 0.249 mAP_unobs with an FDR of 0.85–0.98, so there is large headroom.
- The paper has **no tracking or Kalman-coasting baseline**.
- A code repository is linked, but release of the annotations is unconfirmed.

Waymo occupancy-flow has an explicit "occluded vehicles" sub-task with very low scores. PanoBench (arXiv 2610.23537) introduces a temporal valid mask that keeps previously seen, now-occluded instances in occupancy evaluation. Occ3D's camera mask excludes occluded voxels, so it cannot reward memory.

### Cited Findings
- **nuScenes-Permanence construction.**
  - Observable segments are kept unchanged.
  - Temporary gaps are filled by interpolation with a constant turn-rate and acceleration model in SE(2).
  - Terminal gaps are filled by a pretrained 6 s forecaster, or by kinematic propagation for stationary or low-confidence actors.
  - **Boxes with zero LiDAR/radar points are retained.** Observability is approximated as npts > 0.
  - Box counts: 932k original, +266k zero-point, +11k interpolated, +119k extrapolated, for 1.33M total (+30%).
  - Uses the official nuScenes train/val split (700/150). The paper notes drift for occlusions longer than 6 s.
  - Source: [BeyondSight arXiv HTML](https://arxiv.org/html/2607.09138v1)
- **nuScenes-Permanence metrics.**
  - mAP_obs is scored on observable GT with unobservable GT ignored. mAP_unobs is the reverse. mAP_all uses the union.
  - Predictions matched to the ignored set are removed before false-positive accumulation.
  - TPR_unobs = fraction of unobservable actors that are maintained. FDR_unobs = fraction of maintained unobservable predictions that match no valid unobservable actor.
  - Matching tolerance grows with occlusion time: d_match = d_nuScenes(class) + α·t + β·v·t + γ·a·t², with coefficients fit by 90th-percentile quantile regression.
  - Coefficients (α, β, γ): Vehicle (0.0568, 0.1962, 0.2133), Cyclist (0.1023, 0.1861, 0.2266), Pedestrian (0.2641, 0.1457, 0.1774).
  - Source: [BeyondSight arXiv HTML](https://arxiv.org/html/2607.09138v1)
- **nuScenes-Permanence numbers (camera end-to-end, nuScenes val).**

  | Model | mAP_unobs | NDS_unobs | minADE_unobs | EPA_unobs |
  |---|---|---|---|---|
  | SparseDrive | 0 (Table 3); 0.021 in the ablation table | 0.255 | 0.615 | 0 |
  | BeyondSight (R50) | 0.249 | 0.306 | 0.479 | 0.285 |
  | BeyondSight (R101) | 0.274 | – | – | – |

  - On standard metrics, AMOTA improves 0.372 → 0.401 and L2avg 0.61 → 0.54. Collision rate goes 0.08 → 0.07, and 0.163 → 0.08 on a 600-sample high-occlusion subset.
  - By occlusion duration: 0–2 s gives mAP_unobs 0.307, TPR 0.62, FDR 0.85. 2–4 s gives 0.230, 0.53, 0.89. 4–6 s gives 0.219, 0.35, **0.98**.
  - Training used 8×A100.
  - The paper **does not evaluate Kalman track coasting or any tracking-based baseline**. SWTrack, SCATr, PermaTrack and OPNet are discussed but not compared.
  - Source: [BeyondSight arXiv HTML](https://arxiv.org/html/2607.09138v1)
- **Release status.** The project page links code at [github.com/TRAILab/BeyondSight](https://github.com/TRAILab/BeyondSight). It gives no data download link and no licence. The paper text is CC BY 4.0. — [Project page](https://beyondsight-eccv.github.io/), [arXiv](https://arxiv.org/html/2607.09138v1)
- **Independent replication.** None found. The alphaxiv summary notes that standard models score near 0 because they are never trained to output hidden objects. — [alphaxiv](https://www.alphaxiv.org/abs/2607.09138) (snippet)
- **PermaTrack (Tokmakov et al., ICCV 2021, TRI).**
  - Built on CenterTrack. It hallucinates the trajectories of fully occluded objects.
  - It created a large synthetic dataset (Parallel Domain, "PD") with GT for invisible objects, because "no tracking dataset currently provides consistent annotations for occluded objects at a large scale".
  - Trained jointly on synthetic and real data, it reports SOTA on KITTI and MOT17.
  - The supplement (snippet) reports AMOTA 10.9 vs 6.8 for CenterTrack, but the evaluation context was unverified.
  - Code: [github.com/tri-ml/permatrack](https://github.com/tri-ml/permatrack).
  - Sources: [arXiv 2103.14258](https://ar5iv.labs.arxiv.org/html/2103.14258), [ICCV paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Tokmakov_Learning_To_Track_With_Object_Permanence_ICCV_2021_paper.pdf), [supplement](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Tokmakov_Learning_To_Track_ICCV_2021_supplemental.pdf)
- **Waymo Occupancy & Flow Prediction (2024 challenge page).**
  - Input is 1 s of history (10 steps) plus the current step. Output is 8 BEV grids (256×256) at 1 s intervals up to 8 s.
  - Task 1 scores observed vehicles (present at t). **Task 2 scores occluded vehicles, defined as not present at t.** These enter GT only once disoccluded and observed.
  - Task 3 scores flow (dx, dy), only on occupied cells.
  - Metrics: per-cell AUC (PR curve) and Soft-IoU = ΣO·Ô/(ΣO + ΣÔ − ΣO·Ô), each computed separately for observed and occluded vehicles. Also flow EPE, and flow-grounded occupancy AUC and Soft-IoU (previous GT occupancy warped by predicted flow, times predicted occupancy).
  - Evaluation uses about 10% of val/test scenarios, with 3 test submissions per 30 days.
  - Source: [WOD 2024 occupancy flow](https://waymo.com/open/challenges/2024/occupancy-flow-prediction/)
- **OFMPNet on Waymo occupancy flow (snippet, self-reported test).**
  - Observed occupancy AUC about 0.77.
  - **Occluded occupancy AUC about 0.165 and Soft-IoU about 0.042.**
  - Flow EPE about 3.59. Flow-grounded AUC 76.75%, and 50.2% Soft-IoU claimed as SOTA.
  - Source: [OFMPNet arXiv 2404.02263](https://arxiv.org/pdf/2404.02263)
- **Waymo challenge status.** The 2025 WOD Challenges ran 31 Mar–22 May 2025 across four areas. Waymo is not running formal Challenges in 2026, but leaderboards remain open. — [2025 announcement](https://waymo.com/blog/2025/03/2025-waymo-open-dataset-challenges/), [WOD challenges page](https://waymo.com/open/challenges/) (snippet)
- **Occ3D masking.** Voxels are labelled free, occupied or unobserved. The camera visibility mask means **only voxels observed in the current camera view are evaluated**. A separate LiDAR mask is aggregated over frames. — [SparseOcc / RayIoU paper](https://arxiv.org/html/2312.17118v3) (snippet), [Occ3D arXiv 2304.14365](https://arxiv.org/pdf/2304.14365)
- **Masked mIoU and RayIoU.**
  - SparseOcc shows that masked mIoU can be "hacked" by predicting thicker surfaces, an inflation of +5 to 15 mIoU.
  - It proposes RayIoU instead: query rays are cast into the volume, and a true positive requires the correct class and depth of the first occupied voxel the ray hits. RayIoU is averaged over 1/2/4 m.
  - OpenOccupancy uses mIoU and ignores the "noise" class. Its handling of unobserved voxels was not confirmed.
  - Sources: [SparseOcc](https://arxiv.org/html/2312.17118v3), [OpenOccupancy](https://arxiv.org/pdf/2303.03991), [OPUS-V2](https://arxiv.org/pdf/2608.29187) (snippets)
- **PanoBench (arXiv 2610.23537).**
  - Datasets: CarlaOcc (synthetic, 104 sequences, 104k frames), nuScenes (34,149 frames) and KITTI-360 (76,473 frames).
  - The **temporal valid mask** works on a window of T frames ending at the target frame. A thing instance becomes valid in full "once any of its voxels is temporally visible", so models must complete objects that were seen recently and are occluded now. T is not stated.
  - Metrics: IoU and mIoU, RayIoU and RayPQ at 1/2/4 m, and forecasting IoU and mIoU at 1/2/3 s.
  - Baselines: SparseOcc on nuScenes has IoU 55.0 and mIoU 33.0. GaussianFormer on nuScenes has IoU 66.5 and mIoU 32.6. RayPQ@1 on nuScenes is SparseOcc 11.2 and Panoptic-FlashOcc 3.2.
  - Training used 8×RTX 4090. Benchmark page: [mias.group/PanoBench](https://mias.group/PanoBench).
  - The paper gives no numeric comparison of temporal-mask versus camera-mask scores.
  - Source: [PanoBench arXiv HTML](https://arxiv.org/html/2610.23537v1)

### Inferences
- **nuScenes-Permanence is the best fit for BeliefMem.**
  - The metric explicitly rewards keeping hidden actors: TPR_unobs, and mAP_unobs with a tolerance that grows with occlusion time.
  - It explicitly penalises ghosts: FDR_unobs is 0.85–0.98 for the SOTA, a regime where a calibrated Bernoulli existence probability should shine.
  - It keeps exactly the zero-point boxes (+266k) that the nuScenes devkit drops.
  - A LiDAR CenterPoint + tracker + BeliefMem pipeline is a missing baseline class. The paper compares only camera end-to-end models.
- **Expected size of the gain (inference, unverified).** A LiDAR tracker with principled coasting could plausibly match or exceed 0.249 mAP_unobs, especially in the 0–2 s bin. Cutting FDR_unobs from about 0.85 would be a headline result.
  - Caveat: the "unobservable" GT itself is generated by interpolation and a forecaster. Short gaps are partly scored against a CTRA-interpolated reference, so a smooth Kalman prior has a built-in advantage there. Disclose this circularity.
- **CPU feasibility.** Scoring needs only detections or tracks plus the devkit-style matcher, with no GPU. If the annotations are not released, the "zero-point" subset can be reconstructed exactly from standard nuScenes annotations, which store num_lidar_pts and num_radar_pts. That gives about 266k of the 385k hidden boxes, so a "nuScenes-Permanence-lite" protocol is doable immediately. The interpolated and extrapolated parts would need the BeyondSight pipeline.
- **Waymo occupancy flow, occluded task.** The task explicitly scores occluded vehicles, and current numbers are very low (AUC about 0.17), so the headroom is large.
  - However, history is only 1 s. "Occluded at t" includes agents seen earlier in the 1 s window and agents never seen, and the latter cannot benefit from memory.
  - It needs WOMD access (Waymo licence, non-commercial research terms; not re-verified here), the TF-based pipeline, and in practice a GPU to train a grid predictor.
  - Medium-high effort. Memory gains are plausible but diluted.
- **PanoBench.** Its temporal mask is the occupancy-world analogue of rewarding memory, but it requires training a camera occupancy network on 8 GPUs. Not CPU-feasible.
- **Occ3D (camera mask).** Structurally blind to memory. Not recommended.

### Gaps
- Whether the nuScenes-Permanence annotations or evaluation code are actually downloadable, and their licence. I opened the project page only, not the GitHub repo.
- Exact base d_nuScenes thresholds and the full FDR_unobs per-class tables.
- Winners and numbers on the 2024 Waymo occupancy-flow leaderboard; the page showed no entries.
- PanoBench window length T and code availability.
- I found no Waymo-, AV2- or KITTI-360-specific occluded-object detection benchmark in this session.

## Q3. Motion forecasting with incomplete / occluded history

### Takeaway
There is no community-standard "missing history" benchmark on AV2, WOMD or nuScenes prediction. Papers define their own protocols, either truncating history (TaPD and observation-adaptive works on AV1/AV2) or randomly masking it (target-driven self-distillation). Argoverse-SF is a streaming-forecasting benchmark built on tracking data with frequent occlusions, and is the closest to a recognised protocol. Gains from history-recovery methods on AV2 are a few cm in minADE6 and about 0.05–0.3 m in minFDE6.

### Cited Findings
- **TaPD (arXiv 2603.06231).**
  - Protocol: history is truncated, not masked.
    - AV2: 10/20/30/40/50 steps of a 50-step history, predicting 60 frames.
    - AV1: 5/10/15/20 steps of a 20-step history, predicting 30 frames.
  - Metrics: minADE/minFDE/MR at K = 1 and 6. MR is the share of samples whose best final displacement exceeds 2 m.
  - AV2 val, minADE6/minFDE6 at 10 steps vs 50 steps:

    | Method | 10 steps | 50 steps |
    |---|---|---|
    | DeMo | 0.861/1.533 | 0.658/1.278 |
    | LaKD | 0.639/1.262 | – |
    | CLLS | 0.641/1.258 | – |
    | TaPD | 0.617/1.203 | 0.599/1.153 |

  - Full-history references: QCNet 0.73/1.27, MR 0.16. Forecast-MAE 0.80/1.41, MR 0.18.
  - Code "will be available" at github.com/zhouhao94/TaPD.
  - Source: [TaPD](https://arxiv.org/html/2603.06231)
- **Target-driven self-distillation (arXiv 2501.16767).** Forecast-MAE accuracy on AV2 "falls sharply as the masking ratio rises". The method improves robustness to partially observed inputs without hurting full observation. — [arXiv 2501.16767](https://arxiv.org/pdf/2501.16767) (snippet)
- **Argoverse-SF (Streaming Motion Forecasting, arXiv 2310.01351).** It re-purposes tracking data to capture frequent occlusions and temporal coherence, which snapshot benchmarks ignore. — [arXiv 2310.01351](https://arxiv.org/html/2310.01351.pdf) (snippet)
- **HiMAP (arXiv 2602.17231).** A tracking-free predictor meant to stay reliable when MOT fails. Many AV2 agents have fewer than 30 valid past observations. — [HiMAP](https://bytez.com/docs/arxiv/2602.17231/paper) (snippet)
- **occlusion_forecast.** A single-person pilot that masks AV2 histories (SIMPL model); its occlusion-trained model collapsed. Not a benchmark. — [github.com/matus012/occlusion_forecast](https://github.com/matus012/occlusion_forecast) (snippet)

### Inferences
- **Fit with BeliefMem.** BeliefMem's IMM belief could act as a history-imputation front-end for an existing forecaster (QCNet, DeMo). It would be evaluated with the TaPD-style truncation protocol or a masked-gap protocol on AV2: minADE6/minFDE6/MR6 on agents with masked gaps.
  - Inference only: the CPU cost of inference with a pretrained public forecaster on the AV2 val set (about 25k scenarios) is hours, which is feasible. Training forecasters needs a GPU.
  - The likely gain is in the same few-percent range as TaPD vs DeMo, and recognition would be weaker because the protocol is self-defined.
- **Argoverse-SF fit.** It is the most "occlusion-native" forecasting protocol and deserves a closer look. Its data and metric details were not verified this session.

### Gaps
- No standard WOMD or nuScenes-prediction missing-data benchmark was found.
- Argoverse-SF metric definitions and SOTA numbers were not opened.
- No found work evaluates a tracker-memory front-end feeding a forecaster.

## Q4. Planning-level evaluation with occluded agents (nuPlan / NAVSIM / CARLA)

### Takeaway
There is no standard occlusion-specific planning benchmark. NAVSIM's PDMS scores collisions and TTC at the trajectory level without isolating occlusion. Occlusion planning work uses custom scenario generators (nuPlan-based at Waterloo, OnCue) or self-built subsets (BeyondSight's 600-sample high-occlusion subset: CR 0.163 → 0.08).

### Cited Findings
- **NAVSIM v1.** PDMS aggregates No at-fault Collision, Drivable Area Compliance, Time-to-Collision, Ego Progress and Comfort. — [RAP arXiv 2510.04333](https://arxiv.org/pdf/2510.04333) (snippet)
- **Waterloo occlusion scenario generator (nuPlan-based).** It injects occluder and conflict vehicles and keeps only runs where occlusion is the cause of a collision (dual filter). Background agents follow PDM-Closed. — [Waterloo WISE lab](https://uwaterloo.ca/waterloo-intelligent-systems-engineering-lab/projects/generating-occlusion-caused-collision-test-scenarios) (snippet)
- **Reactive agents shift nuPlan rankings.** Replacing IDM agents with learned reactive agents (SMART) can flip planner rankings. — [arXiv 2510.14677](https://arxiv.org/html/2510.14677v1) (snippet)
- **BiVO (ICRA 2023).** Planning with occluded agents via bi-level variational occlusion models. Its baselines are occlusion-agnostic (assumes occluded space is empty) and an oracle. — [arXiv 2210.14584](https://arxiv.org/pdf/2210.14584) (snippet)
- **OnCue (arXiv 2611.33439).** Generates safety-critical scenarios under occlusion with temporal control. Contents not verified. — [OnCue](https://arxiv.org/pdf/2611.33439)
- **BeyondSight open-loop planning on nuScenes.**
  - Overall: L2avg 0.61 → 0.54, CRavg 0.08 → 0.07.
  - High-occlusion subset (600 samples): L2 0.64 → 0.56, CR 0.163 → 0.08.
  - Source: [BeyondSight](https://arxiv.org/html/2607.09138v1)
- **Waymo-based occlusion risk paper (2026).** Reports gains in minimum and average TTC in occlusion scenes. — [arXiv 2605.22189](https://arxiv.org/html/2605.22189) (snippet)

### Inferences
- **Planning metrics are where a memory looks most valuable.** For example, collision rate halves on the high-occlusion subset in BeyondSight.
- **But they are the least CPU-feasible.**
  - Closed-loop nuPlan/NAVSIM with a rule-based planner (PDM-Closed) *can* run on CPU. Feeding BeliefMem's hidden-agent beliefs as extra obstacles to PDM-Closed and measuring NC/TTC on an occlusion-filtered scenario subset is a feasible, medium-effort demo. It needs perception outputs on nuPlan, which is not trivial.
  - Recognition would be moderate because the subset is self-defined.
  - Open-loop nuScenes collision metrics are known to be weak.

### Gaps
- No public occlusion-specific NAVSIM or CARLA leaderboard was found.
- Whether the Waterloo or OnCue scenario sets are released.

## Q5. Synthesis: candidate comparison for BeliefMem (feasibility and plausible gain)

### Takeaway
Ranking by (recognised × memory-sensitive × CPU-feasible):
1. **nuScenes-Permanence (mAP_unobs / TPR_unobs / FDR_unobs)** with a LiDAR tracking-based pipeline (CenterPoint + Poly-MOT + BeliefMem), plus a reconstructable "zero-point GT" variant. Best fit, CPU-feasible, and fills a missing baseline class.
2. AV2 forecasting with truncated or masked history, using BeliefMem as the imputation front-end. CPU inference is feasible, but the protocol is self-defined.
3. Waymo occupancy-flow occluded sub-task. Recognised, but needs a GPU and only 1 s of history.
4. HOTA/AssA/IDF1 on KITTI or AV2 tracking. Recognised but small gains.
5. PanoBench temporal-mask occupancy. Needs GPUs.

nuScenes AMOTA and Occ3D are structurally unable to show the value.

### Cited Findings
- **nuScenes-Permanence keeps the boxes the devkit drops.** It retains zero-point boxes, scores hidden actors with an occlusion-time-dependent tolerance, and reports FDR_unobs 0.85–0.98 for SOTA. — [BeyondSight](https://arxiv.org/html/2607.09138v1)
- **The nuScenes devkit removes exactly those boxes.** It drops zero-point GT, interpolates predicted tracks, and averages scores per track. — [nuScenes tracking README](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md)
- **Waymo occluded-vehicle occupancy SOTA-level numbers are about 0.165 AUC and 0.042 Soft-IoU.** — [OFMPNet](https://arxiv.org/pdf/2404.02263) (snippet)

### Inferences
Comparison table. All "gain" and "effort" entries are my inference:

| Candidate | Recognition | Memory moves metric? | CPU-only? | Effort | Plausible gain |
|---|---|---|---|---|---|
| nuScenes AMOTA (devkit) | Very high | No (zero-point GT dropped, interpolation, track-mean score) | Yes | Done | ≈0 (observed) |
| nuScenes LGD / IDS / Frag | Medium (devkit secondary) | Partly | Yes | Trivial | Small–moderate |
| KITTI / AV2 HOTA, AssA, IDF1 | High | Partly (ID continuity only) | Yes (public detections) | Low–medium | ~0.5–1.5 AssA |
| **nuScenes-Permanence mAP_unobs / TPR / FDR** | Medium, rising (ECCV 2026, 1 paper) | **Yes, directly** | **Yes** (if annotations are available, or via zero-point reconstruction) | Medium | **Large**: SOTA 0.249 mAP_unobs, FDR ≥ 0.85, and no tracking baseline exists |
| Waymo occupancy flow, occluded task | High (WOD) | Yes, partly (1 s history) | No (GPU training) | High | Moderate |
| AV2 forecasting, truncated/masked history | Medium (self-defined) | Yes | Inference yes, training no | Medium | Few % minADE/minFDE |
| Argoverse-SF streaming forecasting | Low–medium | Yes | Unknown | Medium | Unknown |
| PanoBench temporal mask | Low (new, Oct 2026) | Yes | No (8 GPUs) | High | Unknown |
| Occ3D mIoU / RayIoU | Very high | No (camera mask) | No | High | ≈0 |
| NAVSIM / nuPlan occlusion subset (PDM-Closed + beliefs) | Medium (custom subset) | Yes (NC, TTC) | Yes (rule-based planner) | Medium–high | Potentially large on the subset |

- **Recommended concrete protocol (inference).** Report on nuScenes val:
  - (i) The official AMOTA, HOTA and LGD, to show no regression.
  - (ii) mAP_unobs / TPR_unobs / FDR_unobs on the zero-point and gap subsets with BeyondSight's tolerance formula, comparing against BeyondSight 0.249 and SparseDrive 0.021, and against Kalman-coasting baselines (CV, IMM).
  - (iii) A stratified version by occlusion duration (0–2/2–4/4–6 s), mirroring BeyondSight's Table 8.
  - This turns the existing ADE/NLL/existence-AUROC/ghost-rate protocol into a recognised metric family, since ghost rate ≈ FDR_unobs and existence AUROC ≈ ranking for mAP_unobs.
- **Caveat on comparability.** BeyondSight is camera-only end-to-end, while BeliefMem uses LiDAR CenterPoint detections, and LiDAR detection quality alone would differ. Fair comparison needs the same detector across the coasting variants. The BeyondSight number is a reference point, not a head-to-head.

### Gaps
- Release of the nuScenes-Permanence annotations and evaluation code (check [github.com/TRAILab/BeyondSight](https://github.com/TRAILab/BeyondSight)).
- Licence terms of nuScenes, WOD and AV2 were not re-verified in this session.
- No found source measures a LiDAR tracking-by-detection system on any "unobserved object" metric.
