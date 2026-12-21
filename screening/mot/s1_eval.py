"""Evaluate tracker outputs on DanceTrack val with TrackEval (HOTA, CLEAR, Identity).
Usage: python s1_eval.py <dancetrack_val_dir> <trackers_dir> <tracker names...>"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "TrackEval"))
import trackeval

VAL, TRK, names = sys.argv[1], sys.argv[2], sys.argv[3:]
seqs = sorted(d for d in os.listdir(VAL) if os.path.isdir(os.path.join(VAL, d)))
seqmap = os.path.join(TRK, "val_seqmap.txt")
open(seqmap, "w").write("name\n" + "\n".join(seqs) + "\n")
ec = trackeval.Evaluator.get_default_eval_config(); ec.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False,
                                                              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
                                                              TIME_PROGRESS=False)
dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
dc.update(GT_FOLDER=VAL, TRACKERS_FOLDER=TRK, TRACKERS_TO_EVAL=names, SEQMAP_FILE=seqmap, SKIP_SPLIT_FOL=True,
          SPLIT_TO_EVAL="val", TRACKER_SUB_FOLDER="data", PRINT_CONFIG=False)       # defaults as the official command
res, _ = trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],
                                          [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
for n in names:
    r = res["MotChallenge2DBox"][n]["COMBINED_SEQ"]["pedestrian"]
    h = r["HOTA"]
    print(f"{n:10s} HOTA {100 * h['HOTA'].mean():.2f} DetA {100 * h['DetA'].mean():.2f} AssA {100 * h['AssA'].mean():.2f}"
          f" | MOTA {100 * r['CLEAR']['MOTA']:.2f} IDSW {r['CLEAR']['IDSW']} | IDF1 {100 * r['Identity']['IDF1']:.2f}")
