"""Reproduce everything: experiments -> LaTeX numbers/tables -> figures -> paper check.

    python research/run_all.py            # skips experiments whose results already exist
    python research/run_all.py --force    # recompute all experiments (about 4.5 hours on 12 CPU threads)
"""
import argparse
import time

import common as c
import check_paper
import e1_protocols
import e2_ablation
import e3_confusions
import e4_words
import e5_personal
import e6_speed
import e7_recordings
import e8_second_dataset
import e9_improve
import e10_budget
import e11_picked_words
import benchmark
import get_bsl48
import figures
import report


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    flags = ["--force"] if args.force else []
    t0 = time.time()
    if not (c.BSL48_DIR / "02_Processed_Features_NPY" / "X_test.npy").exists():
        get_bsl48.main([])                       # second dataset: landmarks only (about 30 MB)
    for exp in (e1_protocols, e2_ablation, e3_confusions, e4_words, e5_personal, e6_speed, e7_recordings,
                e8_second_dataset, e9_improve, e10_budget, e11_picked_words):
        c.log(f"== {exp.__name__}")
        exp.main(flags)
    benchmark.main()                             # research/benchmark/splits.json
    report.main()
    figures.main()
    check_paper.main()
    c.log(f"all done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
