#!/usr/bin/env python3
"""Verify archived ECE253 motion-blur results using Python's standard library only.

No OCR, restoration, image decoding, model loading, network access, or parameter search.
Run: python -B verification/verify_metrics.py
Optional: --output-dir verification (writes derived reports, never historical evidence).
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "D_gray_h128_psm7_no_border"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))  # All values remain strings, including "04".


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def unique(rows, fields, context):
    keys = [tuple(row[field] for field in fields) for row in rows]
    require(len(keys) == len(set(keys)), context + ": duplicate keys")
    return {key: row for key, row in zip(keys, rows)}


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def predictions(path, fields):
    rows = read_csv(path)
    unique(rows, fields, path)
    for row in rows:
        sid = row["sample_id"]
        gt = row["ground_truth"]
        require(gt and all(c in "0123456789" for c in gt), path + ": invalid GT " + sid)
        require(row["status"] == "ok" and not row.get("error"), path + ": execution error " + sid)
        require(row["protocol"] == PROTOCOL, path + ": protocol mismatch " + sid)
        pred = "".join(row["raw_prediction"].split())
        edits = distance(gt, pred)
        require(pred == row["normalized_prediction"], path + ": normalization mismatch " + sid)
        require(str(gt == pred).lower() == row["correct"].lower(), path + ": correct flag " + sid)
        require(edits == int(row["edit_distance"]), path + ": edit distance " + sid)
        if "gt_length" in row:
            require(int(row["gt_length"]) == len(gt), path + ": GT length " + sid)
        if "empty_output" in row:
            require(str(pred == "").lower() == row["empty_output"].lower(), path + ": empty flag " + sid)
        row["_correct"] = gt == pred
        row["_edits"] = edits
        row["_empty"] = pred == ""
    return rows


def metric(rows):
    require(bool(rows), "Empty comparison subset")
    edits = sum(r["_edits"] for r in rows)
    gt_chars = sum(len(r["ground_truth"]) for r in rows)
    correct = sum(r["_correct"] for r in rows)
    return dict(N=len(rows), correct=correct, accuracy_percent=100 * correct / len(rows),
                edits=edits, gt_characters=gt_chars, corpus_cer=edits / gt_chars,
                empty_count=sum(r["_empty"] for r in rows), execution_errors=0)


def paired(rows, baseline):
    require({r["sample_id"] for r in rows} == set(baseline), "Paired ID set mismatch")
    for row in rows:
        require(row["ground_truth"] == baseline[row["sample_id"]]["ground_truth"], "Paired GT mismatch")
    return dict(
        fixed=sum(r["_correct"] and not baseline[r["sample_id"]]["_correct"] for r in rows),
        broken=sum(not r["_correct"] and baseline[r["sample_id"]]["_correct"] for r in rows))


def check_summary(actual, saved, context):
    for key in ("N", "correct"):
        require(actual[key] == int(saved[key]), context + ": " + key)
    require(abs(actual["corpus_cer"] - float(saved["corpus_cer"])) < 1e-12, context + ": CER")
    require(actual["empty_count"] == int(saved["normal_empty_count"]), context + ": empty count")


def run():
    files = read_csv("verification/archive_files.csv")
    unique(files, ["path"], "archive inventory")
    require(len(files) == 175, "Expected 175 original evidence files")
    for item in files:
        path = (ROOT / item["path"]).resolve()
        require(path.is_relative_to(ROOT), "Inventory escapes archive")
        raw = path.read_bytes()
        require(len(raw) == int(item["bytes"]), "File size: " + item["path"])
        digest = hashlib.sha256(raw).hexdigest()
        require(digest == item["archive_sha256"] == item["source_sha256"],
                "Source/archived SHA-256 mismatch: " + item["path"])
    psfs = [x for x in files if x["source_group"] == "campus_estimator_psf"]
    require(len(psfs) == 61, "Expected 61 candidate PSFs")

    repo_sources = read_json("verification/perspective_sources.json")
    for dataset in ("svhn", "campus"):
        raw = (ROOT / ("verification/perspective_" + dataset + "_split.csv")).read_bytes()
        git_blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        require(git_blob == repo_sources[dataset]["sha"], "Perspective snapshot Git blob mismatch")

    configs = [read_json("svhn/deepdeblur/config.json"),
               read_json("svhn/wiener/config.json"),
               read_json("campus/K_correction/config.json"),
               read_json("combined_stage2/config.json")]
    ocr_configs = [c.get("ocr", c.get("OCR")) for c in configs]
    require(all(c == ocr_configs[0] for c in ocr_configs), "OCR configuration mismatch")
    expected_ocr = dict(language="eng", oem=1, psm=7, whitelist="0123456789",
                        color="GRAY", height=128, border=0, normalization="remove_whitespace_only")
    require(all(ocr_configs[0].get(k) == v for k, v in expected_ocr.items()), "Not frozen protocol D")
    envs = [c["environment"].get("OCR", c["environment"]) for c in configs]
    for key in ("tesseract_binary_sha256", "traineddata_sha256"):
        require(len({e[key] for e in envs}) == 1, "OCR environment mismatch: " + key)
    require(all(e["tesseract_version"].splitlines()[0] == "tesseract 5.3.4" for e in envs),
            "Historical Tesseract version mismatch")

    comp = predictions("svhn/deepdeblur/comparator_predictions.csv",
                       ["dataset", "sample_id", "condition", "kernel_size"])
    cnn = predictions("svhn/deepdeblur/predictions.csv", ["dataset", "sample_id", "kernel_size"])
    campus = predictions("campus/K_correction/predictions.csv", ["sample_id", "method"])
    candidates = predictions("campus/K_correction/development_all_K_predictions.csv", ["sample_id", "K"])
    combined = predictions("combined_stage2/ocr/predictions.csv", ["dataset", "sample_id", "branch"])
    require([len(x) for x in (comp, cnn, campus, candidates, combined)] == [3615, 1558, 366, 80, 1741],
            "Prediction file row counts differ from completed runs")

    sv_split_rows = read_csv("svhn/deepdeblur/split.csv")
    unique(sv_split_rows, ["sample_id"], "SVHN split")
    sv_split = {r["sample_id"]: {"K_selection": "dev", "K_holdout": "eval"}[r["split"]]
                for r in sv_split_rows}
    require(Counter(sv_split.values()) == {"dev": 100, "eval": 399}, "SVHN split count")
    ca_split_rows = read_csv("campus/K_correction/split.csv")
    unique(ca_split_rows, ["sample_id"], "Campus split")
    ca_split = {r["sample_id"]: {"development": "dev", "adaptation_holdout": "eval"}[r["split"]]
                for r in ca_split_rows}
    require(Counter(ca_split.values()) == {"dev": 20, "eval": 41}, "Campus split count")
    source_pairs = read_csv("campus/source/source_pairs.csv")
    unique(source_pairs, ["pair_id"], "Campus source pairs")
    ca_gt = {r["pair_id"]: r["ground_truth"] for r in source_pairs}
    require(set(ca_gt) == set(ca_split), "Campus pair/split mismatch")
    estimates = read_csv("campus/K_correction/kernel_estimates.csv")
    unique(estimates, ["sample_id"], "Campus kernel records")
    estimates = {r["sample_id"]: r for r in estimates}
    require(set(estimates) == set(ca_split), "Kernel cohort mismatch")
    psf_by_id = {Path(x["path"]).parent.name: x for x in psfs}
    require(set(psf_by_id) == set(ca_split), "PSF ID mismatch")
    for sid in ca_split:
        require(psf_by_id[sid]["archive_sha256"] == estimates[sid]["psf_sha256"], "PSF binding: " + sid)

    groups = {}
    for size in (3, 5, 9):
        for method, source, condition in (
            ("Original", comp, "original"), ("Blur", comp, "blur" + str(size)),
            ("Wiener", comp, "wiener"), ("DeepDeblur", cnn, "blur" + str(size))):
            rows = [r for r in source if r["dataset"] == "svhn" and r["condition"] == condition
                    and (method == "Original" or int(r["kernel_size"]) == size)]
            require(len(rows) == 499 and {r["sample_id"] for r in rows} == set(sv_split),
                    "SVHN method cohort: " + method)
            groups[(size, method)] = rows
    original_gt = {r["sample_id"]: r["ground_truth"] for r in groups[(3, "Original")]}
    require(original_gt["2785"] == "04", "Leading-zero GT was lost")
    for rows in groups.values():
        require(all(r["ground_truth"] == original_gt[r["sample_id"]] for r in rows), "SVHN GT mismatch")

    metrics = []
    summary_lookup = {}
    expected_eval = {3: (119, 128, 113), 5: (99, 119, 102), 9: (35, 77, 48)}
    for split in ("dev", "eval", "all"):
        for size in (3, 5, 9):
            blur = {r["sample_id"]: r for r in groups[(size, "Blur")]
                    if split == "all" or sv_split[r["sample_id"]] == split}
            for method in ("Original", "Blur", "Wiener", "DeepDeblur"):
                rows = [r for r in groups[(size, method)] if split == "all" or sv_split[r["sample_id"]] == split]
                stats = metric(rows)
                stats.update(paired(rows, blur))
                if split == "eval":
                    target = 126 if method == "Original" else expected_eval[size][("Blur", "Wiener", "DeepDeblur").index(method)]
                    require(stats["correct"] == target, "Expected SVHN final count")
                entry = dict(experiment="svhn_individual", split=split, kernel_size=size, method=method, **stats)
                metrics.append(entry)
                summary_lookup[(split, size, method)] = stats
    for saved in read_csv("svhn/deepdeblur/summary.csv"):
        if saved["dataset"] != "svhn":
            continue
        split = {"K_selection": "dev", "K_holdout": "eval", "all": "all", "all_499": "all"}[saved["split"]]
        check_summary(summary_lookup[(split, int(saved["kernel_size"]), saved["method"])], saved, "SVHN summary")

    campus_methods = sorted({r["method"] for r in campus})
    expected_campus = {"Reference D": 31, "Blur D": 13, "DeepDeblur D": 12,
                       "Wiener: original K=0.1": 15, "Wiener: corrected K": 15,
                       "Corrected K + reliability fallback": 13}
    require(set(campus_methods) == set(expected_campus), "Unexpected Campus methods")
    campus_lookup = {}
    for method in campus_methods:
        rows = [r for r in campus if r["method"] == method]
        require(len(rows) == 61 and {r["sample_id"] for r in rows} == set(ca_split), "Campus cohort: " + method)
        require(all(r["ground_truth"] == ca_gt[r["sample_id"]] for r in rows), "Campus GT mismatch")
    for split in ("dev", "eval", "all"):
        blur = {r["sample_id"]: r for r in campus if r["method"] == "Blur D"
                and (split == "all" or ca_split[r["sample_id"]] == split)}
        for method in campus_methods:
            rows = [r for r in campus if r["method"] == method and
                    (split == "all" or ca_split[r["sample_id"]] == split)]
            stats = metric(rows)
            stats.update(paired(rows, blur))
            stats["fallback_count"] = sum(r["fallback"].lower() == "true" for r in rows)
            if split == "eval":
                require(stats["correct"] == expected_campus[method], "Expected Campus final count")
            metrics.append(dict(experiment="campus_individual", split=split, kernel_size="", method=method, **stats))
            campus_lookup[(split, method)] = stats
    for saved in read_csv("campus/K_correction/summary.csv"):
        split = {"development": "dev", "adaptation_holdout": "eval", "all_61": "all"}[saved["split"]]
        actual = campus_lookup[(split, saved["method"])]
        check_summary(actual, saved, "Campus summary")
        require(actual["fixed"] == int(saved["repaired_vs_Blur"]) and
                actual["broken"] == int(saved["damaged_vs_Blur"]), "Campus paired summary")
        require(actual["fallback_count"] == int(saved["fallback_count"]), "Campus fallback count")
    old = {r["sample_id"]: r for r in campus if r["method"] == "Wiener: original K=0.1"}
    new = {r["sample_id"]: r for r in campus if r["method"] == "Wiener: corrected K"}
    require(all((old[s]["input_sha256"], old[s]["raw_prediction"]) ==
                (new[s]["input_sha256"], new[s]["raw_prediction"]) for s in ca_split), "Old/new K output differs")

    dev_ids = {sid for sid, split in ca_split.items() if split == "dev"}
    k_results = []
    for kval in (0.003, 0.01, 0.03, 0.1):
        rows = [r for r in candidates if float(r["K"]) == kval]
        require(len(rows) == 20 and {r["sample_id"] for r in rows} == dev_ids, "K candidate cohort")
        require(all(r["fallback"].lower() == "false" and r["restoration_applied"].lower() == "true"
                    and r["mode"] == "pure"
                    and r["method"] == "Estimated-kernel Wiener (forced candidate)"
                    for r in rows), "K selection must use forced restoration")
        require(all(r["psf_sha256"] == estimates[r["sample_id"]]["psf_sha256"] for r in rows), "K candidate PSF mismatch")
        stats = metric(rows)
        blur = {r["sample_id"]: r for r in campus if r["method"] == "Blur D" and r["sample_id"] in dev_ids}
        stats.update(paired(rows, blur))
        k_results.append(dict(K=kval, **stats))
    selected = sorted(k_results, key=lambda r: (-r["correct"], r["corpus_cer"], -r["K"]))[0]["K"]
    selection = read_json("campus/K_correction/selection.json")
    require(selected == selection["selected_K"] == 0.1, "Campus selected K mismatch")
    for saved in read_csv("campus/K_correction/development_K_comparison.csv"):
        actual = next(r for r in k_results if r["K"] == float(saved["K"]))
        check_summary(actual, saved, "Campus K comparison")
        require(actual["fixed"] == int(saved["repaired_vs_Blur"]) and
                actual["broken"] == int(saved["damaged_vs_Blur"]), "Campus K paired comparison")
    frozen = read_json("svhn/wiener/frozen_K.json")
    sv_candidates = read_csv("svhn/wiener/tables/K_candidates.csv")
    ranked = sorted(sv_candidates, key=lambda r: (-int(r["correct"]), float(r["corpus_cer"]), -float(r["K"])))
    require(float(ranked[0]["K"]) == frozen["K"] == 0.01, "SVHN frozen K summary mismatch")

    combined_split_rows = read_csv("combined_stage2/split.csv")
    unique(combined_split_rows, ["dataset", "sample_id"], "Combined split")
    combined_ids = {(r["dataset"], r["sample_id"]): r for r in combined_split_rows}
    require(len(combined_ids) == 560, "Combined split cohort")
    for dataset, split_map, gt_map in (("svhn", sv_split, original_gt), ("campus", ca_split, ca_gt)):
        subset = {sid: r for (ds, sid), r in combined_ids.items() if ds == dataset}
        require(set(subset) == set(split_map), "Combined source IDs mismatch")
        for sid, row in subset.items():
            require(row["split"] == split_map[sid] and row["ground_truth"] == gt_map[sid], "Combined historical mapping")
    for dataset, branches in (("svhn", ("bypass", "wiener", "cnn")),
                              ("campus", ("bypass", "wiener_forced", "wiener_fallback", "cnn"))):
        ids = set(sv_split if dataset == "svhn" else ca_split)
        for branch in branches:
            rows = [r for r in combined if r["dataset"] == dataset and r["branch"] == branch]
            require(len(rows) == len(ids) and {r["sample_id"] for r in rows} == ids, "Combined branch cohort")
            for r in rows:
                source = combined_ids[(dataset, r["sample_id"])]
                require(r["ground_truth"] == source["ground_truth"] and r["split"] == source["split"], "Combined row mapping")
    for saved in read_csv("combined_stage2/tables/summary.csv"):
        dataset, split, branch = saved["dataset"], saved["split"], saved["branch"]
        rows = [r for r in combined if r["dataset"] == dataset and r["branch"] == branch
                and (split == "all" or r["split"] == split)]
        bypass = {r["sample_id"]: r for r in combined if r["dataset"] == dataset and r["branch"] == "bypass"
                  and (split == "all" or r["split"] == split)}
        stats = metric(rows)
        stats.update(paired(rows, bypass))
        stats["fallback_count"] = sum(r["fallback"].lower() == "true" for r in rows)
        check_summary(stats, saved, "Combined summary")
        require(stats["fixed"] == int(saved["repaired_vs_stage1"]) and
                stats["broken"] == int(saved["damaged_vs_stage1"]), "Combined paired summary")
        require(stats["fallback_count"] == int(saved["fallback_count"]), "Combined fallback summary")
        metrics.append(dict(experiment="combined_stage2_" + dataset, split=split, kernel_size="",
                            method=branch, **stats))

    handoff = read_csv("combined_stage2/handoff_manifest.csv")
    handoff_map = unique(handoff, ["dataset", "sample_id", "branch"], "Handoff")
    require(len(handoff_map) == 1741, "Handoff row count")
    for r in combined:
        h = handoff_map[(r["dataset"], r["sample_id"], r["branch"])]
        require(h["ground_truth"] == r["ground_truth"] and h["split"] == r["split"], "Handoff labels")
        require(h["output_sha256"] == r["output_sha256"], "Handoff output hash mismatch")
    mapping = read_csv("combined_stage2/logs/label_split_mapping.csv")
    ca_source = {r["pair_id"]: r["source_id"] for r in mapping if r["dataset"] == "campus"}
    require(set(ca_source) == set(ca_split) and len(set(ca_source.values())) == 61, "Campus ID mapping")
    comparisons = []
    for dataset, historic in (("svhn", sv_split), ("campus", {ca_source[s]: v for s, v in ca_split.items()})):
        repo_rows = read_csv("verification/perspective_" + dataset + "_split.csv")
        field = "source_id" if dataset == "svhn" else "building_number"
        unique(repo_rows, [field], "Perspective " + dataset)
        perspective = {r[field]: r["split"] for r in repo_rows}
        require(set(historic) == set(perspective), "Perspective source cohort mismatch")
        for sid in sorted(historic, key=int):
            comparisons.append(dict(dataset=dataset, source_id=sid, motion_split=historic[sid],
                                    perspective_split=perspective[sid], same=historic[sid] == perspective[sid]))
    differences = [r for r in comparisons if not r["same"]]
    require(not any(r["dataset"] == "svhn" for r in differences), "SVHN split mismatch")
    require(sum(r["dataset"] == "campus" for r in differences) == 20, "Expected 20 Campus split differences")
    error_files = [r for r in files if Path(r["path"]).name in
                   ("execution_errors.csv", "model_errors.csv", "input_errors.csv",
                    "unresolved_errors.csv", "restoration_errors.csv", "input_issues.csv")]
    for item in error_files:
        require(not read_csv(item["path"]), "Historical error record: " + item["path"])

    return dict(status="passed", historical_files_checked=len(files), historical_bytes=sum(int(f["bytes"]) for f in files),
                candidate_psfs_checked=len(psfs), prediction_rows_checked=sum(map(len, (comp, cnn, campus, candidates, combined))),
                selected_campus_K=selected, campus_K_comparison=k_results, svhn_frozen_K=frozen["K"],
                old_vs_corrected_campus_outputs_identical=True, execution_errors=0,
                ocr_protocol=PROTOCOL, tesseract=envs[0]["tesseract_version"].splitlines()[0],
                metrics=metrics, split_comparison=comparisons, split_differences=differences,
                limitation="399 SVHN images were held out only from Wiener K selection; Campus holdout was previously inspected. Stage 3 uses a different Campus split and is not evaluated here.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Optional directory for derived JSON/CSV reports.")
    args = parser.parse_args()
    report = run()
    if args.output_dir:
        output = args.output_dir.resolve()
        require(output == (ROOT / "verification").resolve(), "Write reports only to this archive's verification directory")
        output.mkdir(parents=True, exist_ok=True)
        (output / "metric_verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for filename, rows in (("metric_verification.csv", report["metrics"]),
                               ("split_comparison.csv", report["split_comparison"])):
            fields = list(dict.fromkeys(k for row in rows for k in row))
            with (output / filename).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    print("PASS: {} original files ({} bytes), {} PSFs, {} prediction rows; no inference.".format(
        report["historical_files_checked"], report["historical_bytes"],
        report["candidate_psfs_checked"], report["prediction_rows_checked"]))
    print("Campus forced-candidate K = {}; SVHN frozen K = {}.".format(report["selected_campus_K"], report["svhn_frozen_K"]))
    print("SVHN split differences: 0. Campus split differences: 20.")
    for row in report["split_differences"]:
        print("  Campus {}: Motion {} / Perspective {}".format(
            row["source_id"], row["motion_split"], row["perspective_split"]))
    print("All archived summary counts, corpus CER, and checked paired counts match.")


if __name__ == "__main__":
    main()
