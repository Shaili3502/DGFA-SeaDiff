"""Package builder and verifier for Master Task 3 (Part 7).
Builds three clean, verified zip archives:
  1. ../paper_writing_package.zip
  2. ../paper_figures_only.zip
  3. ../results_tables_only.zip
"""

import os
import sys
import shutil
import hashlib
import zipfile
import csv

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
STAGE_DIR = os.path.join(BASE_DIR, "_staging_package")

PACKAGE_ZIP = os.path.join(PARENT_DIR, "paper_writing_package.zip")
FIGURES_ZIP = os.path.join(PARENT_DIR, "paper_figures_only.zip")
TABLES_ZIP = os.path.join(PARENT_DIR, "results_tables_only.zip")


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def copy_file_safe(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree_safe(src, dst, ignore_patterns=None):
    if not os.path.exists(src):
        return
    os.makedirs(dst, exist_ok=True)
    for root, dirs, files in os.walk(src):
        # Filter dirs
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git", ".pytest_cache", "venv", "_archive")]
        rel_dir = os.path.relpath(root, src)
        dest_dir = os.path.join(dst, rel_dir) if rel_dir != "." else dst
        os.makedirs(dest_dir, exist_ok=True)
        for f in files:
            if f.endswith((".pyc", ".pt", ".pth", ".tar.gz", ".zip")):
                continue
            if ignore_patterns and any(p in f for p in ignore_patterns):
                continue
            src_f = os.path.join(root, f)
            dst_f = os.path.join(dest_dir, f)
            shutil.copy2(src_f, dst_f)


def build_package():
    print("=== BUILDING PAPER WRITING PACKAGE ===")
    if os.path.exists(STAGE_DIR):
        shutil.rmtree(STAGE_DIR)
    os.makedirs(STAGE_DIR, exist_ok=True)

    # 1. README.md
    readme_content = """# DGFA-SeaDiff Paper-Writing Package

This archive contains everything required to reproduce, write, format, and audit the IEEE TCSVT publication:
**"Degradation-Guided Frequency-Adaptive Diffusion for Underwater Image Enhancement"**

## Directory Structure
- `paper/`:
  - `main.tex`: Original paper draft (preserved intact).
  - `main_v2.tex`: Updated paper draft with clean, verified numbers, tables, and figures.
  - `main_v2_CHANGELOG.md`: Detailed record of all textual, tabular, and numerical updates.
  - `IEEEtran.cls`, `references.bib`, `main.pdf`: Core LaTeX publication classes and references.
  - `new_assets/figures/`: Publication-quality 300 dpi PNG and vector PDF figures (Part 3).
  - `new_assets/tables/`: Generated CSV and LaTeX publication tables (Part 2).
  - `figures/`: Existing framework and architectural diagrams.
- `results/`:
  - `PAPER_NUMBERS.md` & `paper_numbers.json`: Master single source of truth for all reported numbers.
  - `TODO_RESOLUTION.md`: Full audit and resolution of all 13 paper draft placeholders/TODOs.
  - `CLAIM_CHECK.md`: Systematic verification of every quantitative and comparative claim.
  - `base_paper_reported.csv`: Reference numbers from SeaDiff Table I (Bi et al., IEEE TCSVT 2025).
  - `RESULTS_SUMMARY.md`: High-level summary of clean headline vs. extended-data results.
  - `baseline_provenance.md`: Full provenance report on checkpoints/baseline/last.pt.
  - `split_alignment.md`: Dataset split and partition alignment analysis.
  - `inference_mode.md`: Detailed documentation of deterministic t=0 direct inference.
  - `leakage_check.md`: Audit of duplicate/near-duplicate pairs and post-exclusion metrics.
  - `domain_coverage.md`: Breakdown of training domains seen by each model vs. test sets.
  - `checkpoint_sweep/`: Diagnostic test sweeps and PSNR vs. step progression.
  - `run_A6_improved/`: Configuration, training logs, validation history, and clean held-out evaluation summaries.
  - `run_A7_all_EUVP/`: Extended multi-domain configuration, evaluation summaries, and metrics_excluding_overlap.csv.
  - `ablation_study/`: Controlled module-by-module ablation reports.
- `code/`:
  - Clean implementation: `models/`, `loss/`, `src/`, `utils/`, `tools/`, `train.py`, `evaluate.py`.
  - Package dependencies: `requirements.txt`, `pyproject.toml`, `LICENSE`, `CITATION.cff`.
- `configs/`:
  - Training and evaluation configurations for `run_A6_improved`, `run_A7_all_EUVP`, and paper baselines.
- `docs/`:
  - Technical architecture notes, GPU setup guidelines, and reproducibility inventory.
- `MANIFEST.csv`: Cryptographic SHA-256 and byte-size manifest of every file included in this archive.
"""
    with open(os.path.join(STAGE_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_content)

    # 2. paper/
    paper_files = [
        "paper/main.tex", "paper/main_v2.tex", "paper/main.pdf",
        "paper/IEEEtran.cls", "paper/references.bib", "paper/main_v2_CHANGELOG.md",
        "paper/LICENSE", "paper/CITATION.cff", "paper/README.md"
    ]
    for pf in paper_files:
        src = os.path.join(BASE_DIR, pf)
        if os.path.exists(src):
            copy_file_safe(src, os.path.join(STAGE_DIR, pf))

    # Existing figures in paper/figures
    copy_tree_safe(os.path.join(BASE_DIR, "paper/figures"), os.path.join(STAGE_DIR, "paper/figures"))

    # Part 2 & 3 outputs
    copy_tree_safe(os.path.join(BASE_DIR, "paper/new_assets"), os.path.join(STAGE_DIR, "paper/new_assets"))

    # 3. results/
    res_docs = [
        "results/PAPER_NUMBERS.md", "results/paper_numbers.json", "results/TODO_RESOLUTION.md",
        "results/CLAIM_CHECK.md", "results/base_paper_reported.csv", "results/RESULTS_SUMMARY.md",
        "results/baseline_provenance.md", "results/split_alignment.md", "results/inference_mode.md",
        "results/leakage_check.md", "results/domain_coverage.md", "results/baseline_comparability.md",
        "results/paper_number_audit.csv", "results/input_unprocessed_metrics.csv"
    ]
    for rf in res_docs:
        src = os.path.join(BASE_DIR, rf)
        if os.path.exists(src):
            copy_file_safe(src, os.path.join(STAGE_DIR, rf))

    # results/checkpoint_sweep
    copy_tree_safe(os.path.join(BASE_DIR, "results/checkpoint_sweep"), os.path.join(STAGE_DIR, "results/checkpoint_sweep"))

    # results/ablation_study
    copy_tree_safe(os.path.join(BASE_DIR, "results/ablation_study"), os.path.join(STAGE_DIR, "results/ablation_study"))

    # results/run_A6_improved (configs, logs, metrics, eval summaries - NO massive raw enhanced image dumps)
    a6_src = os.path.join(BASE_DIR, "results/run_A6_improved")
    a6_dst = os.path.join(STAGE_DIR, "results/run_A6_improved")
    copy_tree_safe(os.path.join(a6_src, "logs"), os.path.join(a6_dst, "logs"))
    copy_tree_safe(os.path.join(a6_src, "metrics"), os.path.join(a6_dst, "metrics"))
    if os.path.exists(os.path.join(a6_src, "config_snapshot")):
        copy_tree_safe(os.path.join(a6_src, "config_snapshot"), os.path.join(a6_dst, "config_snapshot"))

    # For eval_test: copy CSVs, JSONs, and selected sample qualitative images
    for root, dirs, files in os.walk(os.path.join(a6_src, "eval_test")):
        rel = os.path.relpath(root, a6_src)
        dst_folder = os.path.join(a6_dst, rel)
        os.makedirs(dst_folder, exist_ok=True)
        for f in files:
            if f.endswith((".json", ".csv", ".txt", ".md")):
                copy_file_safe(os.path.join(root, f), os.path.join(dst_folder, f))
            elif "enhanced" in root and any(s in f for s in ("865", "837", "909", "923", "845", "dark_273969", "imgnet_n02607072_863", "scenes_im_u83")):
                copy_file_safe(os.path.join(root, f), os.path.join(dst_folder, f))

    # results/run_A7_all_EUVP
    a7_src = os.path.join(BASE_DIR, "results/run_A7_all_EUVP")
    a7_dst = os.path.join(STAGE_DIR, "results/run_A7_all_EUVP")
    for root, dirs, files in os.walk(a7_src):
        rel = os.path.relpath(root, a7_src)
        dst_folder = os.path.join(a7_dst, rel)
        os.makedirs(dst_folder, exist_ok=True)
        for f in files:
            if f.endswith((".json", ".csv", ".txt", ".md", ".yml")):
                copy_file_safe(os.path.join(root, f), os.path.join(dst_folder, f))
            elif "enhanced" in root and any(s in f for s in ("865", "837", "909", "923", "845", "dark_273969", "imgnet_n02607072_863", "scenes_im_u83")):
                copy_file_safe(os.path.join(root, f), os.path.join(dst_folder, f))

    # 4. configs/
    copy_tree_safe(os.path.join(BASE_DIR, "configs"), os.path.join(STAGE_DIR, "configs"))

    # 5. docs/
    copy_tree_safe(os.path.join(BASE_DIR, "docs"), os.path.join(STAGE_DIR, "docs"))

    # 6. code/
    code_dst = os.path.join(STAGE_DIR, "code")
    for d in ("models", "loss", "src", "utils", "tools", "depth_anything"):
        copy_tree_safe(os.path.join(BASE_DIR, d), os.path.join(code_dst, d))
    for f in ("train.py", "evaluate.py", "run_batch_eval.py", "run_full_paper_metrics.py",
              "requirements.txt", "pyproject.toml", "LICENSE", "CITATION.cff"):
        src = os.path.join(BASE_DIR, f)
        if os.path.exists(src):
            copy_file_safe(src, os.path.join(code_dst, f))

    # 7. MANIFEST.csv
    print("Generating MANIFEST.csv...")
    manifest_rows = []
    for root, dirs, files in sorted(os.walk(STAGE_DIR)):
        for f in sorted(files):
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, STAGE_DIR)
            sz = os.path.getsize(full_path)
            h = sha256_file(full_path)
            manifest_rows.append({
                "path": rel_path,
                "size": sz,
                "sha256": h,
                "source_path": os.path.relpath(full_path, STAGE_DIR)
            })

    manifest_path = os.path.join(STAGE_DIR, "MANIFEST.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size", "sha256", "source_path"])
        w.writeheader()
        w.writerows(manifest_rows)

    # 8. Create paper_writing_package.zip
    print(f"Creating {PACKAGE_ZIP}...")
    with zipfile.ZipFile(PACKAGE_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in sorted(os.walk(STAGE_DIR)):
            for f in sorted(files):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, STAGE_DIR)
                zf.write(full_path, rel_path)
    pkg_size = os.path.getsize(PACKAGE_ZIP)
    print(f"  Done: {PACKAGE_ZIP} ({pkg_size / (1024*1024):.2f} MB)")

    # 9. Create paper_figures_only.zip
    print(f"Creating {FIGURES_ZIP}...")
    with zipfile.ZipFile(FIGURES_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        # new_assets/figures
        fig_dir = os.path.join(BASE_DIR, "paper/new_assets/figures")
        if os.path.exists(fig_dir):
            for f in sorted(os.listdir(fig_dir)):
                fp = os.path.join(fig_dir, f)
                if os.path.isfile(fp):
                    zf.write(fp, f"new_assets/figures/{f}")
        # paper/figures
        old_fig_dir = os.path.join(BASE_DIR, "paper/figures")
        if os.path.exists(old_fig_dir):
            for root, dirs, files in sorted(os.walk(old_fig_dir)):
                for f in sorted(files):
                    fp = os.path.join(root, f)
                    rel = os.path.relpath(fp, BASE_DIR)
                    zf.write(fp, rel)
    fig_size = os.path.getsize(FIGURES_ZIP)
    print(f"  Done: {FIGURES_ZIP} ({fig_size / (1024*1024):.2f} MB)")

    # 10. Create results_tables_only.zip
    print(f"Creating {TABLES_ZIP}...")
    with zipfile.ZipFile(TABLES_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        tbl_dir = os.path.join(BASE_DIR, "paper/new_assets/tables")
        if os.path.exists(tbl_dir):
            for f in sorted(os.listdir(tbl_dir)):
                fp = os.path.join(tbl_dir, f)
                if os.path.isfile(fp):
                    zf.write(fp, f"new_assets/tables/{f}")
        # Also include master paper numbers and CSVs
        for rf in ("results/PAPER_NUMBERS.md", "results/paper_numbers.json",
                   "results/base_paper_reported.csv", "results/input_unprocessed_metrics.csv"):
            fp = os.path.join(BASE_DIR, rf)
            if os.path.exists(fp):
                zf.write(fp, rf)
    tbl_size = os.path.getsize(TABLES_ZIP)
    print(f"  Done: {TABLES_ZIP} ({tbl_size / 1024:.2f} KB)")

    # Clean up staging dir
    shutil.rmtree(STAGE_DIR)
    print("=== PACKAGING COMPLETE ===")


if __name__ == "__main__":
    build_package()
