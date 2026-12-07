# Biosaur2

Biosaur2 detects peptide-like isotope features in centroided LC-MS data and
reports one quantitative record per accepted feature. It uses MS1 signal for
abundance. In Hybrid mode, DDA MS2 precursor metadata and optional same-run
Percolator PSMs help connect or recover difficult features without copying MS2
fragment intensity into the measurement.

This repository extends [markmipt/biosaur2](https://github.com/markmipt/biosaur2)
with a complete Hybrid workflow: PSM-guided and unidentified-MS2 evidence,
target/decoy-controlled local recovery, three named abundance measures,
multi-run RT alignment, strong-to-weak feature matching, unified reusable caches, and
bounded multi-file execution. The strict upstream-style detector remains
available as `legacy` mode. See the
[current release notes](https://github.com/ATPs/biosaur2/blob/main/updates/2026-07-31.md)
and the earlier
[Hybrid validation record](https://github.com/ATPs/biosaur2/blob/main/updates/2026-07-30.md)
for scope and limitations.

## Install

```bash
pip install biosaur2
```

Biosaur2 0.7.0 supports Python 3.12.

DuckDB is recommended for Parquet and database output:

```bash
pip install 'biosaur2[duckdb]'
```

Input mzML files should contain centroided MS1 spectra. Hybrid mode also reads
DDA precursor metadata from MS2 spectra in the same mzML.

## Run

Strict untargeted detection defaults to TSV:

```bash
biosaur2 sample.mzML.gz
```

Hybrid mode defaults to Parquet and needs no PSM file:

```bash
biosaur2 sample.mzML.gz --feature-mode hybrid
```

Add a same-run Percolator target PSM table when available:

```bash
biosaur2 sample.mzML.gz \
  --feature-mode hybrid \
  --psm-path sample.percolator.target.psms.tsv \
  --fixed-mod C=UNIMOD:4 \
  --quant-method all \
  -o results/sample.features.parquet
```

Hybrid writes four primary files for this input:

- `results/sample.features.parquet`: feature coordinates, quality,
  and quantification.
- `results/sample.ms1.parquet`: MS1 scan IDs, RT seconds and total intensity.
- `results/sample.ms2_events.parquet`: feature-linked MS2 references, joined
  to features by `feature_idx`.
- `results/sample.identifications.parquet`: parsed PSM and direct-assay fields.

An MS2 event with neither a feature nor a PSM is counted in run summaries but
is not stored as a row. See
[Outputs and quantification](https://github.com/ATPs/biosaur2/blob/main/docs/outputs-and-quantification.md)
for several example rows from every output type.

Use one output format for all requested tables:

```bash
biosaur2 sample.mzML.gz --format tsv
biosaur2 sample.mzML.gz --format parquet
biosaur2 sample.mzML.gz --feature-mode hybrid --format duckdb
```

The automatic default is TSV for `legacy` and Parquet for `hybrid`. DuckDB
creates one `<stem>.biosaur2.duckdb` per input.

## Several runs

Hybrid project mode lets comparable files assist one another. Final strong
features establish retention-time alignment between runs. An aligned strong
feature in another run may support a weak feature candidate already measured
in the target run, but no peptide identity or source-run abundance is copied.

```bash
biosaur2 project run \
  --manifest runs.tsv \
  --output-dir results \
  --project-db results/project.duckdb \
  --mode hybrid \
  --workers 16

biosaur2 project validate --project-db results/project.duckdb
```

Each input receives its own features, MS1, linked-MS2 and identifications
outputs. The project database records their paths, run status, alignment and
weak-feature rescue summaries. Read
[Project workflow](https://github.com/ATPs/biosaur2/blob/main/docs/project-workflow.md)
for the manifest and the difference between same-run search and cross-run
matching.

## Cache reuse and temporary files

`--temp-dir` controls where Biosaur2 writes per-run scratch files (DuckDB
output staging and spill directories, OpenMS rescue temp files, and—when
neither `--cache-dir` nor `--keep-cache` is explicitly specified—the temporary
raw-MS1 workspace). It defaults to `.` (the current working directory), creates
a hidden per-invocation subdirectory (`.biosaur2-tmp-*`), and deletes it
automatically on exit. On HPC servers with local NVMe scratch storage, point
`--temp-dir` at the SSD:

```bash
biosaur2 sample.mzML.gz --feature-mode hybrid --workers 20 --temp-dir /fastIO
```

`--cache-dir` stores reusable raw-MS1, strict-stage, candidate and project
caches under one root. It defaults to `.biosaur2_cache` in the current
directory and is cleaned after the job unless `--keep-cache` is set. Add
`--keep-cache` to retain compatible layers across repeated runs:

```bash
biosaur2 sample.mzML.gz --feature-mode hybrid \
  --cache-dir .biosaur2_cache --keep-cache \
  -o results/first.features.parquet

biosaur2 sample.mzML.gz --feature-mode hybrid \
  --cache-dir .biosaur2_cache --keep-cache \
  -o results/recheck.features.parquet
```

The second command reuses fingerprint-compatible layers and logs each cache
hit. A changed scientific option (including `--raw-ms1-intensity-dtype`)
invalidates only dependent layers. A new output path avoids overwriting the
first result.

## Performance, parallelism, and portable Rust engine

### Native Rust/Rayon acceleration

Biosaur2 ships with a compiled Rust native extension (`biosaur2._native`, built
with PyO3 and Rayon) that accelerates the CPU- and memory-intensive stages of
both Legacy and Hybrid workflows while keeping exact scientific thresholds and
deterministic outputs:

- **Streaming mzML / mzML.gz ingestion**: pure-Rust gzip decompression
  (`flate2`/`miniz_oxide`), byte-level XML/cvParam parsing, Numpress decoding
  (linear, pic, slof), and parallel batch decoding directly into compact CSR
  `RawMS1Store` arrays (sharing MS1 arrays zero-copy with the detector whenever
  no RT/m/z filter alters them).
- **Hill detection, valley splitting, and CSR indexing**: parallel adjacent-scan
  matching, linear-time hill label propagation, counting-sort CSR grouping,
  parallel valley splitting, summary statistics, and flat CSR m/z & ion-mobility
  bin indices (eliminating hundreds of millions of Python objects).
- **Isotope clustering & conflict selection**: dynamic work-stealing Rayon
  isotope discovery over flat CSR bins plus deterministic greedy conflict
  selection.
- **Residual ownership & quantification**: parallel binary-search raw-point
  footprint mapping with ordered direct commits into `ResidualMS1Ledger`
  (removing per-worker array duplication and temporary `.npy` spill files) and
  parallel baseline-corrected area/apex quantification.
- **Generic MS2 association & local recovery**: parallel target/decoy strict
  association over a shared scan-point index and parallel local envelope
  refinement with closed-form 1D/2D Gram-matrix NNLS deconvolution.

### Scaling `--workers` and tuning memory

`--workers` is the total CPU worker budget and defaults to `4`. With the Rust
engine enabled, a single run scales efficiently to `20–40` threads using
shared-memory Rayon threads instead of multi-process `fork()` copies, producing
deterministic results independent of `--workers`. Rayon thread pools are scoped
per kernel call and join all OS threads before returning to Python so
multiprocessing, DuckDB, and OpenMS rescue never experience thread
oversubscription or unsafe post-thread `fork()`.

With several input files, Biosaur2 shares `--workers` across files (targeting
about four workers per active file). A Project may request up to three times
the host's logical CPU count so serial phases can overlap while CPU and memory
admission prevent sustained saturation.

Biosaur2 CLI commands set OpenMP, BLAS, NumExpr, vecLib and Arrow CPU/I/O
thread pools to one before loading numerical libraries. DuckDB output staging
closes its unused default connection, sets `temp_directory` under `--temp-dir`,
and uses the effective run worker allocation for its configured connection.

To reduce memory usage further on very large LC-MS runs in Hybrid mode, you can
opt in to 32-bit raw-MS1 intensity storage:

```bash
biosaur2 sample.mzML.gz --feature-mode hybrid \
  --workers 20 --temp-dir /fastIO --raw-ms1-intensity-dtype float32
```

`--raw-ms1-intensity-dtype` defaults to `float64` (exact double precision).
Setting `float32` halves the RAM and cache disk size of the raw MS1 intensity
array (~7 significant digits) while keeping chromatographic trace accumulation,
NNLS deconvolution, and the residual ownership ledger in `float64`.

### Portable static linking (RHEL 8 / 9 / 10) and Cython fallback

The Rust extension is engineered for maximum Linux binary portability:

- Pure-Rust dependencies only (no external `libz.so`, `libstdc++.so`, or
  `libomp.so` runtime links).
- Links with `-static-libgcc -Wl,--as-needed` and zero embedded RPATH/RUNPATH
  entries; dynamic dependencies are strictly limited to core OS libraries
  present on every RHEL 8/9/10 host (`libc.so.6`, `libm.so.6`, `libgcc_s.so.1`,
  `ld-linux-x86-64.so.2`).
- Official Linux release wheels are built inside `manylinux_2_28` (glibc 2.28),
  so a single wheel runs directly across **RHEL 8, RHEL 9, and RHEL 10** (and
  compatible Rocky/Alma/Oracle/Debian/Ubuntu distributions).

When building from source on a Linux host with Conda active, `build_support.py`
automatically avoids Conda's newer glibc cross-linker in favor of `/usr/bin/gcc`
(override with `BIOSAUR2_RUST_LINKER=/path/to/cc`). To require Rust during
build (fail instead of falling back to Cython), set `BIOSAUR2_REQUIRE_RUST=1`.

The original Cython (`cutils.pyx`) and Python reference paths remain intact as
a fallback. To disable the Rust extension at build time or runtime (for
diagnostics or A/B comparison), set:

```bash
BIOSAUR2_DISABLE_RUST=1 biosaur2 sample.mzML.gz --feature-mode hybrid
```

## Learn the terms

- [Getting started](https://github.com/ATPs/biosaur2/blob/main/docs/getting-started.md): MS1/MS2, feature, PSM, required
  PSM columns, peptide notation, and fixed modifications.
- [Parameter guide](https://github.com/ATPs/biosaur2/blob/main/docs/parameters.md): everyday and `--help-all` options,
  including the distinct q-value families and local width `auto`.
- [Hybrid workflow](https://github.com/ATPs/biosaur2/blob/main/docs/hybrid-workflow.md): association, target/decoy and
  local recovery.
- [Project workflow](https://github.com/ATPs/biosaur2/blob/main/docs/project-workflow.md): cross-run assistance and cache
  reuse.
- [Outputs and quantification](https://github.com/ATPs/biosaur2/blob/main/docs/outputs-and-quantification.md): every file,
  sample rows, units and queries.
- [Algorithm design](https://github.com/ATPs/biosaur2/blob/main/design.md): authoritative implementation contract.

Run `biosaur2 --help` for everyday controls and `biosaur2 --help-all` for all
advanced and diagnostic controls.

## Citation

Abdrakhimov et al., “Biosaur: An open-source Python software for liquid
chromatography-mass spectrometry peptide feature detection with ion mobility
support.” https://doi.org/10.1002/rcm.9045
