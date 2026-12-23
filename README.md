# Robust Reward Scheduling for Asset Recovery: Hyperbolic Policies and Sharp Approximation Guarantees

Hung-Nghiep Tran · Research preprint v39 · 23 December 2026

[Read the paper and supplement](Robust-Reward-Scheduling-v39.pdf) · [Article source](manuscript/Paper-A-v39.tex) · [Supplement source](supplement/Paper-A-v39-Supplement.tex) · [Earlier preprint](https://arxiv.org/abs/2612.33561v1)

How much does a recovery program pay for a reward rule that people can check for themselves? Under hyperbolic sharing, the claimant keeps one share and the reserve gains one share per period of delay. Shifting the curve and fitting a small number of segments lets a planner accommodate collection deadlines.

This version develops a test for time-varying reward limits, an exact optimization benchmark and sharp bounds on how much reserve funding simple policies retain. The phone collection model compares the cost of two segments with the cost of fixing the first offer. The Bitcoin example compares payment timing under a common funding target using historical flows held fixed.

## Reproduce the results

Use Python 3.10 (tested with 3.10.13) in a fresh environment with GNU Make. From the extracted directory run

    python3.10 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    shasum -a 256 -c data/SHA256SUMS
    make PY=.venv/bin/python all

The analysis and tests run offline after dependency installation. Make writes new CSV files under results/ and PDF plots under manuscript/figures/. The optional command make PY=.venv/bin/python fetch retrieves the longer public source series for inspection. The default analysis only needs the included input files. See data/SOURCES.md for provenance and usage terms.

For a quick check of the shipped results run make PY=.venv/bin/python verify. This runs the unit tests and checks numerical claims against the article and supplement sources in manuscript/ and supplement/.


## Article and supplement

- For the exact and shifted comparisons, run the commands in extension/README.md. That file details the parameter grids, external milestones, fixed-target constructions, independent enumeration, feasibility checks and frozen-policy replays. The extension is also part of make all.
- Table 1 summarizes the decision rules and Table 5 compares the cited proposals. Table 2 uses extension/results/baseline.csv and dense.csv. Table 3 uses summary.csv. Table 4 uses extension/results/phone.csv. The opening-offer comparison in Section 8.1 uses extension/results/phone_opening.csv. Table 6 uses results/replay.csv for the historical profile at T = 12 months and phase = 0.5. Each rule uses the same 96 monthly weights and total deposits. For the separate comparison of preassigned shifts in Supplement S5.2, use results/offsets.csv. The phone application is a planning scenario, not observed outcomes. No individual survey records are used.
- Figures 1 and 4 are produced by src/policy_intro.py, Figure 2 by src/policy_figures.py and Figure 3 by src/pooling_figure.py. The Makefile places all four in manuscript/figures under the filenames used by the article. Other plots are supporting diagnostics.
- Additional scripts in src/ cover the feedback tests, constrained optimization checks, timing, refinement, and the supplementary comparisons. src/replay.py fits equal-budget comparators ex post and src/offsets.py uses preassigned shifts.
- The supplied CSV files are reference outputs. Small numerical differences across platforms are possible. No source download is required. The bundled data and their licenses are documented in data/SOURCES.md.

## Cross-checks for the supplement

S1 checks the price test against a linear program. S2 uses the pooling and target-sensitivity checks. S3 gives the proof and extension/sharp.py implements the numerical checks. S4 documents the design in extension/run.py. S5 reproduces the historical comparison and distinguishes fitting a schedule from evaluating fixed offers. For S3 absolute losses use extension/results/construction.csv. For Table S4 and the local alternative use extension/results/cent_offers.csv. For Table S3, use extension/results/phone.csv at the central calibration and vary actual_s. The checker compares unrounded model outputs with the printed rows. The scripts for grid refinement and the faster-rival comparison provide additional diagnostics outside the five supplementary sections. No AI service is called to reproduce the tables or figures.

Figure 1 shows how a fixed unit of value is divided at 0, T, 2T, 3T and 4T. In Figure 2B the shaded intervals refer to the middle trajectory. Each of the three curves has an eight-month decline. The full-payment interval in that experiment is endogenous. An externally mandated grace period would precede the calculation.

The checks in extension/diagnostics.py generate extension/results/band_audit.csv (S2) and campaign.csv (S5). The former compares the three-date optimizer with direct minimization. The latter separates a deterministic funding guarantee from the probability of reaching realized counts under independent participation. For phone.csv, planning_radius refers to the original fit and replay_radius uses the new response at unchanged offers.

For the two ways to reduce uptake at EUR 10 from .90 to .80 in Section 8.1, see extension/results/response_stress.csv and the last paragraph of extension/README.md. The tests compare the fixed-anchor results with phone.csv and the uniform results with exact proportional scaling.

## Build the paper

Use TeX Live with latexmk, elsarticle, biblatex-apa and Biber, and Poppler for pdfunite. The source directories include the figures. Run from the repository root.

    (cd manuscript && latexmk -pdf -halt-on-error Paper-A-v39.tex)
    (cd supplement && latexmk -pdf -halt-on-error Paper-A-v39-Supplement.tex)
    mkdir -p build
    pdfunite manuscript/Paper-A-v39.pdf supplement/Paper-A-v39-Supplement.pdf build/paper.pdf

## Attribution and reuse

The author's code, build scripts and usage instructions are distributed under the [MIT license](LICENSE). The author retains copyright in the manuscript, supplement, typesetting sources and figures, subject to licenses already granted for earlier material. The previously released outputs retain their original terms. Third-party inputs retain their own terms. See [data sources and notices](data/SOURCES.md).
