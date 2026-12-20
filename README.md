# Robust Reward Scheduling under Endogenous Participation
## Hyperbolic Sharing and an Application to Bitcoin

Hung-Nghiep Tran, University of Information Technology, Vietnam National University, Ho Chi Minh City. Research draft 24, 21 December 2026.

[Read the preprint and supplement (22 pages)](Robust-Reward-Scheduling-v24.pdf) · [LaTeX](manuscript/main.tex) · [Supplement source](supplement/supplement.tex) · [Citation](CITATION.cff)

**Can a different reward schedule recover the same total value sooner without reducing funding for a common reserve?** Each claimant keeps part of the value recovered. Early recoveries can attract participants, but they also leave less to recover. We derive a sharp threshold for how strongly past settlements can increase future opportunities. Up to that threshold, a faster schedule must raise less. With linear participation and fixed endpoints, hyperbolic sharing uniquely maximizes this tolerance in continuous time when the claimant share declines immediately from full payment.

The analysis also measures what that simple rule costs. In one four-year example, hyperbolic sharing retains 97.93% of optimal deposits at 63.17% settlement. When refitted to settle half the pool, it retains 83.29%. The Bitcoin application compares deposit and payout timing on a common history.

## Reproduce the results

The [data](data/SOURCES.md), [reference results](results/), figures and LaTeX sources are included. After installing the dependencies, all analysis and tests run offline. The reference environment uses Python 3.10.13. Run these commands from the repository root.

    python3.10 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    make PY="$PWD/.venv/bin/python" all

| Target | What it does |
|---|---|
| `make all` | Regenerate 20 CSVs and five figures, then run the tests and reconcile the manuscript tables |
| `make verify` | Check the bundled results against the tests and reported numbers |
| `make pdf` | Build the 14-page main article and 8-page supplement as a single PDF |
| `make arxiv` | Rebuild the PDF and prepare the LaTeX source archive under build/ |
| `make fetch` | Optionally download the complete original monthly table and HTML, then check the 96 study weights |

Use `PY=/path/to/python` with Make to select a Python environment. The PDF targets require a TeX Live installation with latexmk, BibTeX, elsarticle and newtx, plus Poppler's pdfunite. Neither the paper nor any numerical target needs the optional download. See [data provenance](data/SOURCES.md) for source URLs, checksums and limitations. Differences in numerical libraries can affect the last digits of computed results.

## Evidence map

| Claim | Source and outputs |
|---|---|
| One reserve share per period | src/mechanism_figure.py, manuscript/figures/mechanism.pdf |
| Threshold and maximum radius | src/radius.py, radius_witness.csv, radius_frontier.csv, threshold.pdf |
| State-dependent pooling and nominal frontier | src/robust_pool.py, src/pooling_figure.py, robust_pool_frontier.csv, pooling_example.csv |
| External volume targets and feedback tolerance | src/target_sensitivity.py, robust_pool_prefix_ceilings.csv, robust_pool_target_sensitivity.csv (blank retention means the fitted hyperbola fails the feedback requirement) |
| Independent local optimization checks | src/solver_audit.py, audit_solver.csv, audit_precision.csv, audit_scaling.csv |
| Refinement and gap decomposition | src/funding_gap.py, funding_gap.csv |
| Faster rivals at 10% volume and response sensitivity | src/gain.py, gain.csv, gain_checks.csv, gain_local.csv, crossing.csv |
| Diffusion and repeated contacts | src/feedback.py, feedback_grid.csv, feedback_persistent.csv |
| Replay on fixed historical weights | data/SOURCES.md, src/history.py, src/replay.py, replay.csv |

All tabular outputs are in [results/](results/). See [vector figures](manuscript/figures/) for the plots. [Table checks](src/check_tables.py) connect numerical results to their reported values. [Tests](tests/) cover the model, inputs and numerical comparisons.

## Rights

Software, build scripts and usage instructions are available under the [MIT license](LICENSE). Original numerical outputs in results/ and the mechanism illustration in manuscript/figures/mechanism.pdf are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Hung-Nghiep Tran (2026), cite the paper, link the license and identify changes. The author retains copyright in the article, supplement, typesetting sources and remaining figures. For third-party data, see [sources and notices](data/SOURCES.md).
