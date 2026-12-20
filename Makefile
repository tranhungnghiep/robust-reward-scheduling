.NOTPARALLEL:
PY ?= python3
export MPLCONFIGDIR := $(CURDIR)/build/mpl
export XDG_CACHE_HOME := $(CURDIR)/build/cache
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: all fetch analysis test check-tables verify pdf arxiv
all: analysis verify
verify: test check-tables
fetch:
	$(PY) src/fetch_history.py --full
analysis:
	mkdir -p build/cache results manuscript/figures
	set -e; for script in history replay mechanism_figure radius feedback robust_pool pooling_figure funding_gap gain solver_audit target_sensitivity; do $(PY) src/$$script.py; done
test:
	$(PY) -m unittest discover -s tests -v
check-tables:
	$(PY) src/check_tables.py

PAPER = Robust-Reward-Scheduling-v24.pdf
pdf:
	mkdir -p build/main build/supplement
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/main main.tex
	cd supplement && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/supplement supplement.tex
	pdfunite build/main/main.pdf build/supplement/supplement.pdf build/$(PAPER)
	cp build/$(PAPER) $(PAPER)
arxiv: pdf
	$(PY) tools/arxiv.py
