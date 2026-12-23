.NOTPARALLEL:
PY ?= python3
export MPLCONFIGDIR := $(CURDIR)/build/mpl
export XDG_CACHE_HOME := $(CURDIR)/build/cache
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: all fetch analysis test check-tables verify
all: analysis verify
verify: test check-tables
fetch:
	$(PY) src/fetch_history.py --full
analysis:
	mkdir -p build/cache results manuscript/figures
	set -e; for script in history replay offsets mechanism_figure radius feedback robust_pool pooling_figure funding_gap gain solver_audit target_sensitivity block_comparison bands takeback survey_shapes policy_figures; do $(PY) src/$$script.py; done
	$(PY) extension/run.py
	$(PY) src/policy_intro.py --data extension/results --out manuscript/figures
	cp manuscript/figures/boundary.pdf manuscript/figures/Figure_2.pdf
	cp manuscript/figures/pooling.pdf manuscript/figures/Figure_3.pdf
test:
	$(PY) src/check.py
	$(PY) src/review_checks.py
	cd src && $(PY) -m unittest -v test_pool
	$(PY) -m unittest discover -s tests -v
check-tables:
	$(PY) src/check_tables.py

