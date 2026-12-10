PY ?= python
export PYTHONPATH := src

.PHONY: install data eda dashboard test all clean

install:      ## install dependencies
	$(PY) -m pip install -r requirements.txt

data:         ## regenerate the CSVs in data/ (seeded, identical every run)
	$(PY) -m spectra.generate

eda:          ## re-run the EDA notebook in place (also rebuilds the dashboard)
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_spectra_eda.ipynb

dashboard:    ## rebuild dashboard/index.html only
	$(PY) -m spectra.dashboard

test:         ## data integrity checks
	$(PY) -m pytest -q

all: data eda test
