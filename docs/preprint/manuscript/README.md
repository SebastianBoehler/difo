# difo preprint manuscript (private until the owner's go)

* `main.tex`, `refs.bib`, `main.bbl` (bundled for arXiv), `main.pdf` (built draft).
* Red `[...]` marks open owner decisions; none may remain in a posted version.
* Build: `make` (pdflatex + bibtex). arXiv bundle: `make arxiv` → `difo-arxiv.tar.gz`
  (main.tex, main.bbl, figures; compiles standalone with pdflatex).
* Figures: `PUBSTYLE_DIR=<path to publications kit> make figures` (shared pubstyle.py).
* Derived data: `scripts/envelope.py` (run with difo-public's venv) → `../data/app-band-sweep/envelope.json`;
  `scripts/band_stats.py` → `../data/app-band-sweep/stats.json`.
* Every number is registered in the publication kit's `numbers.yaml`, section `difo:`.
