# Build the manuscript and the arXiv bundle (pdflatex + bundled .bbl; no shell escape).
PY ?= python3
# PUBSTYLE_DIR must point at the folder holding pubstyle.py
all: main.pdf
figures:
	$(PY) scripts/make_figures.py
main.pdf: main.tex refs.bib $(wildcard figures/*.pdf)
	pdflatex -interaction=nonstopmode main >/dev/null
	bibtex main >/dev/null
	pdflatex -interaction=nonstopmode main >/dev/null
	pdflatex -interaction=nonstopmode main | grep -E "Warning|Error" || true
arxiv: main.pdf
	rm -rf arxiv && mkdir -p arxiv/figures
	cp main.tex main.bbl arxiv/ && cp figures/*.pdf arxiv/figures/
	cd arxiv && tar czf ../difo-arxiv.tar.gz . && cd .. && rm -rf arxiv
clean:
	rm -f main.aux main.log main.out main.blg main.spl difo-arxiv.tar.gz
.PHONY: all figures arxiv clean
