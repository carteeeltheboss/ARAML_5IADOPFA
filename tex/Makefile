# LaTeX Presentation Makefile for EMSI Beamer Deck
.PHONY: all clean

all: presentation.pdf

presentation.pdf: presentation.tex
	pdflatex -interaction=nonstopmode -halt-on-error presentation.tex
	pdflatex -interaction=nonstopmode -halt-on-error presentation.tex

clean:
	rm -f *.aux *.log *.nav *.out *.snm *.toc *.vrb *.lof *.synctex.gz
