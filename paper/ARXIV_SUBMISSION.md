# Archiving and Submission Notes

- **Zenodo Record (v2):** https://zenodo.org/records/24818666
- **Version 2 DOI:** `10.5281/zenodo.24818666` ([https://doi.org/10.5281/zenodo.24818666](https://doi.org/10.5281/zenodo.24818666))
- **Concept DOI (All Versions):** `10.5281/zenodo.24807290` ([https://doi.org/10.5281/zenodo.24807290](https://doi.org/10.5281/zenodo.24807290))
- **Source Manuscript:** [main.tex](main.tex)

## Compiling the LaTeX Manuscript

`paper/main.tex` is self-contained (inline TikZ/PGFPlots figures and embedded `thebibliography`) and compiles directly with `pdfLaTeX` (e.g., on Overleaf or TeX Live 2023+):

```bash
pdflatex main.tex
pdflatex main.tex
```

## Submitting to arXiv (`cs.LG` / `math.OC`)

1. Upload `paper/main.tex` as a single source file on arXiv (or export the source archive from Overleaf).
2. Select primary category `cs.LG` (Machine Learning) and cross-list `math.OC` (Optimization and Control).
3. In the arXiv Comments field, include the Zenodo DOI and official repository URL:
   `Code: https://github.com/sarsvankelsion/wiener-muon | Zenodo DOI: 10.5281/zenodo.24818666`
4. Preview the arXiv-compiled PDF before final submission.
