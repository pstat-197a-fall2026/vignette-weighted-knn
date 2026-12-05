# vignette-weighted-knn
Vignette on distance-weighted k-nearest neighbors classification and hyperparameter tuning in R using tidymodels.

## Contributors
* Miles Reynolds
* Nic Chan
* Ruixi Zhang
* Katrina Topchiyan
* Daniel Nickolov

## Vignette Abstract

This vignette provides an introduction to distance-weighted *k*-NN (*k*-Nearest Neighbor) categorical classification, including a background on the tuning of *k* and the methodology of deciding on a value of *k*. Using a balanced sample of 2,700 Spotify tracks across six playlist genres and nine audio features, we experiment with tuning neighborhood sizes (*k*) and comparing standard equal-vote voting against inverse-distance weighting across metrics such as ROC-AUC and predictive accuracy. In doing this, we select an optimal value of *k = 51* with inverse-distance weighting (0.7951 cross-validated ROC-AUC) and report classification results on the held-out test set (44.8% accuracy and 0.783 ROC-AUC). By the end of this vignette, the reader should be able to understand the methodologies motivating distance-weighted *k*-NN, how to test different values of *k* and decide on a final model, and how to interpret the results with respect to its limitations.

## Repository Contents

### Structure

```plaintext
vignette-weighted-knn/
  |--data                                 
    |--processed                          cleaned and reduced data sample (in folder)
    |--raw                                raw data file (in folder)
  |--scripts
    |--data-cleaning.R                    script that cleans the raw Spotify dataset and generates spotify_sample.csv
    |--vignette-script.R                  line-annotated script that reproduces every result in the vignette
    |--drafts
  |--vignette.html                        the rendered vignette 
  |--vignette.qmd                         the vignette (qmd source)
  |--README.md
  |--vignette-weighted-knn.Rproj          RStudio project file
  |--LICENSE
  |--.gitignore
```

### Key Files
1. **`vignette.html`**: The primary rendered HTML vignette containing the conceptual overview, code demonstrations, tables, and visualizations. Open this file in any web browser to view the completed document.

2. **`vignette.qmd`**: The Quarto source document used to generate `vignette.html`. Rendering this file reproduces the formatted narrative and outputs (requires `tidyverse`, `tidymodels`, and `kknn`).

3. **`scripts/vignette-script.R`**: A standalone, line-annotated R script extracted from `vignette.qmd` that reproduces all analyses, tables, and figures end-to-end.

4. **`scripts/data-cleaning.R`**: The preprocessing script that filters the raw Spotify dataset, removes missing or duplicate tracks, and samples 450 songs per genre to produce `data/processed/spotify_sample.csv`.

5. **`data/processed/spotify_sample.csv`**: The balanced 2,700-song dataset (across six genres and nine audio predictors) used directly in the vignette.

## References
1. Dudani, Sahibsingh A. "The Distance-Weighted *k*-Nearest-Neighbor Rule." *IEEE Transactions on Systems, Man, and Cybernetics* SMC-6, no. 4 (1976): 325-327. https://doi.org/10.1109/TSMC.1976.5408784.
2. Hechenbichler, Klaus, and Klaus Schliep. *Weighted k-Nearest-Neighbor Techniques and Ordinal Classification*. Discussion Paper 399, SFB 386, Ludwig-Maximilians-Universität München, 2004. https://doi.org/10.5282/ubm/epub.1769.
