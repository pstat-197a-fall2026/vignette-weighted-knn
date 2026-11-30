# viginette-weighted-knn
Vignette on distance-weighted k-nearest neighbors classification and hyperparameter tuning in R using tidymodels.

## Contributors
* Miles Reynolds
* Nic Chan
* Ruixi Zhang
* Katrina Topchiyan
* Daniel Nickolov

## Vignette Abstract

This vignette provides an introduction to *k*-NN (k-Nearest Neighbor) categorical classification, including a background on the tuning of *k* and the methodology of deciding on a value of *k*. In this vignette, we experiment with tuning parameters of *k* to explore how it affects different measures of interest, such as ROC-AUC and predictive accuracy. In doing this, we ultimately decide on a best value of *k* and report findings for classification results. By the end of this vignette, the reader should  be able to understand the methodologies motivating *k*-NN, how to test different values of *k* and deciding on a final value, and interpreting the results with respect to its limitations.

## Repository Contents

### Structure

```plaintext
vignette-weighted-knn/
  |--data
    |--processed
    |--raw
  |--scripts
  |--vignette-weighted-knn.html
  |--vignette-weighted-knn.qmd
  |--README.md
```

### Key Files

## References
1. Dudani, Sahibsingh A. "The Distance-Weighted *k*-Nearest-Neighbor Rule." *IEEE Transactions on Systems, Man, and Cybernetics* SMC-6, no. 4 (1976): 325-327. https://doi.org/10.1109/TSMC.1976.5408784.
2. Hechenbichler, Klaus, and Klaus Schliep. *Weighted k-Nearest-Neighbor Techniques and Ordinal Classification*. Discussion Paper 399, SFB 386, Ludwig-Maximilians-Universität München, 2004. https://doi.org/10.5282/ubm/epub.1769.
