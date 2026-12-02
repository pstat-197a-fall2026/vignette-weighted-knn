#' ---
#' title: "Distance-Weighted K-Nearest Neighbors Classification in R"
#' author: "Miles Reynolds, Nic Chan, Ruixi Zhang, Katrina Topchiyan, Daniel Nickolov"
#' format:
#'   html:
#'     toc: true
#'     toc-depth: 3
#'     code-fold: false
#'     embed-resources: true
#' execute:
#'   warning: false
#'   message: false
#' ---
#' 
## ----------------------------------------------------------------------------------
#| label: draft-setup
#| include: false

library(tidymodels)
library(tidyverse)
library(kknn)

setwd(here::here())
source("scripts/drafts/split-and-recipe.R")


#' 
#' This vignette is about distance-weighted k-nearest neighbors classification and hyperparameter tuning in R using tidymodels.
#' 
#' ## Conceptual Overview
#' 
#' ### Standard K-Nearest Neighbors
#' 
#' In standard KNN, or "equal-vote" KNN, the algorithm computes distances to all observations in the training data, selects the $k$ nearest neighbors, and then classifies the observation based on the observed outcomes. This can be equivalently written as
#' 
#' $$
#' \begin{aligned}
#' \hat{f}_k(x)&=\frac{1}{k}\sum_{i\in \mathcal{N}_k(x)}f(x_i) \\ 
#' \mathcal{N}_k(x_i)&=\mathop{\mathrm{arg\,min}}_{S\subseteq \{1,\ldots, n\}, |S|=k} \sum_{i\in S}d(\mathbf{x}_i, \mathbf{x}')
#' \end{aligned}
#' $$
#' 
#' where $\mathcal{N}_k(x)$ represents the set of indices of the $k$ nearest observations to the observation of interest $x_i$, with $d(\mathbf{x_i}, \mathbf{x}')$ representing the Euclidean distance between an observation and any other point.
#' 
#' For this equal vote formula, all $k$ selected observations have equal voting power when it comes to making a classification outcome. With the given formula for calculating $\hat{f}_k(x)$ above, the weights for all of the selected parts of the set are equal, meaning observations may have larger or smaller Euclidean distances yet still have the same influence.
#' 
#' As such, this algorithm works best in spaces with small $k$ and sparse data, such to not let neighbors outside of an observation's own classification unduly influence the prediction compared to more close observations. However, when the feature space becomes very complex and neighbor distances vary significantly, the algorithm becomes much less adaptable.
#' 
#' ### Distance-Weighted Voting
#' 
#' Distance-weighted voting, specifically inverse-distance in the case of this vignette, changes the weight parameter above from $w_i=\frac{1}{k}$ to
#' 
#' $$
#' w_i=\frac{1/d(\mathbf{x}, \mathbf{x}_i)}{\sum_{j\in\mathcal{N}_k(x)}1/d(\mathbf{x}, \mathbf{x}_j)}
#' $$
#' 
#' where $w_i$ now represents the Euclidean distance between a given observation and the $i^{\text{th}}$ nearest observation, which is normalized by the sum of all the $k$-nearest observations. In the rare case of a distance of zero, the weight is in essence infinite, so it forces that observation's weight as that class.
#' 
#' With this weight function, a neighbor's weight is inversely proportional to its distance from the given observation. This means that the function is monotone decreasing in distance, so closer neighbors have more weight on the final observation.
#' 
#' In terms of the bias-variance tradeoff, by influencing the weight term we introduce slight variance into the model in an effort to reduce bias. However, in analyzing the bias-variance decomposition of KNN, this is not the only source of bias– the tuning of $k$ is also important to achieving a good tradeoff, with small values of $k$ typically having lower bias and higher variance, and larger values having higher bias and lower variance.
#' 
#' As such, just like choosing a size of $k$, there is no absolute answer in choosing a voting weight– it is something that is dependent on the feature space of the training data. However, through exploratory data analysis, we confirmed that for the purposes of this vignette distance-weighted voting is the appropriate weighting for neighbors.
#' 
#' ### Feature Scaling & Distance Metrics
#' 
#' KNN measures the similarity between observations based on their distance in the feature space. In this vignette, we use Euclidean distance, defined as
#' 
#' $$
#' d(\mathbf{x}, \mathbf{x}') =
#' \sqrt{\sum_{j=1}^{p}(x_j-x_j')^2}
#' $$
#' 
#' where $p$ is the number of predictors, and $x_j$ and $x_j'$ are the values of the $j$th feature for two observations.
#' 
#' One important consideration when using KNN is that predictors may be measured on very different scales. In our Spotify dataset, features such as danceability and energy range from 0 to 1, while tempo is measured in beats per minute (BPM) and loudness in decibels (dB).
#' 
#' For example, consider two hypothetical songs with the following audio features:
#' 
#' | Feature      | Song A | Song B | Squared Difference |
#' |--------------|-------:|-------:|-------------------:|
#' | Danceability |    0.5 |    0.8 |               0.09 |
#' | Tempo (BPM)  |    100 |    130 |                900 |
#' 
#' Without scaling, tempo would contribute 10,000 times as much as danceability to the squared Euclidean distance in this example. This does not necessarily mean that tempo is more informative for genre classification. It simply has a larger numerical scale.
#' 
#' To address this issue, we standardize each numeric predictor using Z-score standardization:
#' 
#' $$
#' z_{ij} = \frac{x_{ij}-\bar{x}_j}{s_j}
#' $$
#' 
#' where $x_{ij}$ is the value of feature $j$ for observation $i$, and $\bar{x}_j$ and $s_j$ are the mean and standard deviation of that feature, estimated from the training data.
#' 
#' Standardization transforms the predictors to a comparable scale, with a mean of 0 and a standard deviation of 1 in the training data. This helps prevent features from dominating the distance calculation simply because of their larger numerical scales.
#' 
#' Feature scaling is particularly important for distance-weighted KNN because distance determines both which observations are selected as neighbors and how much voting power each neighbor receives.
#' 
#' In the following code demonstration, we will examine the scales of the Spotify audio features and later apply standardization using `step_normalize()` before fitting the KNN models.
#' 
#' ## Code Demonstration: Spotify Genre Classification
#' 
#' ### Data Description & Setup
#' 
#' To demonstrate distance-weighted KNN, we use a Spotify dataset containing songs from six playlist genres: EDM, Latin, Pop, R&B, Rap, and Rock. Our goal is to predict the playlist genre of a song based on its audio characteristics.
#' 
#' The original dataset was cleaned by removing records with missing song or artist names, removing duplicate songs based on track name and artist, and selecting relevant variables. We then randomly sampled 450 songs from each genre, resulting in a balanced dataset of 2,700 observations.
#' 
#' The full data cleaning and sampling process is provided in `scripts/data-cleaning.R`.
#' 
#' We begin by loading the required R packages and importing the processed Spotify dataset. We use `tidyverse` for data manipulation and visualization, `tidymodels` for the modeling workflow, and `kknn` as the engine for KNN classification.
#' 
## ----------------------------------------------------------------------------------
#| label: load-packages

library(tidyverse)
library(tidymodels)
library(kknn)

#' 
## ----------------------------------------------------------------------------------
#| label: load-data

spotify <- read_csv("data/processed/spotify_sample.csv")

glimpse(spotify)

#' 
#' The dataset contains 2,700 observations and 13 variables, including one response variable, nine numeric predictors, and three metadata variables.
#' 
#' **Response variable:**
#' 
#' `playlist_genre` is the categorical outcome that we aim to predict.
#' 
#' **Audio predictors:**
#' 
#' | Variable | Description | Scale / Unit |
#' |----|----|----|
#' | `danceability` | How suitable a song is for dancing | 0–1 |
#' | `energy` | Intensity and activity of a song | 0–1 |
#' | `loudness` | Overall loudness of a song | Decibels (dB) |
#' | `speechiness` | Presence of spoken words | 0–1 |
#' | `acousticness` | Likelihood that a song is acoustic | 0–1 |
#' | `instrumentalness` | Likelihood that a song contains no vocals | 0–1 |
#' | `liveness` | Likelihood of a live performance | 0–1 |
#' | `valence` | Musical positivity conveyed by a song | 0–1 |
#' | `tempo` | Estimated speed of a song | Beats per minute (BPM) |
#' 
#' **Metadata variables:**
#' 
#' The variables `track_id`, `track_name`, and `track_artist` provide identifying information about each song. They will be retained in the dataset but excluded from distance calculations.
#' 
#' Notice that the audio predictors are measured on different scales. In particular, tempo and loudness have different units from the other seven predictors, which motivates feature standardization before fitting KNN models.
#' 
#' Before exploring the data, we check its dimensions, missing values, and duplicate track IDs.
#' 
## ----------------------------------------------------------------------------------
#| label: data-quality-check

tibble(
  Observations = nrow(spotify),
  Variables = ncol(spotify),
  Missing_Values = sum(is.na(spotify)),
  Duplicate_Track_IDs = sum(duplicated(spotify$track_id))
) |>
  knitr::kable(caption = "Basic data quality checks")

#' 
#' The processed dataset contains 2,700 observations and 13 variables, with no missing values or duplicate track IDs. No additional cleaning is needed for these checks, so we can proceed with exploratory data analysis.
#' 
#' ### Exploratory Data Analysis
#' 
#' Before fitting the KNN models, we explore the distribution of playlist genres, the scales of the audio features, and how these features vary across genres.
#' 
#' **Genre Distribution**
#' 
## ----------------------------------------------------------------------------------
#| label: genre-distribution
#| fig-width: 7
#| fig-height: 4

spotify |>
  count(playlist_genre) |>
  ggplot(aes(x = playlist_genre, y = n, fill = playlist_genre)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  geom_text(aes(label = n), vjust = -0.5, size = 3.8) +
  scale_y_continuous(limits = c(0, 520)) +
  labs(
    title = "Distribution of Songs by Genre",
    x = "Playlist Genre",
    y = "Number of Songs"
  ) +
  theme_minimal()

#' 
#' Each of the six genres contains exactly 450 songs, making the dataset perfectly balanced. No single genre dominates the sample, so classification accuracy is a useful metric for comparing our KNN models alongside multiclass ROC-AUC.
#' 
#' **Feature Summary and Scales**
#' 
#' We next examine the numerical summaries of the nine audio predictors to understand their distributions and differences in scale.
#' 
## ----------------------------------------------------------------------------------
#| label: feature-summary

spotify |>
  select(where(is.numeric)) |>
  pivot_longer(
    cols = everything(),
    names_to = "Feature",
    values_to = "Value"
  ) |>
  group_by(Feature) |>
  summarise(
    Mean = mean(Value),
    SD = sd(Value),
    Min = min(Value),
    Median = median(Value),
    Max = max(Value),
    .groups = "drop"
  ) |>
  knitr::kable(
    digits = 3,
    caption = "Summary statistics of the nine audio predictors"
  )

#' 
#' The predictors differ substantially in scale. Tempo has a standard deviation of approximately 27.03, while most other audio features have standard deviations below 0.25. Loudness also has a noticeably larger numerical spread than the features bounded between 0 and 1.
#' 
#' Without standardization, tempo and loudness could have a disproportionate influence on Euclidean distance. These results reinforce the importance of feature scaling before applying KNN.
#' 
#' **Audio Feature Distributions by Genre**
#' 
#' To explore whether audio characteristics can help distinguish between genres, we compare the distributions of four selected predictors using boxplots.
#' 
## ----------------------------------------------------------------------------------
#| label: features-by-genre
#| fig-width: 9
#| fig-height: 6

spotify |>
  select(
    playlist_genre,
    danceability,
    energy,
    speechiness,
    acousticness
  ) |>
  pivot_longer(
    cols = -playlist_genre,
    names_to = "Feature",
    values_to = "Value"
  ) |>
  ggplot(aes(
    x = playlist_genre,
    y = Value,
    fill = playlist_genre
  )) +
  geom_boxplot(
    alpha = 0.75,
    outlier.size = 0.8,
    show.legend = FALSE
  ) +
  facet_wrap(~ Feature, ncol = 2) +
  labs(
    title = "Audio Feature Distributions by Genre",
    x = "Playlist Genre",
    y = "Feature Value"
  ) +
  theme_minimal()

#' 
#' Several differences can be observed across genres. Latin and Rap songs generally have higher danceability, while Rock songs tend to have lower values. EDM has the highest median energy, and Rap stands out for its higher speechiness. R&B also tends to have higher acousticness than EDM.
#' 
#' However, the feature distributions overlap across genres, making it difficult to classify songs using any single predictor. This motivates the use of KNN, which considers multiple audio features simultaneously when measuring similarity between songs.
#' 
#' **Visualizing the Feature Space**
#' 
#' Since KNN classifies observations based on their proximity in the feature space, it is useful to visualize how songs from different genres are distributed across two audio features.
#' 
## ----------------------------------------------------------------------------------
#| label: feature-space
#| fig-width: 8
#| fig-height: 5

spotify |>
  ggplot(aes(
    x = danceability,
    y = energy,
    color = playlist_genre
  )) +
  geom_point(alpha = 0.4, size = 1.3) +
  labs(
    title = "Spotify Songs in the Feature Space",
    x = "Danceability",
    y = "Energy",
    color = "Genre"
  ) +
  theme_minimal()

#' 
#' Although the six genres overlap considerably, some patterns are visible. EDM songs tend to have higher energy, while Rock songs generally have lower danceability. Rap songs are more concentrated toward higher danceability values.
#' 
#' The substantial overlap suggests that danceability and energy alone may not be sufficient to distinguish genres. Our KNN models therefore use all nine audio predictors to measure similarity between songs. Distance-weighted voting may help in overlapping regions by giving closer neighbors more influence, although its effectiveness will be evaluated through cross-validation.
#' 
#' Overall, the dataset is balanced, and the audio features show meaningful differences across genres. However, differences in feature scales and overlapping genre distributions present challenges for distance-based classification. In the next section, we prepare the data for KNN by creating training and testing sets and standardizing the numeric predictors.
#' 
#' ### Preprocessing & Train/Test Split
#' 
#' Before fitting any models, we convert `playlist_genre` to a factor and partition the dataset using an 80/20 stratified train–test split. Stratifying by genre guarantees that all six classes remain evenly balanced, allocating 360 songs per genre to the training set (2,160 total) and 90 songs per genre to the test set (540 total). Locking away the test set at this stage helps prevent data leakage during hyperparameter tuning.
#' 
#' Next, we define a `recipes` preprocessing pipeline on the training data. We assign `"ID"` roles to `track_id`, `track_name`, and `track_artist` so they remain attached for reference while still being excluded from Euclidean distance calculations. We apply `step_normalize()` to standardize all nine numeric audio predictors to mean 0 and standard deviation 1. Finally, we partition the training set into 5 stratified cross-validation folds (`vfold_cv`) so candidate models can be compared fairly before touching the test set.
#' 
## ----------------------------------------------------------------------------------
#1 Loading processed Spotify sample and converting outcome to a factor
spotify <- read_csv("data/processed/spotify_sample.csv") |>
  mutate(playlist_genre = as.factor(playlist_genre))

#2 Performing an 80/20 stratified train/test split
set.seed(169)
spotify_split <- initial_split(spotify, prop = 0.80, strata = playlist_genre)
spotify_train <- training(spotify_split)
spotify_test  <- testing(spotify_split)

#Verifying class balance across training (360/genre) and testing (90/genre) sets (verified)
spotify_train |> count(playlist_genre)
spotify_test  |> count(playlist_genre)

#3 Building preprocessing recipe:
#    - Assigning "ID" roles to metadata so KNN ignores them in distance calculations (We might want to reference these later)
#    - Standardizing all 9 numeric predictors (mean = 0, sd = 1) using training stats
knn_rec <- recipe(playlist_genre ~ ., data = spotify_train) |>
  update_role(track_id, track_name, track_artist, new_role = "ID") |>
  step_normalize(all_numeric_predictors())

knn_rec

#4 Creating 5-fold stratified cross-validation resamples on the training data
set.seed(169)
spotify_folds <- vfold_cv(spotify_train, v = 5, strata = playlist_genre)

#' 
#' ### Standard KNN with Tuned Neighborhood Size
#' 
#' We fit a standard K-nearest neighbors classifier using the kknn engine with weight_func = "rectangular". We then tune the number of neighbors. Each candidate is evaluated using 5-fold stratified cross-validation on the training set only, with classification accuracy and multi-class ROC-AUC as metrics.
#' 
## ----------------------------------------------------------------------------------
#| label: knn-tune
k_values <- c(5, 15, 25, 31, 51, 71, 101)

knn_spec <- nearest_neighbor(neighbors = tune(), 
                             weight_func = "rectangular") |>
  set_engine("kknn") |>
  set_mode("classification")

knn_wf <- workflow() |>
  add_recipe(knn_rec) |>
  add_model(knn_spec)

knn_grid <- tibble(neighbors = k_values)

set.seed(169)
knn_tuned <- tune_grid(
  knn_wf,
  resamples = spotify_folds,
  grid = knn_grid,
  metrics = metric_set(accuracy, roc_auc)
)

#' 
#' This chunk sets up KNN, which classifies a song by finding the k most similar songs in the training data (based on their audio features) and letting those neighbors vote on its genre. It then tries seven different values of k to see how many neighbors should get a vote.
#' 
## ----------------------------------------------------------------------------------
#| label: knn-table

knn_results <- collect_metrics(knn_tuned) |>
  select(neighbors, .metric, mean, std_err) |>
  pivot_wider(names_from = .metric, values_from = c(mean, std_err)) |>
  arrange(neighbors) |>
  select(
    k = neighbors,
    mean_accuracy = mean_accuracy,
    se_accuracy = std_err_accuracy,
    mean_roc_auc = mean_roc_auc,
    se_roc_auc = std_err_roc_auc
  )

knn_results |>
  knitr::kable(
    digits = 4,
    caption = "5-fold CV performance for standard (rectangular) KNN by k"
  )

#' 
#' This table summarizes how well the neighbor vote worked for each k: accuracy is how often the predicted genre was correct, ROC-AUC is how well the model ranks the true genre above the others, and the standard errors show how much results varied across folds.
#' 
## ----------------------------------------------------------------------------------
#| label: knn-plot
#| fig-cap: "Cross-validated accuracy and ROC-AUC across values of k (standard rectangular weighting)"

collect_metrics(knn_tuned) |>
  ggplot(aes(x = neighbors, y = mean)) +
  geom_line() +
  geom_point() +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err), width = 2) +
  facet_wrap(~ .metric, scales = "free_y") +
  scale_x_continuous(breaks = k_values) +
  labs(x = "Number of neighbors (k)", y = "Mean 5-fold CV estimate") +
  theme_minimal()

#' 
#' The plot shows the core KNN tradeoff: with very few neighbors the vote is noisy and easily thrown off by one odd song, while with too many neighbors the vote blurs together songs that are not really similar. The best k sits in between.
#' 
## ----------------------------------------------------------------------------------
#| label: knn-select

best_k <- select_best(knn_tuned, metric = "roc_auc")
best_row <- knn_results |> filter(k == best_k$neighbors)

#' 
#' This chunk picks the winning neighborhood size, the k with the highest cross-validated ROC-AUC.
#' 
#' Using mean ROC-AUC as the selection criterion, cross-validation favors $k = `r best_k$neighbors`$ for the standard KNN model, which achieves a mean ROC-AUC of `r round(best_row$mean_roc_auc, 3)` and a mean accuracy of `r round(best_row$mean_accuracy, 3)`.
#' 
#' ### Inverse-Distance Weighted KNN with Tuned Neighborhood Size
#' 
#' To evaluate whether weighting neighbors by proximity improves classification, we fit an inverse-distance weighted KNN classifier using the `kknn` engine with `weight_func = "inv"`. Unlike standard (`"rectangular"`) KNN, which gives all $k$ neighbors an equal vote, inverse-distance weighting assigns each neighbor a weight inversely proportional to its Euclidean distance from the query song ($w_i \propto 1 / d_i$). We pair this specification with `knn_rec` inside a `tidymodels` workflow and tune $k$ across the exact same candidate grid (`k = 5, 15, 25, 31, 51, 71, 101`) using our 5 stratified cross-validation folds on the training set.
#' 
## ----------------------------------------------------------------------------------
#| label: inv-tune

inv_k_values <- c(5, 15, 25, 31, 51, 71, 101)

inv_spec <- nearest_neighbor(neighbors = tune(), weight_func = "inv") |>
  set_engine("kknn") |>
  set_mode("classification")

inv_wf <- workflow() |>
  add_recipe(knn_rec) |>
  add_model(inv_spec)

inv_grid <- tibble(neighbors = inv_k_values)

set.seed(169)
inv_tuned <- tune_grid(
  inv_wf,
  resamples = spotify_folds,
  grid = inv_grid,
  metrics = metric_set(accuracy, roc_auc)
)

#' 
## ----------------------------------------------------------------------------------
#| label: inv-table

inv_results <- collect_metrics(inv_tuned) |>
  select(neighbors, .metric, mean, std_err) |>
  pivot_wider(names_from = .metric, values_from = c(mean, std_err)) |>
  arrange(neighbors) |>
  select(
    k = neighbors,
    mean_accuracy = mean_accuracy,
    se_accuracy = std_err_accuracy,
    mean_roc_auc = mean_roc_auc,
    se_roc_auc = std_err_roc_auc
  )

inv_results |>
  knitr::kable(
    digits = 4,
    caption = "5-fold CV performance for inverse-distance KNN by k"
  )

#' 
## ----------------------------------------------------------------------------------
#| label: inv-plot
#| fig-cap: "Cross-validated accuracy and ROC-AUC across values of k (inverse-distance weighting)"

collect_metrics(inv_tuned) |>
  ggplot(aes(x = neighbors, y = mean)) +
  geom_line() +
  geom_point() +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err), width = 2) +
  facet_wrap(~ .metric, scales = "free_y") +
  scale_x_continuous(breaks = inv_k_values) +
  labs(x = "Number of neighbors (k)", y = "Mean 5-fold CV estimate") +
  theme_minimal()

#' 
## ----------------------------------------------------------------------------------
#| label: inv-select

best_inv_k <- select_best(inv_tuned, metric = "roc_auc")
best_inv_row <- inv_results |> filter(k == best_inv_k$neighbors)

#' 
#' Using mean ROC-AUC as the selection criterion, cross-validation favors $k = `r best_inv_k$neighbors`$ for the inverse-distance model, achieving a mean ROC-AUC of `r round(best_inv_row$mean_roc_auc, 4)` (SE = `r round(best_inv_row$se_roc_auc, 4)`) and a mean accuracy of `r round(best_inv_row$mean_accuracy, 4)` (SE = `r round(best_inv_row$se_accuracy, 4)`). In overlapping regions of the audio feature space, expanding the neighborhood size stabilizes predictions against isolated outlier songs, while inverse-distance weighting ensures that the closest neighbors still carry the greatest voting influence rather than being outvoted by points near the outer edge of the neighborhood.
#' 
#' ### Comparing Uniform vs. Distance-Weighted Performance
#' 
#' To directly compare both weighting schemes on the same cross-validation folds, we combine the tuning results from standard (`"rectangular"`) KNN and inverse-distance (`"inv"`) KNN across all seven values of $k$.
#' 
## ----------------------------------------------------------------------------------
#| label: compare-table

comparison_table <- bind_rows(
  knn_results |> mutate(Weighting = "Standard (rectangular)"),
  inv_results |> mutate(Weighting = "Inverse-distance (inv)")
) |>
  select(
    k,
    Weighting,
    mean_accuracy,
    se_accuracy,
    mean_roc_auc,
    se_roc_auc
  ) |>
  arrange(k, Weighting)

comparison_table |>
  knitr::kable(
    digits = 4,
    caption = "Side-by-side 5-fold CV comparison of standard vs. inverse-distance KNN across k"
  )

#' 
## ----------------------------------------------------------------------------------
#| label: compare-plot
#| fig-cap: "5-fold CV accuracy and ROC-AUC comparing standard (rectangular) and inverse-distance KNN across k"

bind_rows(
  collect_metrics(knn_tuned) |> mutate(Weighting = "Standard (rectangular)"),
  collect_metrics(inv_tuned) |> mutate(Weighting = "Inverse-distance (inv)")
) |>
  ggplot(aes(x = neighbors, y = mean, color = Weighting)) +
  geom_line() +
  geom_point() +
  geom_errorbar(aes(ymin = mean - std_err, ymax = mean + std_err), width = 2, alpha = 0.7) +
  facet_wrap(~ .metric, scales = "free_y") +
  scale_x_continuous(breaks = inv_k_values) +
  labs(
    x = "Number of neighbors (k)",
    y = "Mean 5-fold CV estimate",
    color = "Weighting method"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

#' 
#' Across nearly every neighborhood size, inverse-distance weighting outperforms or matches standard uniform voting on both classification accuracy and multi-class ROC-AUC. While standard KNN peaks earlier before gradually declining as distant neighbors dilute the majority vote at large $k$, inverse-distance weighting continues improving up to $k = 51$ (`0.7951` ROC-AUC vs. `0.792` for standard KNN) and maintains higher accuracy at larger neighborhoods by downweighting points far from the query song. This comparison motivates selecting the inverse-distance weighted KNN model at $k = 51$ for final evaluation on the held-out test set.
#' 
#' ### Final Model Evaluation
#' 
#' Based on our cross-validation results, we selected inverse-distance-weighted KNN with k = 51 as our best model. We evaluated it on the 540 songs in our test set using accuracy and ROC-AUC.
#' 
## ----------------------------------------------------------------------------------
#| label: final-test

# Evaluate the selected model on the test set
final_fit <- last_fit(
  finalize_workflow(inv_wf, best_inv_k),
  spotify_split,
  metrics = metric_set(accuracy, roc_auc)
)

# Display the results
collect_metrics(final_fit) |>
  select(.metric, .estimate) |>
  knitr::kable(digits = 3)

#' 
#' Our final model achieved an accuracy of 44.8%, meaning it correctly classified approximately 45% of the test songs. The ROC-AUC was 0.783, indicating that the model had some ability to distinguish between genres, even though many songs were classified incorrectly.
#' 
#' ### Confusion Matrix
#' 
#' We use a confusion matrix to examine which Spotify genres are correctly classified and which are most frequently confused.
#' 
## ----------------------------------------------------------------------------------
#| label: final-confusion-matrix

# Compare predicted genres to actual genres
confusion <- collect_predictions(final_fit) |>
  conf_mat(truth = playlist_genre, estimate = .pred_class)

# Display confusion matrix and heatmap
confusion
autoplot(confusion, type = "heatmap")

#' 
#' The confusion matrix shows that the model performed best at classifying EDM, correctly identifying 52 out of 90 songs. It struggled most with Pop, correctly identifying only 24 out of 90 songs. In particular, 21 Pop songs were incorrectly classified as EDM, suggesting that some genres share similar audio characteristics.
#' 
#' ## Conclusion & Limitations
#' 
#' Overall, inverse-distance-weighted KNN performed slightly better than standard KNN, with k = 51 producing the highest cross-validation ROC-AUC. Our final model achieved 44.8% accuracy on the test set, showing that KNN can identify some patterns in Spotify audio features but still struggles to distinguish between similar genres.
#' 
#' One limitation is that many genres share overlapping audio characteristics, making classification difficult. Additionally, KNN is sensitive to feature scaling and the choice of k, and its predictions can become slower with larger datasets. Future improvements could include experimenting with different audio features or comparing KNN against other classification methods.
