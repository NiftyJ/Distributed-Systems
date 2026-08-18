# Distributed Systems — Machine Learning on Big Data (PySpark)

Two PySpark project notebooks for the *Machine Learning on Big Data* course
(FON, University of Belgrade). Both are written to run end-to-end in **Google Colab**
on a single Spark session, top to bottom, with no manual steps in between
(Project 2 needs the dataset CSV supplied — see below).

| Notebook | Topic | Spark APIs used |
|---|---|---|
| [`Project1_MovieLens_Recommender.ipynb`](Project1_MovieLens_Recommender.ipynb) | Recommender systems on MovieLens 100K | Spark SQL / DataFrames, Window functions, `pyspark.ml` (RandomForest, LinearRegression, ALS), `CrossValidator` |
| [`Project2_Sentiment_PySpark_EN.ipynb`](Project2_Sentiment_PySpark_EN.ipynb) | Multiclass sentiment classification on financial news | `pyspark.ml` text pipelines (TF-IDF, bigrams, Word2Vec), custom `Transformer`, `CrossValidator`, multiclass evaluation |

---

## Project 1 — Recommendation System in PySpark (MovieLens 100K)

**Dataset:** MovieLens 100K, downloaded inside the notebook straight from GroupLens
(`https://files.grouplens.org/datasets/movielens/ml-100k.zip`) — 100,000 ratings,
943 users, 1,682 movies. No manual upload is required.

**Data loading (§1).** Three tables are read with explicit `StructType` schemas rather than
inferred ones: `u.data` (ratings, tab-separated), `u.user` (users, pipe-separated) and
`u.item` (movies, pipe-separated, **ISO-8859-1** encoded with 19 binary genre flag columns).
The release year is extracted from the title with `regexp_extract(title, r"\((\d{4})\)")`,
which leaves a `null` year for the handful of titles that carry no parseable year — a detail
that matters later in the ML pipeline.

### Part 1 — Popular-movie analysis

Pure Spark SQL / DataFrame aggregation work. Per movie it computes `n_views` (rating count,
used as a proxy for views) and `avg_rating`, then produces:

- **Top 50** most popular movies by view count, plus **top 10 / bottom 10**.
- A **custom composite score**, `(n_views × avg_rating) / (max_n_views × max_avg_rating)`,
  which normalizes popularity and quality onto a single 0–1 scale so a movie with five perfect
  ratings does not outrank a genuinely popular one. Top 5 by this score are shown.
- **Top 5 movies per gender** and **top 3 per (gender, occupation)** — ranked with
  `row_number()` over a partitioned `Window`.
- **Top 3 movies per genre.** The 19 wide binary genre flags are first reshaped into a long
  `(movie_id, genre)` table by unioning one filtered projection per genre, so a multi-genre
  movie contributes to every genre it belongs to.
- **Top 5 movies per age group**, after deriving a categorical `age_group`
  (`under_18`, `18_24`, `25_34`, `35_49`, `50_plus`) from the raw age column.
- The **overall average rating** across the whole ratings table.

### Part 2 — Content-based recommender

Trained on the official `u1.base` split and evaluated on `u1.test`.

- **Features:** `age`, `gender`, `occupation`, `genre`, `year`. **Target:** `rating`.
- Because a movie can carry several genres, each `(user, movie)` row is **expanded into one row
  per genre**. At prediction time the per-genre predictions for a movie are averaged back into a
  single predicted rating.
- **Pipeline:** `StringIndexer` (`handleInvalid="keep"`) → `OneHotEncoder` on the three
  categorical columns → `Imputer` (median) on `age`/`year` → `VectorAssembler`.
  The imputer is deliberately *inside* the pipeline so the median is recomputed on the training
  split of each CV fold — no leakage into the validation folds. This also fixes a real failure:
  the `null` years would otherwise reach RandomForest as `NaN` and raise
  *"Vector values MUST NOT be NaN or Infinity"*. The assembler uses `handleInvalid="error"`
  so any future invalid value fails loudly at assembly time instead of two stages downstream.
- **Two models, both cross-validated** (3-fold, RMSE):
  - `RandomForestRegressor` over `numTrees ∈ {20, 50}` × `maxDepth ∈ {5, 10}`
  - `LinearRegression` over `regParam ∈ {0, 0.1, 0.3}` × `elasticNetParam ∈ {0, 0.5}`
- Both are scored on `u1.test` and the lower-RMSE model is kept as `best_content_model`.
- **`recommend_for_user_content(user_dict, candidates, model)`** takes a cold user described only
  by `{age, gender, occupation}`, scores any candidate movie set, and returns a ranked
  `(movie_id, title, predicted_rating)` DataFrame. It is demonstrated by re-ranking the Part 1
  top-50 list for a sample user (`age 25, M, engineer`).

### Part 3 — Collaborative filtering (ALS) + hybrid dispatcher

- **ALS** (`nonnegative=True`, `coldStartStrategy="drop"`) is cross-validated on `u1.base`
  over `rank ∈ {10, 20}` × `regParam ∈ {0.01, 0.1}` with `maxIter = 10`.
- **Over-/under-fitting diagnosis** is automated: train and test RMSE are compared, and a gap
  above 0.3 is reported as likely overfitting, while a high-and-close pair
  (train RMSE > 1.1, gap < 0.05) is reported as likely underfitting.
- **Cohort construction from `u2.base`:**
  - `users_with_grades` — users present in `u1.base` **and** with ≥ 5 ratings in `u2.base`
    → routed to ALS (they have enough interaction history for latent factors).
  - `users_without_grades` — everyone else in `u2.base` → routed to the content-based regressor.
  - `movies_u_12` (in both splits) and `movies_u2_only` (new movies) are also derived.
- **`hybrid_predict(u2_subset)`** is the dispatcher: it routes each `(user, movie)` pair to the
  right model, and — importantly — catches the pairs ALS *drops* because of a cold-start movie
  via a `left_anti` join and falls those back onto the content model. Every returned row is
  tagged with a `source` column (`"ALS"` or `"content"`) so the routing is auditable.
- Finally the procedure is applied to the **most active user in `u2.base`**, printing their
  ranked predictions with titles and the model that produced each one.

**Runtime note:** the three cross-validation searches (RF, LR, ALS) dominate the runtime;
expect several minutes on a stock Colab CPU runtime.

---

## Project 2 — Sentiment Analysis Classifier (PySpark)

**Dataset:** [Financial Sentiment Analysis (`sbhatti`)](https://www.kaggle.com/datasets/sbhatti/financial-sentiment-analysis)
— roughly 6k financial sentences labelled `positive` / `negative` / `neutral`. The dataset ships
with **no predefined test set**, so the notebook builds its own split.

**Getting the data in (§2).** Two options are provided in one cell: mount Google Drive and point
`DATA_PATH` at the CSV, or use `files.upload()` to push it in directly (the upload branch is the
one left active). The CSV reader is configured for `multiLine`, `quote='"'` and `escape='"'`
because the sentences themselves contain commas and quotes. Column names are **auto-detected**
(`Sentence`/`text`, `Sentiment`/`label`), then normalized to `text` / `sentiment`, with nulls and
empty strings dropped and labels lowercased and trimmed.

**EDA (§3).** Class distribution with per-class percentages, plus word-count statistics
(mean/min/max). The imbalance found here is the stated reason the notebook reports **weighted**
precision/recall/F1 rather than leaning on raw accuracy.

**Text cleaning (§4).** `clean_text_column` lowercases, strips URLs, strips `@mention` / `#hashtag`
tokens, drops every non-letter character, and collapses repeated whitespace. Cleaning is
deterministic and therefore applied *before* the split without causing leakage.

**Stemming as a first-class pipeline stage (§5).** Stop words come from Spark's built-in
`StopWordsRemover`. Stemming is a **custom `PorterStemmerTransformer`** — a real Spark ML
`Transformer` (`HasInputCol`/`HasOutputCol`, `DefaultParamsReadable`/`Writable`) wrapping NLTK's
`PorterStemmer` over an `array<string>` column, with a per-call memo dict so repeated tokens
are stemmed once. Writing it as a Transformer rather than a loose UDF is what lets it survive
`CrossValidator`, which clones the entire pipeline on every fold. Porter is algorithmic and needs
no NLTK corpus download, so it is reliable in Colab.

**Stratified split (§6).** 80/20 via `stat.sampleBy` on the sentiment column (with the test set
carved out by a `left_anti` join on a generated id), keeping the class mix comparable in both sets.
Both sets are cached. A `SAMPLE_FRACTION` knob at the top allows downsampling if Colab is slow.

**The pipeline (§7).** One builder function assembles the full chain for any
(text-processing method × model) pair:

```
RegexTokenizer → StopWordsRemover → PorterStemmerTransformer → [feature stage] → StringIndexer → classifier
```

Three interchangeable **feature stages**:

| Method | Stages |
|---|---|
| `tfidf` | `CountVectorizer(vocabSize=10000, minDF=2)` → `IDF` |
| `tfidf_bigram` | `NGram(n=2)` → `CountVectorizer` → `IDF` |
| `word2vec` | `Word2Vec(vectorSize=100, minCount=2)` |

Three **classifiers**: `LogisticRegression`, `DecisionTreeClassifier`, and
`RandomForestClassifier` as the ensemble. RF rather than GBT is a deliberate choice —
Spark's `GBTClassifier` is binary-only and this is a 3-class problem.

**Optimization procedure (§8).** `optimize_models(train, test, config)` is the core abstraction:
it walks **every method × model combination** declared in a `config` dictionary, builds a
`ParamGrid` from that combination's hyperparameters (and optionally from `feature_grids`
for the vectorizer stage), tunes it with 3-fold `CrossValidator` on the training set, evaluates the
winning model on the held-out test set (accuracy, F1, weighted precision, weighted recall), and
returns a dict of `{key: {model, metrics, best_params, cv_mean_f1}}`. Adding a method, a model, or
a hyperparameter is a one-line edit to the dictionary — no pipeline code changes.

The shipped configuration runs **9 combinations**: 3 text methods × 3 models, with
`regParam ∈ {0.01, 0.1}` (LR), `maxDepth ∈ {5, 10}` (DT) and `numTrees ∈ {20, 50}` (RF).

**Results and interpretation (§9–§11).** All nine results are collected into a single pandas
table sorted by F1, and the top model gets a **confusion matrix** on the test set with label
indices mapped back to real sentiment names via the fitted `StringIndexerModel.labels`.
§11 discusses the trade-offs: TF-IDF unigrams as the strongest baseline for short financial
sentences, bigrams as sparser and noisier on a small corpus, Word2Vec as semantically richer
but under-trained at ~6k sentences; and linear models suiting sparse high-dimensional inputs
better than trees. It closes with class-imbalance remedies (`weightCol`, oversampling) and a
production recommendation.

**§12** collects course-material preparation notes on lazy evaluation and the Catalyst optimizer,
Transformers vs. Estimators and why the pipeline prevents leakage, TF-IDF / n-grams / Word2Vec,
model characteristics, and cross-validation and multiclass metrics.

---

## Running the notebooks

Both were built for **Google Colab** and install their own dependencies in the first cells:

```python
# Project 1
!pip install -q pyspark==3.5.1

# Project 2
!pip install -q pyspark nltk
```

Locally you need Python 3.8+, a JDK (8/11/17), and:

```bash
pip install "pyspark==3.5.1" nltk pandas numpy
```

Project 1 then runs unchanged (it downloads MovieLens itself, though `wget`/`unzip` must be
available — on Windows, run it under WSL or swap those two lines for a Python download).
For Project 2, replace the `google.colab` upload cell with a local path:

```python
DATA_PATH = "data.csv"   # Financial Sentiment Analysis CSV
```

Both notebooks ship with their cell outputs saved, so the results are readable without re-running.
