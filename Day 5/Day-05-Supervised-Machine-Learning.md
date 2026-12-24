# Day 05 — Supervised Machine Learning

**Tuesday, 5 January 2027 | AI Learning Journey | From complete beginner to practical AI engineering**

> Today you will teach a computer from examples with known answers, learn what the major classical supervised algorithms actually do, and evaluate predictions honestly on examples that were excluded from fitting. Understanding why a model makes errors is more important than obtaining an impressive number.

**Practical deliverable:** `supervised_ml.ipynb`  
Read the notes, type the examples, complete the exercises, then run the notebook from a fresh kernel. The practical notebook is a complete worked project with two offline data sets, real measured results, charts and independent practice cells.

---

## 0. Learning roadmap and prerequisites

### Today's outcomes

- Distinguish features, labels, samples, regression, classification, training and inference.
- Understand the mathematical idea, training process, inference process, assumptions, key hyperparameters, strengths and limitations of all required algorithms.
- Calculate linear regression, logistic regression, nearest neighbors, tree impurity, Naive Bayes and common evaluation metrics by hand on tiny examples.
- Implement algorithms with scikit-learn and understand what happens inside `fit`, `predict`, `predict_proba`, and `decision_function`.
- Compare models on identical splits using leakage-safe preprocessing, baselines and appropriate metrics, not incomparable random test sets.
- Document an explanation of comparative performance using observed results, model assumptions, complexity and uncertainty.
- Recognize class imbalance, threshold trade-offs, overfitting, underfitting, poor probability calibration and limitations of a small holdout.

### Suggested full-day plan (IST; adjust to understanding)

| Session | Focus | What to produce |
|---|---|---|
| 08:00–08:45 | Setup, Days 3–4 recap | Environment check, shape/metric quiz |
| 08:45–10:30 | Supervised learning foundations, simple and multiple linear regression | Manual calculations, prediction line |
| 10:45–12:15 | Logistic regression, KNN | Probability, odds and distance exercises |
| 12:30–13:30 | Decision tree, random forest | Split impurity and ensemble calculations |
| 14:30–16:15 | SVM, Naive Bayes, bagging and boosting | Kernel intuition, Bayes example, ensemble table |
| 16:30–18:00 | Evaluation metrics and imbalance | Confusion matrix, ROC/AUC and threshold exercise |
| 19:00–21:00 | Complete notebook projects | Same-split results, charts, conclusions |
| 21:00–21:30 | Revision, viva, GitHub | Self-assessment, commit |

Take breaks and adjust when needed. Do not skip understanding just to finish a timetable.

### Knowledge prerequisites

| Lesson | Must revise | Why needed |
|---|---|---|
| Day 1 | Variables, loops, conditionals, lists, functions | Model inputs and predictions |
| Day 2 | Imports, modules, exceptions, virtual environments, debugging | Reusable code and package setup |
| Day 3 | Vectors, dot product, matrix multiplication, derivatives, gradients, probability, conditional probability, Bayes' theorem, mean/variance | Linear models, loss minimization, KNN, SVM, Naive Bayes |
| Day 4 | NumPy shapes, Pandas tables, scaling, EDA, splitting, data leakage, categorical encoding | Prepare models and fair evaluation |

Quick check: A table of 100 rows and 4 inputs has X shape (100,4); one class label per row gives y shape (100,). Dot product of [2,3] and [4,5] is 23. Mean of 2,4,6 is 4. A probability is in [0,1]. A training median must not be recalculated from your test set. If any of these feel unfamiliar, revisit the corresponding day.

### Software requirements (local and online)

| Tool | Purpose | Offline after setup? |
|---|---|---|
| Python 3.11 or 3.12 recommended | Runtime | Yes |
| VS Code + Python/Jupyter extensions | Code editing | Yes |
| JupyterLab / Jupyter Notebook + ipykernel | Notebook environment | Yes |
| NumPy | Numerical arrays | Yes |
| Pandas | Data tables and result reports | Yes |
| SciPy | Numerical/statistical routines | Yes |
| Matplotlib, Seaborn | Plots | Yes |
| scikit-learn | Classical machine learning | Yes |
| Git | Version control | Yes |
| GitHub | Remote backup and portfolio | No |
| Google Colab | Optional online computing environment | No |

No GPU, AI API key, cloud subscription or external dataset service is required for today's practical. The datasets are included in scikit-learn after installation.

If you already have the Day 4 environment, activate it and verify imports instead of recreating it unnecessarily. Otherwise in your project terminal:

```bash
python --version
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyterlab ipykernel
python -m ipykernel install --user --name ai2027 --display-name "Python (AI 2027)"
python -m jupyter lab
```

Select your AI 2027 kernel and restart/run all. In Colab, install missing libraries with `%pip install package_name` in a code cell and restart if instructed. Depending on system, `py` or `python3` may be the launcher. Record your exact environment via `python -m pip freeze > requirements.txt` and review machine-specific paths/credentials before committing. Exact package versions in January 2027 may differ; consult version-matched documentation.

```python
import sys
import numpy as np
import pandas as pd
import scipy
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              BaggingClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, VotingClassifier)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_curve, roc_auc_score,
                             classification_report, balanced_accuracy_score,
                             average_precision_score, precision_recall_curve)
print("Python", sys.version.split()[0])
for lib in (np, pd, scipy, matplotlib, sns, sklearn):
    print(lib.__name__, lib.__version__)
SEED = 42
```

Common setup failures: `ModuleNotFoundError` often means the selected kernel differs from the package installation interpreter. A script called `sklearn.py` or `numpy.py` can shadow the real library. Do not train a classifier with null values or incompatible shapes; verify the estimator supports your types and missing-value policy. A convergence warning is not the same as successful convergence; check scales, iterations, objective and optimizer rather than suppressing it.

---

## 1. What is supervised machine learning?

### An analogy

Imagine a teacher gives a child pictures of cats and dogs with the correct animal name. The child observes features (appearance, ears, shape) and repeatedly gets examples with known answers. Later the child sees a new picture without the answer and predicts its category. Supervised learning is the mathematical version: learn a mapping using labeled examples so that it generalizes to previously unseen examples.

- **Supervised learning:** infer a function from inputs and corresponding known targets.
- **Unsupervised learning:** find patterns, clusters or representations without target labels supplied for the objective.
- **Reinforcement learning:** learn action choices from feedback/rewards in an environment, with sequential consequences.
- **Self-supervised learning:** construct prediction objectives from the data itself, such as masked token prediction. It overlaps with modern learning pipelines, but not today's focus.

A traditional supervised ML model is not necessarily generative AI, an agent, deep learning or an intelligent general-purpose system. The goal is a particular predictive task under assumptions about training data and deployment.

### Concept map

```mermaid
flowchart TD
  A[Define task and prediction-time information] --> B[Features X and labels y]
  B --> C[Quality checks and split]
  C --> D[Training data]
  C --> E[Validation data]
  C --> F[Reserved test data]
  D --> G[Fit preprocessing and estimator]
  G --> H[Learn parameters]
  H --> I[Predict validation]
  E --> I
  I --> J[Choose model and hyperparameters]
  J --> K[Freeze decisions]
  K --> L[Predict test once]
  F --> L
  L --> M[Measure errors and limitations]
  M --> N[Deploy only if fit for purpose]
  N --> O[Monitor performance and drift]
```

Text fallback: define objective → data quality and appropriate split → fit preprocessing and estimator with training data → validation for comparisons/choices → reserve test for final evaluation → deploy and monitor only after satisfactory evaluation.

---

## 2. Features and labels

### 2.1 Feature, label, sample, target and metadata

A **sample** is one observation, e.g., one flower or one digit image. A **feature** is an input available when the prediction is made. A **target**, also called a label for classification, is the observed answer you want the model to learn to predict.

| Example problem | Sample | Features (X) | Target (y) |
|---|---|---|---|
| Predict house price | One historical property listing/sale | Floor area, rooms, age, approved location info | Actual historical price (continuous) |
| Identify digit | One 8×8 gray image | 64 pixel intensity values | Digit class 0–9 |
| Classify email | One email | Text features available before filtering | Spam/not spam |
| Predict delivery duration | One order | Available distance, order time and route attributes | Observed minutes |
| Classify flower | One measured flower | Sepal and petal measurements | Species |

A feature can be a number, category, timestamp, text representation or embedding. Models may require transformation into numeric arrays. Target codes need not have numerical order: in a digit classifier, class 9 is not nine times class 1. A regression target has meaningful numeric differences. An index or ID, post-outcome field or target copy is not automatically a legitimate feature.

```python
toy = pd.DataFrame({
    "sample_id":["A","B","C","D"],
    "hours":[1,2,3,4],
    "practice_count":[3,6,7,10],
    "score":[42,55,68,80],
    "passed":[0,0,1,1]
})
X = toy[["hours","practice_count"]]
y_reg = toy["score"]
y_clf = toy["passed"]
print(X.shape, y_reg.shape, y_clf.shape)  # (4,2), (4,), (4,)
print(X)
```

Each row of X must correspond to the same row of y. Pandas indices help audit matching. Many NumPy/scikit-learn operations consume by row order rather than joining IDs, so sort/filter/combine them together. Missing targets must not be fabricated for supervised fitting. If labels are noisy, delayed, systematically biased, inconsistently defined or based on prior model outputs, even a highly accurate model can learn the wrong objective.

### 2.2 Mathematical notation

Let n = sample count, p = number of features. For sample i, let x_i be a p-dimensional vector and y_i the answer.

```math
X \in \mathbb{R}^{n\times p}, \qquad y=(y_1,\ldots,y_n)
```

```math
\hat y_i=f_\theta(x_i)
```

Here f is a model family, θ represents learned parameters, and ŷ is the prediction. We choose θ using a training objective such as:

```math
\hat\theta=\arg\min_\theta\left[\frac{1}{n}\sum_{i=1}^n L(y_i,f_\theta(x_i))+\lambda\Omega(\theta)\right]
```

L is a per-example loss, Ω is a regularizer (if used), λ controls its strength. Not every supervised algorithm uses an explicit differentiable objective; nearest neighbors stores examples and predicts by distance. The objective fitted on training data may differ from the final evaluation metric.

### 2.3 Shapes and alignment

```python
one_feature = np.array([1,2,3,4]).reshape(-1,1)
one_sample = np.array([[1,3]])
print(one_feature.shape, one_sample.shape)
assert X.index.equals(y_reg.index)
assert "score" not in X.columns and "passed" not in X.columns
```

A single numeric feature for n samples needs shape (n,1). A single multi-feature sample needs (1,p). Do not feed a flat list if the estimator expects a 2-D table. Feature order and units at inference must match the fitted schema. If a feature changes from cm to mm between training and test, the model may confidently mispredict.

---

## 3. Training and inference

### 3.1 Training

Training is the process of learning from provided labeled examples. Depending on the model, it learns coefficients, splits, a collection of trees, class likelihood parameters, support vectors or other structures.

- **Parameters:** values estimated from training data, such as linear slope, intercept and tree split thresholds.
- **Hyperparameters:** choices that control model behavior/learning, such as maximum tree depth, number of neighbors, SVM C or random forest number of trees. You choose before fitting or tune using validation/CV.
- **Training loss:** what fitting attempts to optimize.
- **Empirical risk:** average observed loss over training examples.
- **Generalization:** how well a learned rule predicts unseen examples from the intended deployment distribution.

### 3.2 Inference

Inference is using an already fitted model to make predictions on new examples. You do not fit new coefficients using the answer of the new example. Apply the exact transformations learned during training, then pass X to the estimator. Batch inference predicts many examples together; online inference predicts as requests arrive. Both need consistent input schema, validation, latency and error handling.

```python
demo_X = np.array([[1.],[2.],[3.],[4.]])
demo_y = np.array([3.,5.,7.,9.])
model = LinearRegression().fit(demo_X,demo_y)
print("Learned slope:",model.coef_[0],"intercept:",model.intercept_)
print("Prediction at x=5:",model.predict([[5.]])[0])
assert np.isclose(model.predict([[5.]])[0],11.)
```

A supervised model trained on perfectly linear invented data is not evidence that a real problem is perfectly predictable. The example illustrates fit vs predict.

### 3.3 Typical scikit-learn interface

| Method/attribute | Meaning |
|---|---|
| fit(X_train, y_train) | learn parameters; many estimators return self |
| predict(X_new) | numeric estimates for regressors, class labels for classifiers |
| predict_proba(X_new) | probability estimates when supported; columns follow classes_ |
| decision_function(X_new) | signed or ranking scores, not necessarily probabilities |
| score(X,y) | built-in default evaluation; typically R² for regressors, accuracy for classifiers, but check estimator |
| get_params() | inspect constructor hyperparameters |
| coef_, intercept_, classes_ | examples of learned attributes, only on supporting fitted estimators |

Some methods accept sample_weight. Passing weights to a pipeline may need estimator-prefixed parameters or metadata routing depending on configuration/version. Check support rather than assuming all algorithms accept weights identically.

### 3.4 Split first and preserve independence

Training estimates parameters; validation selects model/hyperparameters/thresholds; test is reserved for final evaluation. If you use test results to decide a new model, the test is no longer independent. Train-test split can be stratified for independent labeled samples; use grouped splits for related records, chronology for future prediction and suitable gaps for overlapping time windows. Split identifiers and preserve alignment.

```python
ids = np.arange(100)
labels = np.repeat([0,1],50)
tr, hold = train_test_split(ids,test_size=.4,stratify=labels,random_state=SEED)
va, te = train_test_split(hold,test_size=.5,stratify=labels[hold],random_state=SEED)
print(len(tr),len(va),len(te))
assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
```

Cross-validation rotates training/validation folds; for model selection, fit preprocessing separately inside each fold. Hold out an independent test even when cross-validating. A pipeline prevents accidental full-dataset fitting when passed as the estimator to CV. Grouped/time splits require corresponding CV strategy.

### 3.5 Underfitting, overfitting, bias and variance

- **Underfitting:** too simple or insufficient optimization; high training error and poor validation performance.
- **Overfitting:** fits peculiarities/noise of training data too closely; excellent training metrics, worse validation metrics.
- **Bias:** systematic error from restrictive assumptions, e.g., fitting a straight line to a curved relationship. In bias–variance theory, bias is a property across hypothetical training samples, not necessarily social bias (a distinct issue).
- **Variance:** sensitivity of learned function to training sample changes, e.g., deep unstable trees.
- **Irreducible error:** uncertainty/noise not recoverable from chosen inputs and objective. Adding more complexity cannot remove all noise.

In a common squared-error setting, expected prediction squared error decomposes into noise variance plus squared bias plus estimator variance. This is not a universal algebraic decomposition for every metric. More data can reduce variance; regularization, model choice and feature quality affect bias and variance. Check train and validation curves rather than guessing.

### 3.6 Responsible deployment

A high holdout score does not guarantee fairness, safety, causal validity or future performance. Define deployment population, prediction time, costs, failure response, fallback and monitoring. Inferences should not expose sensitive data, memorized training records or private labels. Monitor changing distributions, classes and error rates; investigate rather than automatically retraining without oversight. Test latency and prediction consistency. Save only trusted model artifacts; pickle/joblib loading can execute code, so never load an untrusted file. Today's model outputs are for educational practice, not clinical or other consequential decisions.

---

## 4. Regression vs classification

| Property | Regression | Classification |
|---|---|---|
| Target | Numeric quantity with meaningful differences | Discrete category |
| Examples | Temperature, duration, continuous scores | Digit, species, spam/not spam |
| Prediction | Numeric estimate, e.g., 23.7 | Class label, optionally scores/probabilities |
| Typical loss | MAE, MSE, Huber | Log loss, hinge loss, impurity-based splits |
| Common metrics | MAE, MSE, RMSE, R² | Accuracy, precision, recall, F1, ROC-AUC |
| Algorithms | Linear/Ridge, KNN regressor, tree, forest, SVR | Logistic regression, KNN classifier, tree, forest, SVC, NB |

Binary classification: two classes. Multiclass: exactly one of K>2 classes. Multilabel: multiple independent or related labels can be true for one observation; often represent targets as several binary outputs. Multioutput regression predicts several numeric quantities. Ordinal targets have a meaningful rank but unequal gaps may make ordinary regression inappropriate. Choose model/objective and metrics based on the actual task.

Logistic Regression has "regression" in its name because it models log odds as a linear expression; it is generally a classification estimator. Conversely a support vector machine or decision tree can be adapted to regression. Do not judge the task merely by whether y is stored as an integer.

```python
r = LinearRegression().fit([[1],[2],[3]], [2.,4.,6.])
c = LogisticRegression().fit([[1],[2],[3],[4]], [0,0,1,1])
print("Regression:",r.predict([[2.5]]))
print("Classification:",c.predict([[2.5]]))
print("Class probabilities:",c.predict_proba([[2.5]]),c.classes_)
```

---

## 5. Linear Regression — one feature

### 5.1 Intuition, equation and terms

Simple linear regression estimates a numeric target using one feature. Imagine a reasonably straight relationship between study practice and a score in a controlled toy exercise. A line has a starting level and a slope. The slope describes the predicted change in target per one-unit change in the feature, **not proof of causation**.

```math
\hat y=b+w x
```

- b: intercept, predicted y at x=0 (which may be outside meaningful input range).
- w: slope/coefficient, change in predicted output for one unit of x.
- Residual convention here: e_i = y_i − ŷ_i. A positive residual means actual > predicted.
- Ordinary least squares (OLS) minimizes sum of squared residuals; MSE differs only by constant 1/n on a fixed training set.

```math
SSE=\sum_i(y_i-b-wx_i)^2, \qquad
MSE=\frac{1}{n}SSE
```

Squaring prevents positive and negative errors cancelling, emphasizes large deviations and allows differentiable optimization. It also makes OLS sensitive to outliers.

### 5.2 Manual least-squares fit

Given x = [1,2,3], y = [2,4,5], compute:

```math
\bar x=2,\qquad \bar y=\frac{11}{3}
```

```math
w=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},
\qquad b=\bar y-w\bar x
```

| x | y | x−2 | y−11/3 | Product | Squared x deviation |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | −1 | −5/3 | 5/3 | 1 |
| 2 | 4 | 0 | 1/3 | 0 | 0 |
| 3 | 5 | 1 | 4/3 | 4/3 | 1 |
| Total | | | | 3 | 2 |

w = 3/2 = 1.5, b = 11/3−3 = 2/3 ≈0.667. At x=4, predicted y = 6.667. Predictions at x=1,2,3 are 2.167,3.667,5.167; residuals −1/6, 1/3, −1/6. SSE = 1/6 ≈0.167; MSE=1/18 ≈0.0556. If x is constant, denominator is zero; separate slope cannot be determined by that formula.

```python
x = np.array([1.,2.,3.])
y = np.array([2.,4.,5.])
w = np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)
b = y.mean()-w*x.mean()
yhat = b+w*x
print("Manual",w,b,yhat)
print("MSE",np.mean((y-yhat)**2))
ols = LinearRegression().fit(x.reshape(-1,1),y)
assert np.allclose([b,w],[ols.intercept_,ols.coef_[0]])
print("x=4",ols.predict([[4.]]))
```

```python
grid_x=np.linspace(.5,4.2,100)
fig,ax=plt.subplots(figsize=(7,4.4))
ax.scatter(x,y,s=75,label="Observed")
ax.plot(grid_x,b+w*grid_x,color="#d97706",label="Least-squares line")
for xx,yy,yp in zip(x,y,yhat):
    ax.plot([xx,xx],[yy,yp],color="gray",linestyle="--")
ax.set(xlabel="Input x",ylabel="Target y",title="Ordinary least squares and residuals")
ax.legend();fig.tight_layout();plt.show()
```

### 5.3 Derivatives and gradient descent (Day 3 connection)

```math
J(w,b)=\frac{1}{n}\sum_i(b+wx_i-y_i)^2
```

```math
\frac{\partial J}{\partial w}=\frac{2}{n}\sum_i(b+wx_i-y_i)x_i,\qquad
\frac{\partial J}{\partial b}=\frac{2}{n}\sum_i(b+wx_i-y_i)
```

Update both using the gradient at the same parameter state:

```math
w\leftarrow w-\eta\frac{\partial J}{\partial w},\qquad
b\leftarrow b-\eta\frac{\partial J}{\partial b}
```

Here η is learning rate. Too large may overshoot/diverge, too small may progress slowly. OLS is convex; numerical least-squares solvers are commonly used instead of gradient descent for ordinary dense fits. The following exercise is educational, not the internal implementation of sklearn's LinearRegression.

```python
wg,bg=0.,0.
lr=.05
for step in range(3000):
    error=wg*x+bg-y
    dw=2*np.mean(error*x)
    db=2*np.mean(error)
    wg-=lr*dw
    bg-=lr*db
print("Gradient descent:",wg,bg)
assert np.allclose([wg,bg],[w,b],atol=1e-5)
```

### 5.4 Assumptions and checks

For predictive modeling, check an approximately linear conditional mean, independence or appropriate dependence-aware validation, stable distribution, reasonable residual errors and influential observations. Constant error variance (homoscedasticity), independence, model specification and normality under particular assumptions are especially relevant for classical standard errors, hypothesis tests and confidence intervals, not required just to compute OLS. Do not treat a coefficient as causal without identification assumptions/appropriate design. Residual plot curvature may suggest nonlinear relationships; funnel shape may suggest nonconstant variance. A prediction beyond training range is extrapolation and may be unreliable.

Linear regression is interpretable, fast and a strong baseline. It struggles with nonlinear relationships unless feature engineering captures them, outliers, extrapolation, multicollinearity for coefficient interpretation (in multiple regression), and real situations with unobserved confounders. Consider robust losses/transforms, nonlinear models or appropriate domain constraints, evaluate on validation data, and do not force an inappropriate model.

---

## 6. Multiple Linear Regression

### 6.1 More than one predictor

```math
\hat y=b+w_1x_1+w_2x_2+\cdots+w_px_p
```

One target with several features is **multiple** linear regression. Several targets is multioutput/multivariate regression, a different distinction.

Example: an invented delivery duration rule predicts minutes:
`ŷ = 5 + 3 × distance_km + 2 × stop_count`. For distance=4, stops=2, predicted duration = 5+12+4 = 21 minutes. Coefficient 3 is an estimated conditional change in prediction for one km holding other features fixed, not a guarantee about travel times.

### 6.2 Matrix form

With a column of ones to represent the intercept, let Z = [1 X] and β = [b,w₁,...,wₚ].

```math
\hat y=Z\beta,\quad
\min_\beta\lVert y-Z\beta\rVert_2^2
```

When Z has full column rank, the normal equation has the solution:

```math
\hat\beta=(Z^T Z)^{-1} Z^T y
```

Only valid as a literal inverse under the stated rank condition. In practice use a stable least-squares solver (QR/SVD-based or appropriate numerical implementation), not explicit inversion; ill-conditioning and rank deficiency can cause unreliable coefficients. `np.linalg.lstsq` computes a least-squares solution even in rank-deficient situations.

```python
X_multi=np.array([[1,1],[2,1],[1,2],[3,2],[4,1]],dtype=float)
y_multi=5+3*X_multi[:,0]+2*X_multi[:,1]
Z=np.column_stack([np.ones(len(X_multi)),X_multi])
beta,res,rank,svals=np.linalg.lstsq(Z,y_multi,rcond=None)
multi=LinearRegression().fit(X_multi,y_multi)
print("Coefficients:",beta,"rank:",rank)
print("Prediction [4,2]:",multi.predict([[4,2]]))
assert np.allclose(beta,np.r_[multi.intercept_,multi.coef_])
assert np.isclose(multi.predict([[4,2]])[0],21)
```

### 6.3 Multicollinearity and regularization

If features strongly correlate, distinct coefficient estimates may be unstable even if predicted values are acceptable. Perfectly duplicate columns make coefficient decomposition nonunique. Inspect data dictionary, correlation, rank and validation behavior. Avoid interpreting magnitude alone if units differ.

Ridge (L2) penalizes squared coefficients:

```math
\min_{w,b}\sum_i(y_i-b-w^Tx_i)^2+\alpha\sum_j w_j^2
```

Lasso (L1) penalizes absolute coefficients and can shrink some exactly to zero, depending on optimization and problem. Elastic Net combines penalties. Formulations and normalizations differ by implementation: check estimator docs before comparing α across algorithms. Typically intercept is not penalized in common centered regression formulations; confirm implementation if using a different solver. Standardize numeric inputs when penalty fairness across feature scales matters. Scaler must be fit on train only.

```python
ridge=Pipeline([("scale",StandardScaler()),("model",Ridge(alpha=1.0))])
ridge.fit(X_multi,y_multi)
print("Ridge prediction:",ridge.predict([[4,2]]))
print("Scaled-coordinate Ridge coefficients:",ridge.named_steps["model"].coef_)
```

Why doesn't Ridge exactly recover the true coefficients in this tiny noiseless example? Penalization trades fit against coefficient magnitude. In real noisy data that can improve generalization, but validate rather than assuming. Including x² and interaction x₁x₂ makes the model nonlinear in original inputs while still linear in learned coefficients. Do not fabricate features only available after prediction time.

---

## 7. Logistic Regression

### 7.1 From a line to probability

Ordinary linear predictions can be less than 0 or greater than 1, so directly interpreting them as probabilities is unsafe. Binary logistic regression models a linear score z and transforms it with the sigmoid.

```math
z=w^Tx+b,\qquad p(y=1\mid x)=\sigma(z)=\frac{1}{1+e^{-z}}
```

Positive class 1 probability p; class 0 probability 1−p. The sigmoid is S-shaped: as z becomes very large positive, p approaches 1; negative, approaches 0; z=0 yields 0.5.

```math
\log\frac{p}{1-p}=w^Tx+b
```

The odds p/(1−p) compare probability of event to probability of non-event. An odds of 3 means p=3/(1+3)=0.75. Coefficient w_j increases log-odds by w_j for a unit increase holding other inputs fixed; odds multiply by exp(w_j), not probability itself. This is an association in the fitted model, not automatically causal.

### Manual example

Let z=−3+1.2x. For x=2, z=−0.6, p≈0.354; x=3, z=0.6, p≈0.646. A threshold of 0.5 classifies the former as 0 and latter as 1. A threshold of 0.7 would classify both as 0. Threshold depends on decision objective and costs, not on a universal 0.5 rule. At z=0, x=2.5.

```python
from scipy.special import expit
xx=np.array([2.,2.5,3.])
z=-3+1.2*xx
p=expit(z)  # numerically stable sigmoid
print(pd.DataFrame({"x":xx,"z":z,"p":p,"class_at_0.5":(p>=.5).astype(int)}))
fig,ax=plt.subplots(figsize=(7,4.2))
z_grid=np.linspace(-8,8,200)
ax.plot(z_grid,expit(z_grid),color="#2563eb")
ax.axhline(.5,color="gray",linestyle="--");ax.axvline(0,color="gray",linestyle="--")
ax.set(title="Sigmoid turns a linear score into probability",xlabel="Logit z",ylabel="p(y=1)",ylim=(-.03,1.03))
fig.tight_layout();plt.show()
```

### 7.2 Training objective: binary cross-entropy

For true binary y and predicted probability p:

```math
L(y,p)=-[y\log p+(1-y)\log(1-p)]
```

Training minimizes average/sum negative log-likelihood, often plus regularization. For a true positive, p=0.9 gives loss −ln(0.9)≈0.105; p=0.1 gives −ln(0.1)≈2.303. Confident wrong predictions are penalized substantially. Use stable implementation to avoid log(0) and overflow. A binary unregularized derivative w.r.t. score z is p−y; for parameters, average gradient dw = Xᵀ(p−y)/n and db = mean(p−y). Solvers often use optimized methods rather than this basic gradient loop.

```python
def binary_log_loss(y,p):
    p=np.clip(np.asarray(p,dtype=float),1e-15,1-1e-15)
    y=np.asarray(y)
    return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
print(binary_log_loss([1],[.9]),binary_log_loss([1],[.1]))
```

### 7.3 Multiple features and multiclass

For binary classification with numeric X, the decision boundary at probability 0.5 is wᵀx+b=0. A linear boundary may not separate complex patterns without feature engineering. In multiclass, common approaches:

- One-vs-rest (OvR): a binary model per class vs all others; score comparison or normalized probabilities depending on estimator.
- Multinomial / softmax: joint distribution across classes using z_k for K classes.
 
```math
p_k=\frac{\exp(z_k)}{\sum_{j=1}^K\exp(z_j)}
```

Probabilities sum to 1. Stable softmax subtracts the largest score before exponentiating. For one true class k, multiclass cross-entropy equals −log(p_k). Most supported solvers in recent scikit-learn use multinomial loss for >2 classes; solver, penalty and version differ, consult docs. Avoid copying deprecated constructor options.

```python
logits=np.array([2.,1.,0.])
exp_scores=np.exp(logits-logits.max())
print(exp_scores/exp_scores.sum())
trainX=np.array([[1.,1.],[1.,2.],[2.,1.],[4.,4.],[5.,4.],[4.,5.]])
trainy=np.array([0,0,0,1,1,1])
logistic=Pipeline([("scale",StandardScaler()),
                   ("model",LogisticRegression(C=1.0,max_iter=2000,random_state=SEED))])
logistic.fit(trainX,trainy)
print(logistic.predict([[3.,3.]]))
print(logistic.predict_proba([[3.,3.]]))
```

### 7.4 Important hyperparameters and interpretation

| Parameter | Meaning |
|---|---|
| C | Inverse regularization strength in sklearn logistic regression; smaller C generally stronger penalty |
| penalty / regularization | L1/L2/elastic net/no penalty depending on solver/version |
| solver | Numerical optimization algorithm; supports specific objectives/penalties |
| max_iter | Iteration budget; if warnings persist inspect convergence and scaling |
| class_weight | Weighted classes, often useful for imbalance; changes training objective |
| fit_intercept | Whether to learn intercept |
| threshold (decision policy, not necessarily constructor) | Convert score/probability into decisions using validation and cost trade-off |

Pros: competitive and interpretable baseline, efficient, probability estimates, works well for linearly separable or approximately linear log-odds tasks with regularization. Cons: linear boundary without transformed features, can underfit complex interactions, sensitive to scaling/regularization and label noise, probability calibration not guaranteed. Unregularized separable data can yield diverging coefficient estimates. Probabilities should be checked with calibration curves/Brier/log loss if they drive decisions. Do not assume 0.9 model probability means 90% empirical correctness without evaluation.

---

## 8. K-Nearest Neighbors (KNN)

### 8.1 Intuition: ask the closest training examples

KNN is a nonparametric, instance-based or lazy learning method. During fit it primarily stores training data and builds suitable neighbor-search structures. During prediction, find the k closest samples and combine their labels (classification: vote) or targets (regression: average, optionally distance-weighted). No fitted line is required.

Distance examples:
```math
d_2(x,z)=\sqrt{\sum_{j=1}^p(x_j-z_j)^2},\quad
d_1(x,z)=\sum_{j=1}^p|x_j-z_j|
```

Minkowski distance with exponent p_dist ≥ 1 generalizes Manhattan (1) and Euclidean (2); avoid confusing exponent with feature count. Cosine distance/similarity may be more appropriate for some vector representations, but zero vectors and metric assumptions need care. For categorical features use appropriate encoding/distance; arbitrary category codes create false geometry.

### 8.2 Manual classification

Query Q=(2,2). Training examples:

| Point | Coordinates | Label | Euclidean distance to Q |
|---|---|---|---:|
| A | (1,2) | Red | 1 |
| B | (2,1) | Red | 1 |
| C | (3,2) | Blue | 1 |
| D | (4,4) | Blue | √8≈2.828 |
| E | (5,5) | Blue | √18≈4.243 |

For k=3, nearest A,B,C; majority Red (2 vs 1). Probability-like vote fraction for Red=2/3 with uniform weighting, not necessarily calibrated. For regression with targets 10,12,20 on these neighbors, prediction is (10+12+20)/3=14. With inverse-distance weights, closer samples contribute more. Zero-distance exact matches need careful handling; let the estimator's documented policy handle them. If equal-distance neighbors at the boundary or tied votes occur, label/order/tie policy can affect results.

```python
points=np.array([[1.,2.],[2.,1.],[3.,2.],[4.,4.],[5.,5.]])
point_labels=np.array(["Red","Red","Blue","Blue","Blue"])
query=np.array([2.,2.])
dist=np.linalg.norm(points-query,axis=1)
nearest=np.argsort(dist,kind="stable")[:3]
print(pd.DataFrame({"distance":dist,"label":point_labels}))
print("Nearest vote:",pd.Series(point_labels[nearest]).value_counts())
knn=KNeighborsClassifier(n_neighbors=3,weights="uniform").fit(points,point_labels)
print(knn.predict([query]),knn.predict_proba([query]),knn.classes_)
assert knn.predict([query])[0]=="Red"
```

### 8.3 Scaling is essential for many distance methods

Consider two features: height in cm and distance in meters. A numeric range of thousands in one column can dominate distance simply because of units. Fit a StandardScaler on training, then apply to validation/inference. Do not standardize categories automatically without considering geometry. For images with common intensity units, a fixed per-pixel range scaling or raw features may be more meaningful than amplifying rarely active pixels; validate choices.

```python
knn_pipeline=Pipeline([("scale",StandardScaler()),
                       ("model",KNeighborsClassifier(n_neighbors=3,weights="distance"))])
knn_pipeline.fit(points,point_labels)
print(knn_pipeline.predict([query]))
```

### 8.4 Hyperparameters and trade-offs

- k=1: very flexible, sensitive to noise/ties, training accuracy often high unless duplicates/conflicting labels.
- Larger k: smoother decision boundary, often lower variance but can wash out minority/local patterns and underfit.
- Choose k via validation/CV. It must not exceed training sample count when predicting.
- weights="uniform" vs "distance"; p and metric; algorithm (brute/kd_tree/ball_tree/auto); leaf_size for search structure.
- More dimensions: distances may become less informative (curse of dimensionality); feature selection/extraction and validation matter.
- Training relatively cheap, inference may cost roughly O(n·p) per query for brute-force distance; memory stores training data. Tree search may help in lower dimensions; high-dimensional search can degrade.
- Missing values and mixed units must be handled. KNN predictions may reflect biased densities, class imbalance and outliers. Local boundaries can work well for handwriting and similar examples when metric is appropriate.

---

## 9. Decision Trees

### 9.1 Intuition: a sequence of yes/no questions

A tree recursively splits the feature space into regions. A node asks a question such as "Is petal length ≤ 2.5 cm?" A branch corresponds to an answer. A leaf produces a prediction. Classification leaves typically use class proportions and predict the highest-weight class; regression leaves often predict the mean under squared-error criterion. Split choices are learned, not hard-coded by us.

- Root: initial node with all training samples.
- Internal/decision node: condition.
- Branch: outcome of condition.
- Leaf/terminal node: prediction.
- Depth: number of edges from root to node; root depth zero.
- Impurity: degree of mixed labels in classification (or spread of target in regression).
- CART-style trees greedily select binary splits; greedy local improvement is not guaranteed globally optimal.

### 9.2 Gini impurity

For class proportions p_k:

```math
G=1-\sum_{k=1}^{K}p_k^2
```

Pure node G=0. Binary 50/50 G=0.5. Weighted child impurity for a split:

```math
G_{split}=\frac{n_L}{n}G_L+\frac{n_R}{n}G_R,\qquad
\Delta G=G_{parent}-G_{split}
```

Example parent: 6 positives, 4 negatives, G=1−0.6²−0.4²=0.48. Proposed left child 4 positives,0 negatives (G=0), right child 2 positives,4 negatives (G=1−(2/6)²−(4/6)²=4/9≈.444). Weighted child G=4/10×0+6/10×4/9≈0.2667; gain≈0.2133. Compare gains of candidate thresholds, using training data only.

```python
def gini(counts):
    counts=np.asarray(counts,dtype=float)
    if counts.sum()==0: return 0.
    p=counts/counts.sum()
    return 1-np.sum(p*p)
gain=gini([6,4])-(4/10*gini([4,0])+6/10*gini([2,4]))
print("Parent",gini([6,4]),"Children weighted",.6*gini([2,4]),"Gain",gain)
```

### 9.3 Entropy and information gain

```math
H=-\sum_k p_k\log_2 p_k
```

Take 0 log 0 as 0 by continuity. Binary 50/50 entropy=1 bit, pure=0. With the same weighting, parent entropy minus child entropy is information gain. A 6:4 parent has entropy ~0.971 bits. Weighted child entropy for split above ~.551, gain ~.420 bits. Both Gini and entropy favor purer children, with different mathematical scales. Do not compare a raw entropy value against a Gini value.

```python
def entropy(counts):
    counts=np.asarray(counts,dtype=float)
    if counts.sum()==0:return 0.
    p=counts[counts>0]/counts.sum()
    return -np.sum(p*np.log2(p))
print(entropy([6,4]),entropy([6,4])-.6*entropy([2,4]))
```

### 9.4 Learn a toy tree and inspect it

```python
from sklearn.tree import export_text, plot_tree
treeX=np.array([[1.],[2.],[3.],[4.],[5.],[6.]])
treey=np.array([0,0,0,1,1,1])
tree=DecisionTreeClassifier(max_depth=2,random_state=SEED).fit(treeX,treey)
print(export_text(tree,feature_names=["measurement"]))
print(tree.predict([[2.5],[4.5]]))
fig,ax=plt.subplots(figsize=(8,4))
plot_tree(tree,feature_names=["measurement"],class_names=["class 0","class 1"],
          filled=True,rounded=True,ax=ax)
fig.tight_layout();plt.show()
```

The split threshold is 3.5 for this clean toy data. Regression trees select splits that reduce target impurity, e.g., weighted variance/squared error. In a leaf y=[2,4,9], mean 5 minimizes squared error; median 4 minimizes absolute error.

```python
rtree=DecisionTreeRegressor(max_depth=2,random_state=SEED).fit(treeX,[2.,4.,6.,8.,10.,12.])
print(rtree.predict([[2.5],[4.5]]))
```

### 9.5 Hyperparameters and limitations

| Parameter | Effect |
|---|---|
| max_depth | limits branch depth and complexity |
| min_samples_split | minimum samples before a node can split |
| min_samples_leaf | minimum samples in each child leaf |
| criterion | Gini, entropy/log_loss for supported classifier; squared/absolute error etc. for regression |
| max_features | subset of features considered, controls randomness |
| max_leaf_nodes | cap leaf count |
| ccp_alpha | cost-complexity pruning strength |
| class_weight | changes importance of classes |

Unrestricted trees can memorize training examples. A depth cap or larger leaves may lower variance; tune on validation/CV. Cost complexity pruning trades impurity against leaf count. Trees often need no monotonic scaling, learn nonlinear interactions and are easy to visualize when shallow. They can be unstable with small data changes, axis-aligned, greedy, piecewise constant and poor at extrapolation. Deep trees are not automatically interpretable. Impurity-based feature importance can favor high-cardinality features; assess using validation permutation importance and domain knowledge. Modern tree missing/categorical handling varies by estimator/version: today's pipelines use validated numeric features.

---

## 10. Random Forest

A random forest is an ensemble of randomized trees, not one giant tree. Each tree typically learns from a bootstrap sample of rows drawn with replacement, and each split considers a random subset of available features. Randomness creates diversity; averaging reduces variability of individual tree predictions when errors are not perfectly correlated.

### 10.1 Algorithm

1. Choose B trees.
2. For each tree, draw a bootstrap sample of n training rows with replacement (commonly default).
3. Grow a tree while randomly choosing feature candidates at each split.
4. Classification: combine each tree's class probability estimates (scikit-learn averages probabilities, then selects the highest). Other formulations may use majority vote. Regression: average numerical tree predictions.
5. Use only training-fitted ensemble to predict new inputs.

If a bootstrap draw contains n draws with replacement from n rows, chance one particular row is omitted is (1−1/n)^n, approaching e⁻¹≈0.368 for large n. Approximately 36.8% of distinct training rows may be out-of-bag for an individual tree; the exact number varies. OOB scoring uses trees that did not train on a given row and can provide a training-stage estimate when bootstrap is used; it is not an untouched external test and may be biased after model tuning. If preprocessed features are learned globally within training, OOB estimate may reflect preprocessing information from OOB rows.

### Manual aggregation

Three trees predict class probabilities for class 1 of 0.8,0.5,0.3. Forest average=1.6/3≈0.533; at threshold 0.5, predicted 1. Regression predictions 10,14,12 → average 12.

```python
rf=RandomForestClassifier(n_estimators=100,max_depth=4,max_features="sqrt",
                         random_state=SEED,n_jobs=1)
rf.fit(points,point_labels)
print(rf.predict([query]),rf.predict_proba([query]))
print("Trees:",len(rf.estimators_))
print("Impurity importances:",rf.feature_importances_)
```

### 10.2 Key hyperparameters

| Parameter | Role |
|---|---|
| n_estimators | Number of trees; more often stabilizes averages, increases compute/memory |
| max_depth/min_samples_leaf | complexity of individual trees |
| max_features | candidate feature subset at each split, balances individual strength/diversity |
| bootstrap | row sampling with replacement |
| max_samples | number/fraction drawn when bootstrap is enabled |
| oob_score | optional OOB estimate |
| class_weight | class weighting for classification |
| random_state | reproducible randomness |
| n_jobs | parallel execution controls |

Strengths: strong general-purpose nonlinear baseline, reduced variance compared to many single trees, captures feature interactions, often insensitive to scale, works for multiclass and regression. Weaknesses: heavier than single tree, less transparent, probability calibration can be imperfect, may extrapolate poorly for regression, can be biased by data distribution or spurious features. More trees do not fix leakage or label errors. Trees in a forest remain correlated; averaging cannot remove common systematic errors. For equally variable errors with correlation ρ, variance of average roughly σ²[ρ+(1−ρ)/B], illustrating why decorrelation matters under simplified assumptions.

---

## 11. Support Vector Machines (SVM)

### 11.1 Linear separating hyperplane and margin

Imagine two clusters. Many lines may separate them, but SVM seeks a boundary with a large margin, intuitively a buffer between the boundary and the closest influential examples. A hyperplane in p-dimensional input space is:

```math
w^Tx+b=0
```

Binary SVM commonly uses y ∈ {−1,+1}; predicted sign of score determines class. The perpendicular distance of point x to the plane is |wᵀx+b| / ||w||. In the canonical separable hard-margin formulation, support planes satisfy wᵀx+b=±1, total margin width=2/||w||. The boundary can be nonlinear after a kernel mapping.

Support vectors are influential training points; in separable hard-margin case closest points constrain the boundary. In soft-margin/nonseparable cases some points lie inside margin or violate constraints. Unlike KNN, kernel SVM's learned predictor depends on support vectors/coefficient weights, not simply neighborhood majority.

Manual toy case: one-dimensional points 0,1 labeled −1; 3,4 labeled +1. Midpoint boundary x=2, choose w=1 and b=−2 so nearest points x=1 and 3 have scores −1,+1. Margin width=2. New x=2.7 gives positive score .7 → +1. Actual optimization on noisy examples may differ.

### 11.2 Soft margin and hinge loss

Not all data are separable. Soft margin balances a large margin against classification violations.

```math
\min_{w,b,\xi}\quad\tfrac12\lVert w\rVert^2+C\sum_i\xi_i
\quad\text{subject to}\quad y_i(w^Tx_i+b)\ge 1-\xi_i,\ \xi_i\ge0
```

Equivalent linear slack/hinge formulation under matching conventions:

```math
L_{hinge}=\max(0,1-y_i(w^Tx_i+b))
```

For y=+1, score=2: loss 0; score=0.3: loss 0.7; score=−0.5: loss 1.5. C controls penalty of margin violations vs regularization. Larger C generally penalizes violations more, can fit tighter/complex boundaries; smaller C tolerates more violations in exchange for stronger regularization. Exact effect depends on data/scaling/kernel.

```python
print(np.maximum(0,1-np.array([1,1,1])*np.array([2.,.3,-.5])))
linear_svm=SVC(kernel="linear",C=10).fit([[0.],[1.],[3.],[4.]],[-1,-1,1,1])
print("Support vectors",linear_svm.support_vectors_.ravel())
print("Scores",linear_svm.decision_function([[1.5],[2.7]]))
```

### 11.3 Kernel trick

A linear separator in the original space may fail (e.g., concentric rings or XOR). A kernel computes inner products between implicit feature representations without explicitly listing all transformed dimensions. This permits nonlinear decision boundaries.

| Kernel | Formula/intuition |
|---|---|
| Linear | K(x,z)=xᵀz |
| Polynomial | K(x,z)=(γxᵀz+c₀)^d |
| RBF / Gaussian | K(x,z)=exp(−γ‖x−z‖²) |
| Sigmoid | tanh(γxᵀz+c₀), not a valid PSD kernel for every setting |

RBF γ determines how quickly similarity decays with distance. Larger gamma gives more local influence and may overfit; smaller gamma smoother boundaries, may underfit. C and gamma interact; scale features and compare hyperparameters using validation. "gamma=scale" in SVC uses a variance-based setting; exact implementation consult version docs. Kernel models can be computationally costly with large n; consider linear SVM or approximate kernels for appropriate tasks.

```python
from sklearn.datasets import make_circles
circleX,circley=make_circles(n_samples=160,noise=.07,factor=.4,random_state=SEED)
cxtr,cxva,cytr,cyva=train_test_split(circleX,circley,test_size=.3,
                                    stratify=circley,random_state=SEED)
for kernel in ["linear","rbf"]:
    pipe=Pipeline([("scale",StandardScaler()),("model",SVC(kernel=kernel,C=2,gamma="scale"))])
    pipe.fit(cxtr,cytr)
    print(kernel,"validation accuracy",pipe.score(cxva,cyva))
```

### 11.4 Scores, multiclass and support vector regression

SVC solves multiclass with one-vs-one classifiers internally, while the default `decision_function_shape="ovr"` represents per-class combined scores. These are not calibrated probabilities. For binary ROC use a score increasing toward the positive class; for multiclass OvR, compute class-vs-rest AUC separately with corresponding score columns and average. If actual probabilities are required, calibrate scores with appropriate training-only CV/validation using e.g., CalibratedClassifierCV and evaluate calibration; don't rely on SVC probability constructor behavior across versions. SVM can also solve regression (SVR) using an epsilon-insensitive tube; error inside ε incurs no corresponding absolute penalty in ε-insensitive objective, outside it is penalized. Today's notebook uses SVC classification and rank scores, not a probability calibration claim.

Pros: effective in many structured/high-dimensional tasks, margin regularization, flexible kernels; cons: scaling important, kernel training expensive for large datasets, kernel/hyperparameter sensitivity, support-vector representation less interpretable, outputs not inherently probability estimates.

---

## 12. Naive Bayes

### 12.1 Bayes' theorem and conditional independence

Naive Bayes is a generative probabilistic classifier. It models P(class) and P(features | class) and computes posterior class scores after observing features.

```math
P(C\mid X)=\frac{P(X\mid C)P(C)}{P(X)}
```

Naive assumption: features are conditionally independent given class, not necessarily independent in the overall population.

```math
P(X\mid C_k)=\prod_j P(x_j\mid C_k),\quad
\hat C=\arg\max_k P(C_k)\prod_j P(x_j\mid C_k)
```

The evidence denominator P(X) is common to classes when comparing. Compute logs to avoid underflow of products: log-prior + sum of log-likelihoods.

### 12.2 Manual spam example (invented probabilities)

Suppose P(spam)=0.4, P(nonspam)=0.6. Given spam, P(word "offer" present)=0.75 and P(word "urgent" present)=0.5. Given nonspam, probabilities 0.1 and 0.2. Assuming conditional independence, a message containing both has unnormalized spam score 0.4×0.75×0.5=0.15; nonspam 0.6×0.1×0.2=0.012. Normalize: spam posterior 0.15/(0.162)=0.9259; nonspam 0.0741. These are hypothetical quantities under the assumption, not actual spam performance. Correlated words can double-count evidence.

```python
scores=np.array([.4*.75*.5,.6*.1*.2])
print("Posteriors:",scores/scores.sum())
```

### 12.3 Main variants

| Variant | Feature model | Example |
|---|---|---|
| GaussianNB | Each numeric feature conditionally Gaussian with class-specific mean/variance | continuous measurements |
| MultinomialNB | Nonnegative counts/compatible nonnegative feature weights | bag-of-words counts |
| BernoulliNB | Binary indicators (presence/absence) | word present or not |
| ComplementNB | Complement class statistics; useful for some imbalanced text/count tasks | text |
| CategoricalNB | Discrete categorical feature likelihoods | categorical codes with appropriate encoding |

For Gaussian feature density:

```math
p(x_j\mid C_k)=\frac{1}{\sqrt{2\pi\sigma_{jk}^2}}
\exp\left(-\frac{(x_j-\mu_{jk})^2}{2\sigma_{jk}^2}\right)
```

Fit estimates class means and variances plus priors; var_smoothing adds variance stabilization. For count models smoothing α (Laplace α=1) prevents unseen tokens from making likelihood exactly zero. In a simple vocabulary of 3 words with count totals 6, counts [3,2,1], smoothed probabilities (counts+1)/(6+3)=[4/9,3/9,2/9]. MultinomialNB expects nonnegative inputs; a standard scaler that centers counts creates negatives and invalid input.

```python
from sklearn.feature_extraction.text import CountVectorizer
messages=["urgent offer now","offer win prize","meeting tomorrow","project report"]
spam_y=[1,1,0,0]
nb_text=Pipeline([("words",CountVectorizer()),("model",MultinomialNB(alpha=1.0))])
nb_text.fit(messages,spam_y)
print(nb_text.predict(["urgent offer","project meeting"]))
print(nb_text.predict_proba(["urgent offer","project meeting"]))
gnb=GaussianNB().fit(trainX,trainy)
print(gnb.predict([[3,3]]),gnb.predict_proba([[3,3]]))
bern=BernoulliNB(alpha=1).fit([[1,1],[1,0],[0,1],[0,0]],[1,1,0,0])
print(bern.predict_proba([[1,0]]))
```

Pros: fast fit/predict, strong baseline for suitable text/count data, explicit probability-like posterior, low memory; can work well with modest data. Cons: conditional independence often unrealistic (e.g., adjacent image pixels), Gaussian assumption may fail, correlated features can produce overconfident estimates, rare categories need smoothing, class priors can shift. Evaluate actual probabilities/calibration and accuracy separately. No need to scale purely for GaussianNB mathematical invariance under feature-wise affine transforms in ideal setting, but smoothing/numeric behavior can change; compare on validation.

---

## 13. Ensemble learning

An ensemble combines several predictors so the combined model can be more useful than any one. Diversity of errors, appropriate base models and aggregation procedure matter. If all base models are identical or make the same systematic mistake, combining them may not help.

| Ensemble approach | How learners relate | Aggregation |
|---|---|---|
| Hard voting | independently fitted diverse classifiers | majority/weighted votes |
| Soft voting | independently fitted probability models | average/weighted probabilities |
| Bagging | independently fitted randomized samples | average/vote |
| Random forest | bagged randomized trees with feature subset | average predictions/probabilities |
| Boosting | sequential additive weak learners | weighted/additive predictions |
| Stacking | base predictions feed a learned meta-model | meta-model trained on proper out-of-fold features |

Example votes of three classifiers: [A,A,B] → A. Soft voting class-1 probabilities [0.51,0.51,0.01] → average ≈0.343 → class 0 at 0.5, while hard votes would produce class 1. Thus soft and hard voting can disagree. Use compatible class ordering and calibrated probabilities if decision quality depends on probability interpretation. Assign weights based on training/validation and avoid optimizing test scores.

```python
vote=VotingClassifier(estimators=[
    ("log",LogisticRegression(max_iter=2000)),
    ("knn",KNeighborsClassifier(n_neighbors=3)),
    ("tree",DecisionTreeClassifier(max_depth=2,random_state=SEED))
],voting="soft")
vote.fit(trainX,trainy)
print(vote.predict([[3.,3.]]),vote.predict_proba([[3.,3.]]))
```

Stacking requires out-of-fold base predictions for training the meta-model; if you train the meta-model using base predictions on examples those bases fit on, you risk severe leakage/optimistic performance. For CV, nested transformations and appropriate grouping/time boundaries apply. Avoid adding many models blindly: compare to simpler baseline, measure training/inference cost and reproducibility.

---

## 14. Bagging and Boosting

### 14.1 Bagging (Bootstrap Aggregating)

Fit several copies of a base estimator to different bootstrapped training subsets or other randomized subsets, then aggregate. Usually independent fits can run in parallel. Deep trees have high variance; averaging improves stability when errors differ.

```python
bag=BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                      n_estimators=30,bootstrap=True,max_samples=1.0,
                      random_state=SEED,n_jobs=1)
bag.fit(trainX,trainy)
print(bag.predict([[3.,3.]]),bag.predict_proba([[3.,3.]]))
```

Modern sklearn uses estimator= for base estimators; much older tutorials use base_estimator. Bagging may also select feature subsets or sample without replacement (different method). Random forest differs because it usually considers randomized feature subsets at each tree split in addition to bootstrapped rows. Bagging doesn't sequentially learn from previous model errors.

### 14.2 AdaBoost (conceptual binary version)

AdaBoost adds weak learners sequentially and puts more attention on previous incorrectly classified training examples. A classic binary formulation for y∈{−1,+1}:
1. Initialize sample weights w_i=1/n.
2. Fit learner h_t with current weights.
3. Weighted error ε_t=Σw_i 1[y_i≠h_t(x_i)] (if weights normalized).
4. Assign learner weight:

```math
\alpha_t=\tfrac12\log\frac{1-\epsilon_t}{\epsilon_t}
```

5. Update w_i←w_i exp(−α_t y_i h_t(x_i)), then normalize.
6. Final prediction sign(Σα_t h_t(x)).

This is a classic binary derivation; actual library variants (e.g., multiclass SAMME) use related but not identical weights/error formulas and edge handling. ε<0.5 is needed for positive learner weight in this simplified binary setup; perfect and very poor learners require special treatment. For ε=0.25, α≈0.5493. Correct predictions multiply weight by exp(−α); wrong by exp(+α). Often focuses on difficult examples, but mislabeled outliers may get excessive influence.

```python
eps=.25
alpha=.5*np.log((1-eps)/eps)
old=np.full(4,.25)
correct=np.array([1,1,1,-1])
new=old*np.exp(-alpha*correct);new/=new.sum()
print("Classic binary alpha:",alpha,"updated weights:",new)
ada=AdaBoostClassifier(n_estimators=30,learning_rate=.5,random_state=SEED)
ada.fit(trainX,trainy)
print(ada.predict([[3.,3.]]))
```

### 14.3 Gradient boosting

Build an additive model in stages, starting with a constant predictor. Fit each new weak learner to approximate the negative gradient of the chosen loss with respect to current predicted scores.

```math
F_t(x)=F_{t-1}(x)+\eta h_t(x)
```

For squared-error regression, negative gradient is proportional to residual y−F. With targets [10,12,14], initial mean 12, residuals [−2,0,2]. A weak learner that estimates [−2,0,2] and learning rate .5 produces predictions [11,12,13]; residuals shrink. In classification, gradients arise from logistic or multinomial loss, not simply hard-label errors. Learning rate and number of stages interact; shallow weak trees, subsampling and regularization can control complexity. Boosting often reduces bias and may reduce variance with regularization, but overfitting/noise sensitivity are possible.

```python
targets=np.array([10.,12.,14.])
current=np.full(3,targets.mean())
residual=targets-current
updated=current+.5*residual
print("Before",current,"residual",residual,"after",updated)
boost=GradientBoostingClassifier(n_estimators=50,learning_rate=.1,max_depth=2,
                                 random_state=SEED)
boost.fit(trainX,trainy)
print(boost.predict([[3.,3.]]))
```

Modern histogram-based gradient boosting, XGBoost, LightGBM and CatBoost are related implementations with different split algorithms, regularization, categorical support and software dependencies; not required today. Use early stopping or tuning on appropriate validation, not the final holdout. Sequential stages can be expensive compared with parallel bags; performance depends on features, task, hyperparameters and compute.

### 14.4 Summary comparison

| | Bagging | Boosting |
|---|---|---|
| Fit order | Independent randomized fits | Sequential corrections |
| Data/weight mechanism | Bootstrap/random subset | Reweighting or loss gradients |
| Typical goal | Stabilize high-variance learners | Build strong additive predictor from weak learners |
| Base models | Often deep trees | Often shallow trees |
| Parallelism | Across independent models | Stages dependent, per-stage work may parallelize |
| Outliers/noise | Can still harm; averaging may stabilize | Can focus heavily on hard/noisy points |
| Examples | Bagged trees, forest | AdaBoost, gradient boosted trees |

---

## 15. Model evaluation — before calculating anything

Evaluation estimates how well a model performs on data representing a task and population. A metric is a measurement, not a complete statement of usefulness. Choose a primary metric in advance based on consequences; examine secondary metrics, uncertainty, per-group behavior, computation and errors. Do not compare classification accuracy with regression R², or model results from different arbitrary splits as if equivalent. Always compare a naive baseline.

For both labs:
- Freeze sample identities and splits with seeds; check disjoint IDs and group/time independence as applicable.
- Fit preprocessing and estimator on train only, do not filter test examples based on errors.
- Compare all predeclared models on identical validation samples; choose by validation primary metric.
- Report same untouched test set for fixed candidates for teaching, but do not select a new winner by looking at test results. The prespecified validation choice remains the decision.
- Annotate observed differences and uncertainty. A tiny point estimate difference is not proof one model is superior. A future evaluation is needed if you change choices based on test outputs.

### Regression example for manual metrics

True y=[3,−0.5,2,7], predicted ŷ=[2.5,0,2,8]. Use residual e=y−ŷ.

| Actual | Predicted | Residual | Absolute error | Squared error |
|---:|---:|---:|---:|---:|
| 3 | 2.5 | 0.5 | 0.5 | 0.25 |
| −0.5 | 0 | −0.5 | 0.5 | 0.25 |
| 2 | 2 | 0 | 0 | 0 |
| 7 | 8 | −1 | 1 | 1 |
| Sum | | −1 | 2 | 1.5 |

```python
actual=np.array([3.,-.5,2.,7.])
pred=np.array([2.5,0.,2.,8.])
err=actual-pred
print(pd.DataFrame({"actual":actual,"predicted":pred,"residual":err,
                    "absolute_error":np.abs(err),"squared_error":err**2}))
```

## 16. Mean Absolute Error (MAE)

```math
MAE=\frac{1}{n}\sum_{i=1}^n|y_i-\hat y_i|
```

Intuition: how far predictions are from actual answers on average, ignoring the sign. The unit is the original target unit (minutes, cm, score units). Lower is better; minimum 0. In the example MAE=2/4=0.5. If all predictions have +10 error, MAE=10, not zero. MAE treats an extra unit of error the same regardless of current magnitude, and is less sensitive to extremes than MSE but not immune. A constant prediction minimizing total absolute error is a median (under equal weights). Absolute error is not differentiable at zero; optimization can use subgradients/appropriate methods. Use MAE when typical absolute error cost is roughly linear and easy to interpret.

```python
mae=np.mean(np.abs(err))
print(mae,mean_absolute_error(actual,pred))
assert np.isclose(mae,.5)
```

## 17. Mean Squared Error (MSE) and Root Mean Squared Error (RMSE)

```math
MSE=\frac{1}{n}\sum_i(y_i-\hat y_i)^2,\qquad RMSE=\sqrt{MSE}
```

Example MSE=1.5/4=0.375 (squared target units); RMSE≈0.61237 (target units). Squaring gives disproportionately larger cost to large errors. Errors 1 and 9 yield MAE=5, MSE=(1+81)/2=41, RMSE≈6.40. Errors 5 and 5 have same MAE but RMSE=5. Under equal weights, constant mean minimizes squared error. RMSE≥MAE on the same residuals (nonnegative magnitudes and RMS–arithmetic mean inequality); when all absolute errors are equal, they match. MSE minimized and RMSE minimized select the same predictions on the exact same data, since sqrt is monotonic. RMSE is not average signed error or residual standard deviation in all cases.

```python
mse=mean_squared_error(actual,pred)
rmse=np.sqrt(mse)  # works across scikit-learn releases
print("MSE",mse,"RMSE",rmse)
assert np.isclose(mse,.375)
assert rmse>=mae
```

Do not use deprecated squared=False argument when version-sensitive API alternatives exist. Square-rooted MSE is clear and portable. Outliers can dominate RMSE. Inspect residual distributions and unit consistency.

## 18. R² score — coefficient of determination

```math
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
```

Numerator is residual sum of squares (SSE); denominator is total sum of squares (SST) around the **evaluation target mean**. In example mean y=11.5/4=2.875; SST=29.1875; R²=1−1.5/29.1875≈0.9486. Note that a constant predictor using the **evaluation** mean would give mathematical baseline R²=0; in legitimate prediction, use training mean baseline, which may yield test R² below 0 if means differ.

```python
sse=np.sum(err**2);sst=np.sum((actual-actual.mean())**2)
manual_r2=1-sse/sst
print("SSE",sse,"SST",sst,"R2",manual_r2,r2_score(actual,pred))
print("Poor prediction R2",r2_score(actual,np.full(len(actual),100.)))
assert np.isclose(manual_r2,r2_score(actual,pred))
```

- R²=1 for perfect predictions when SST>0.
- R²=0 equals squared-error performance of the evaluation mean.
- R²<0 possible, sometimes strongly negative: worse than this retrospective constant reference.
- No units. Not "accuracy percentage", not causation, not direct MAE, not guaranteed comparable across populations with differing target variability.
- If evaluation target is constant, denominator zero, raw R² undefined or −∞ depending on errors. Scikit-learn defaults to finite substitute scores for common optimization contexts (1 perfect, 0 imperfect); document this when applicable. Less than two samples R² not defined.
- Adjusted R² (overview): 1−(1−R²)(n−1)/(n−p−1), used in appropriate in-sample regression contexts with intercept and n>p+1 to account for predictor count; not a replacement for holdout evaluation.

```python
print(r2_score([4,4,4],[4,4,4]),r2_score([4,4,4],[4,4,3]))
```

### Regression diagnostic chart

```python
fig,axes=plt.subplots(1,2,figsize=(9,4))
axes[0].scatter(actual,pred)
lo=min(actual.min(),pred.min());hi=max(actual.max(),pred.max())
axes[0].plot([lo,hi],[lo,hi],"--",color="gray")
axes[0].set(xlabel="Actual",ylabel="Predicted",title="Predicted vs actual")
axes[1].scatter(pred,err)
axes[1].axhline(0,linestyle="--",color="gray")
axes[1].set(xlabel="Predicted",ylabel="Actual − predicted",title="Residuals")
fig.tight_layout();plt.show()
```

A cloud near diagonal indicates agreement, residual pattern near zero is desirable. Systematic curvature or directional bias may reveal misspecification; larger spread at larger predictions may indicate changing error variance. High R² and low MAE on training are not strong evidence of generalization. Use validation/test residuals and avoid tuning from test plots.

---

## 19. Confusion matrix

A confusion matrix counts how actual classes relate to predicted classes. For sklearn convention, rows actual, columns predicted. Fix label ordering to avoid ambiguous orientation.

Binary with negative=0, positive=1:

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | TN (true negative) | FP (false positive) |
| Actual positive | FN (false negative) | TP (true positive) |

Illustrative classifier on 100 examples: TN=50, FP=10, FN=8, TP=32. Correct predictions 82; predicted positives 42; actual positives 40. Positive class must be defined explicitly. False positive alarms and false negatives missed cases can have different costs. For a spam filter a false positive might hide legitimate mail; false negative leaves spam in inbox.

```python
y_true=np.repeat([0,1],[60,40])
y_pred=np.array([0]*50+[1]*10+[0]*8+[1]*32)
cm=confusion_matrix(y_true,y_pred,labels=[0,1])
tn,fp,fn,tp=cm.ravel()
print(cm,tn,fp,fn,tp)
fig,ax=plt.subplots(figsize=(5,4))
sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",cbar=False,
            xticklabels=["Negative","Positive"],yticklabels=["Negative","Positive"],ax=ax)
ax.set(xlabel="Predicted",ylabel="Actual",title="Binary confusion matrix")
fig.tight_layout();plt.show()
```

For K classes, confusion matrix is K×K; diagonal correct, off-diagonal mistakes by class pair. One-vs-rest counts for class k: TP=cm[k,k], FN=row sum minus TP, FP=column sum minus TP, TN=total−TP−FN−FP. Row-normalized matrix estimates recall distribution conditional on actual class; column-normalized estimates composition of predicted class. If a class absent, denominator zero; display support and handle carefully. Never silently omit difficult classes in labels. Counts give context to percentages.

```python
multi_actual=[0,0,1,1,2,2,2]
multi_pred=[0,1,1,2,2,0,2]
mc=confusion_matrix(multi_actual,multi_pred,labels=[0,1,2])
print(mc)
print(confusion_matrix(multi_actual,multi_pred,labels=[0,1,2],normalize="true"))
```

---

## 20. Accuracy, precision, recall and F1-score

Use the binary confusion matrix from Section 19.

### 20.1 Accuracy

```math
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}=\frac{82}{100}=0.82
```

Accuracy measures overall correct fraction, can be good on balanced tasks with similar error costs. It can mislead on rare-class problems. If 99% cases belong to class 0, always predicting 0 yields 99% accuracy but detects none of class 1.

### 20.2 Precision (positive predictive value)

```math
Precision=\frac{TP}{TP+FP}=\frac{32}{42}\approx0.762
```

Of predicted positives, how many are truly positive? High precision helps when false alarms are costly. If no predicted positives, undefined; choose handling explicitly (e.g., zero_division=0 for demonstration and report zero predicted positives). Precision depends on prevalence of the positive class and threshold. Don't confuse precision in ML classification with numerical precision.

### 20.3 Recall (sensitivity, TPR)

```math
Recall=\frac{TP}{TP+FN}=\frac{32}{40}=0.8
```

Of actual positives, how many detected? High recall helps when misses costly. If no actual positives, undefined. Specificity/TNR=TN/(TN+FP)=50/60≈.8333, false-positive rate FPR=FP/(FP+TN)=.1667, false-negative rate FNR=FN/(FN+TP)=.2.

### 20.4 F1 score

```math
F_1=\frac{2PR}{P+R}=\frac{2TP}{2TP+FP+FN}
=\frac{64}{82}\approx0.7805
```

Harmonic mean of precision and recall; only high if both reasonably high. F1 ignores TN, so it is not universally sufficient. What matters depends on costs. General Fβ=(1+β²)PR/(β²P+R), β>1 emphasizes recall, β<1 emphasizes precision, β=1 equal. Choose metric based on goal, not whichever makes model look best.

```python
p1=precision_score(y_true,y_pred,zero_division=0)
r1=recall_score(y_true,y_pred,zero_division=0)
f1=f1_score(y_true,y_pred,zero_division=0)
print("Accuracy",accuracy_score(y_true,y_pred),"Precision",p1,"Recall",r1,"F1",f1)
assert np.isclose(f1,64/82)
```

### 20.5 Multiclass averaging

- **Per-class:** treat each class one-vs-rest, report precision/recall/F1/support (number of true examples).
- **Macro:** unweighted mean across classes, gives rare class equal weight.
- **Weighted:** average weighted by support; common classes dominate.
- **Micro:** pool TP, FP, FN across classes, then compute metric. For ordinary single-label multiclass with all classes included, micro P=R=F1=accuracy.
- **Balanced accuracy:** mean recall across classes; binary equals average sensitivity and specificity. Macro recall usually coincides when same present class set and weighting chosen; be careful absent labels.
- **Samples averaging:** multilabel setting, compute per-example then average, not ordinary single-label multiclass.

```python
print(classification_report(multi_actual,multi_pred,labels=[0,1,2],zero_division=0))
for avg in ["macro","weighted","micro"]:
    print(avg,precision_score(multi_actual,multi_pred,average=avg,zero_division=0),
          recall_score(multi_actual,multi_pred,average=avg,zero_division=0),
          f1_score(multi_actual,multi_pred,average=avg,zero_division=0))
print("Balanced accuracy",balanced_accuracy_score(multi_actual,multi_pred))
```

Using macro F1 as the primary classifier metric in the practical gives each digit class equal importance. Accuracy is reported separately, along with macro P/R/F1, weighted F1, balanced accuracy and per-class support. Macro F1 averages class F1 values; it is generally not identical to harmonic mean of macro precision and macro recall.

---

## 21. ROC curve and AUC

### 21.1 Ranking scores and thresholds

A classifier may produce score s(x) or p(y=1|x). To make a positive decision choose threshold t and predict 1 if score≥t. Decreasing threshold normally selects more positives (nondecreasing recall and FPR on fixed set), but precision may go up or down depending on order of scores. The threshold changes confusion matrix without retraining model. ROC evaluates ranking across thresholds; not a single operating point.

```math
TPR=\frac{TP}{TP+FN},\qquad FPR=\frac{FP}{FP+TN}
```

ROC plots FPR (horizontal) against TPR (vertical). Start (0,0) for no positive predictions (threshold above max), end (1,1) when all positive. Handle tied scores as a group; a threshold cannot split identical scores using only score. Ideal near top-left; random uninformative expected diagonal; deliberately reversed ranking may fall below diagonal. Use actual ranking scores, not hard predicted class labels, for informative curves. For an SVC score, ensure sign/column corresponds to chosen positive label.

### 21.2 Hand calculation

Four examples true [1,0,1,0] and score [.9,.8,.6,.2]. Positives=2, negatives=2.

| Threshold (score≥t) | TP | FP | TPR | FPR |
|---|---:|---:|---:|---:|
| >0.9 | 0 | 0 | 0 | 0 |
| 0.9 | 1 | 0 | 0.5 | 0 |
| 0.8 | 1 | 1 | 0.5 | 0.5 |
| 0.6 | 2 | 1 | 1 | 0.5 |
| 0.2 | 2 | 2 | 1 | 1 |

AUC = area under ROC = probability a randomly chosen positive has greater score than a randomly chosen negative, with half credit for tied scores. In example 4 positive-negative pairs: .9 vs .8/.2 wins both, .6 vs .8 loses and .6 vs .2 wins. 3/4=0.75. Trapezoid from FPR 0→.5 at TPR .5 gives .25; .5→1 at TPR 1 gives .5; area .75. AUC=1 perfect ranking; ≈.5 chance ranking expectation; lower than .5 can indicate reversed ranking, noise or sampling. Undefined without positive and negative examples. ROC-AUC does not establish calibrated probabilities or a good threshold. Strong discrimination can coexist with poor calibration or low precision at rare prevalences.

```python
roc_y=np.array([1,0,1,0])
roc_scores=np.array([.9,.8,.6,.2])
fpr,tpr,thresholds=roc_curve(roc_y,roc_scores,drop_intermediate=False)
print(pd.DataFrame({"FPR":fpr,"TPR":tpr,"threshold":thresholds}))
auc=roc_auc_score(roc_y,roc_scores)
print("AUC",auc)
assert np.isclose(auc,.75)
fig,ax=plt.subplots(figsize=(5.4,4.7))
ax.plot(fpr,tpr,marker="o",label=f"ROC AUC={auc:.2f}")
ax.plot([0,1],[0,1],"--",color="gray",label="Chance reference")
ax.set(xlim=(0,1),ylim=(0,1.03),xlabel="False positive rate",ylabel="True positive rate",title="ROC curve: four examples")
ax.legend(loc="lower right");fig.tight_layout();plt.show()
```

### 21.3 Multiclass ROC

For K classes, define binary target for each class k: 1 if y=k, else 0. Use scores s_k from correctly aligned probability/decision columns. Compute binary ROC and AUC separately per class (OvR); macro AUC mean of class-specific AUCs. Weighted macro means weight by class support; micro can pool scores across classes but raw scores from different classes may not have comparable scales. One-vs-one AUC is another strategy. Scikit-learn's direct multiclass `roc_auc_score(...,multi_class="ovr")` usually expects valid class probabilities summing to one and aligned with labels. For arbitrary decision scores, use explicit binary OvR computations instead (as notebook does). Do not pass arbitrary score vectors into a method that expects probabilities.

```python
ys=np.array([0,0,1,1,2,2])
sc=np.array([[.8,.1,.1],[.5,.4,.1],[.2,.7,.1],[.1,.6,.3],[.2,.2,.6],[.1,.3,.6]])
per_class_auc={k:roc_auc_score((ys==k).astype(int),sc[:,j])
               for j,k in enumerate([0,1,2])}
print(per_class_auc,"macro",np.mean(list(per_class_auc.values())))
```

### 21.4 ROC vs Precision–Recall

ROC uses TPR and FPR, which are conditional on actual class. PR curve plots precision versus recall. Baseline precision of an uninformative ranking in expectation equals positive prevalence. Under severe imbalance, even a low FPR may generate many false positives. PR curve and average precision (AP) can be more revealing. AP is a stepwise weighted average of precision over recall increments (implementation details matter); not necessarily trapezoidal PR-AUC. Do not compare AP across very different prevalences without context. ROC-AUC also depends on sampling/representativeness, not just prevalence.

```python
pr,rc,pr_thresholds=precision_recall_curve(roc_y,roc_scores)
print("Average precision",average_precision_score(roc_y,roc_scores))
fig,ax=plt.subplots(figsize=(5.5,4.3))
ax.step(rc,pr,where="post",label="PR")
ax.axhline(roc_y.mean(),color="gray",linestyle="--",label="Prevalence")
ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1.03),ylim=(0,1.03),title="Precision–recall trade-off")
ax.legend();fig.tight_layout();plt.show()
```

### 21.5 Threshold selection

Choose operating point on validation with explicit cost/constraints (e.g., minimum recall while maximizing precision, or minimize expected error cost). Freeze threshold before test. Threshold may need reevaluation if prevalence or deployment costs change. Score calibration measures whether predicted probabilities correspond to frequencies, often assess reliability diagram, Brier score and log loss. If true positives are 10% of population, threshold 0.5 is not automatically optimal. In multiclass ordinary argmax predicts one label; a rejection/abstention rule needs separate calibration, cost and evaluation. Do not claim guaranteed safe decisions from a single metric.

---

## 22. Class imbalance

Imbalance occurs when label proportions differ substantially. It matters when rare classes carry high importance, poor decision costs or limited representation. Ordinary accuracy can hide minority failure: 980 negatives, 20 positives; always negative classifier TN=980, FN=20, FP=TP=0. Accuracy 98%, recall 0, precision undefined (reported 0 by policy), F1 0, balanced accuracy .5. Random uninformative ROC-AUC typically .5 for constant tied scores when both classes present; class prior predicts prevalence without individual ranking.

```python
imb_y=np.array([0]*980+[1]*20)
imb_pred=np.zeros(1000,dtype=int)
print(confusion_matrix(imb_y,imb_pred))
print("Accuracy",accuracy_score(imb_y,imb_pred),"Recall",recall_score(imb_y,imb_pred),
      "F1",f1_score(imb_y,imb_pred),"Balanced acc",balanced_accuracy_score(imb_y,imb_pred))
print("Constant-score AUC",roc_auc_score(imb_y,np.zeros_like(imb_y)))
```

### Strategies

| Strategy | What it does | Pitfall |
|---|---|---|
| Better data/labels | More representative rare examples | Quality, cost, privacy |
| Stratified split | Approximate class proportions on IID samples | Does not correct imbalance; group/time consistency may matter more |
| Cost-sensitive learning / class_weight | Give larger training loss weight to certain classes | May trade precision for recall, can alter calibration |
| Random oversampling | Repeat minority training examples | Overfit duplicated samples; do inside train folds only |
| Random undersampling | Remove some majority training examples | Loses information, changes priors |
| Synthetic resampling (e.g., SMOTE) | Interpolate training minority neighborhoods | May create unrealistic features, leakage if before split; optional external imbalanced-learn library |
| Threshold adjustment | Select decisions using validation criteria | Requires reliable scores, cost and monitoring |
| Suitable metrics | Per-class, macro F1, balanced accuracy, AP, PR curve | No single metric captures all costs |
| Domain-specific anomaly approaches | Consider rare novel events differently | Requires task-appropriate evaluation |

Balanced class weights often use n/(K*n_k) based on training counts. For 980 / 20 with K=2, weights≈.510 and 25, inversely proportional to prevalence. Weighting changes objective and may hurt probability calibration; fit on train and validate. Do not oversample/undersample held-out sets if evaluating realistic deployment prevalence. Resampling must happen only within training folds, including when cross-validating. Verify subgroup coverage and data generation mechanisms; an imbalanced dataset does not always need artificially balanced decisions.

```python
from sklearn.datasets import make_classification
ix,iy=make_classification(n_samples=800,n_features=6,n_informative=4,n_redundant=0,
                          weights=[.95,.05],class_sep=1,random_state=SEED)
ixtr,ixva,iytr,iyva=train_test_split(ix,iy,test_size=.3,stratify=iy,random_state=SEED)
for weight in [None,"balanced"]:
    proc=Pipeline([("scale",StandardScaler()),
                   ("model",LogisticRegression(class_weight=weight,max_iter=2000,random_state=SEED))])
    proc.fit(ixtr,iytr); pp=proc.predict(ixva)
    print(weight, "precision",precision_score(iyva,pp,zero_division=0),
          "recall",recall_score(iyva,pp,zero_division=0), "F1",f1_score(iyva,pp,zero_division=0),
          "AP",average_precision_score(iyva,proc.predict_proba(ixva)[:,1]))
```

These are synthetic data and one held-out validation split, not proof class weighting always improves F1. For practical model selection use preselected metric and suitable independent tests. Evaluate and report consequences of missed rare cases, false alarms, calibration, group differences and uncertainty.

---

## 23. Algorithm comparison and choosing models

| Model | Typical strength | Scaling? | Main controls | Main limitation |
|---|---|---|---|---|
| OLS linear | Fast, interpretable numeric baseline | Not necessary for plain solution, helps numeric conditioning | fit_intercept; feature design | Linear assumptions, outliers/extrapolation |
| Multiple linear / Ridge | Many features, shrinkage | Ridge usually benefits | alpha | Collinearity, nonlinearities |
| Logistic regression | Strong linear classifier baseline | Usually helpful with penalties | C, solver, class_weight | Limited boundary, calibration |
| KNN | Local patterns, simple | Usually very important | k, metric, weights | High-dimensional distance, prediction cost |
| Tree | Nonlinear interpretable small splits | Usually not required | depth, leaves, pruning | Variance, axis-aligned |
| Forest | Diverse nonlinear ensemble | Usually not required | trees, depth, features | Larger, less interpretable, no natural extrapolation |
| SVM | Margin + kernels | Usually important | C, gamma, kernel | Scaling and large-n compute |
| Naive Bayes | Fast suitable likelihoods/counts | Variant-dependent | smoothing, priors | Independence and likelihood assumptions |
| Bagging | Stabilize unstable estimators | Base-estimator-dependent | number/subsets | Cannot fix shared bias |
| Boosting | Strong additive nonlinear models | Tree-based usually not | stages, learning rate, depth | Sequential, noise/overfit sensitivity |

No model is universally best. Choose by problem structure, data scale, deployment latency/memory, explainability, error costs, fairness requirements, evaluation evidence and robustness. Start with simple Dummy baselines, then a transparent baseline model. Add complexity for a reason. Accuracy alone cannot describe how errors are distributed.

### Diagnosing one model better than another

1. Same X and y splits, same labels, same fitting scope; transformation appropriate to each model and learned only from train.
2. Baseline: is any model meaningfully better than guessing/training mean?
3. Primary validation metric and secondary metrics; compare training vs validation gap.
4. Examine confusion matrix/per-class recall or residual error pattern on validation.
5. Relate difference to model structure: e.g., adjacent pixels correlated, Naive Bayes independence assumption violated; local neighbor structure benefits KNN; RBF captures nonlinear similarity; deep trees can fragment image space; averaging reduces tree variance.
6. Use measured numbers but label algorithm-based explanation as a hypothesis. To show cause, run controlled training/validation ablations (same splits, vary one choice).
7. Use CV with proper pipeline for stability across splits. On common paired held-out rows, comparisons are paired; uncertainty intervals/paired bootstrap can help. A small difference may reflect sampling noise. Do not choose a model based on a single test leaderboard.

### Evaluation extras (preview)

- Log loss and Brier measure probability quality; ROC measures ranking, not calibration.
- Training time/inference time: use controlled repeated benchmarks on equivalent hardware; a single run can be noisy.
- Learning curve: plot training/validation performance against sample size, with proper resplitting.
- Validation curve: vary hyperparameter and evaluate via training CV; inspect under/overfit.
- A model may be fair on aggregate and fail underrepresented groups. Collect appropriate data and evaluate subgroup outcomes ethically and lawfully.
- Interpret permutation importance on validation rather than relying solely on training impurity importance. Holdout observations can be documented but must not drive new decisions without fresh independent data.

---

## 24. Practical project A — regression

### Question and data

Use the scikit-learn bundled diabetes regression example: 442 observations, 10 numeric inputs and a continuous recorded outcome one year later, as defined in dataset documentation. This is a standard small tabular **educational** regression benchmark, not a clinically validated model or medical advice; do not use predictions for real people or treatment. Load with `scaled=False` so any scaling for penalized models is learned only on training data, rather than accepting pre-scaled full-dataset feature values. No external connection required. Exact columns have documented dataset meanings; some abbreviated features are not fully self-explanatory, so avoid speculative biological interpretations.

Compare fixed candidates:
- DummyRegressor mean: baseline.
- Simple Linear Regression using only the documented bmi column (predeclared for demonstrating one feature; not feature selection based on holdout outcomes).
- Multiple Linear Regression using all 10 columns.
- Ridge (scaled pipeline using all 10 features).
- Random Forest Regressor (nonlinear comparison using all features).

Use a common fixed 60/20/20 train/validation/test split. The notebook audits duplicate feature rows and uses independent-record split only when no exact feature duplicates are found, notes unknown original group dependencies and dataset limitation. Primary metric validation RMSE; report MAE, MSE, RMSE, R² on same held-out test rows after freezing selection; residual and predicted-vs-actual plots. No new test-based tuning. Regression simple-vs-multiple differ in approved input set intentionally to teach both. Ridge/forest use all ten. 

```python
from sklearn.datasets import load_diabetes
diab=load_diabetes(as_frame=True,scaled=False)
print(diab.data.shape,diab.target.shape)
print(diab.feature_names)
print(diab.data.isna().sum())
```

## 25. Practical project B — classification

### Question and data

Use scikit-learn `load_digits`, 1,797 handwritten digit images represented as 64 numerical pixel intensities (8×8, integer values 0–16), 10 labels 0–9. It is a bundled copy of a historical UCI optical-digits test partition; today's inner splits are an instructional resplit of this dataset, **not the original official benchmark or external independent handwriting population**. Unknown writer/group overlap is a limitation. Audit exact feature duplicates; if found, group by vector before splitting. In the reference run exact feature rows are unique. Use fixed stratified 60/20/20 split, verify nonoverlap, ten classes present. Use the same 64 pixels for all candidates. Inputs are images but classical models consume flattened numerical features.

Train a Dummy most-frequent baseline plus Logistic Regression, KNN, Decision Tree, Random Forest, RBF SVM, Gaussian Naive Bayes, Bagging and Gradient Boosting. All hyperparameters predeclared as educational comparators, not an exhaustive tuning claim. Logistic scale learned on training; KNN/SVC use common intensity units (fixed/model-relative choice documented in notebook). Trees and GaussianNB use raw intensities. This is a fair task-level comparison with same splits/objective; each model can have appropriate preprocessing. Select by validation macro F1 with fixed tie policy; report all locked models' same test accuracy, macro P/R/F1, balanced accuracy, macro OvR AUC using probabilities or per-class decision scores. No calibration claim. Inspect predetermined model's test confusion matrix and mistakes only after selection frozen; interpret them as descriptive results, no retuning on test. Compare selected model with single tree/Naive Bayes; distinguish observed result vs plausible explanation.

```python
from sklearn.datasets import load_digits
digits=load_digits()
print(digits.data.shape,digits.images.shape,digits.target.shape)
print(pd.Series(digits.target).value_counts().sort_index())
fig,axes=plt.subplots(1,5,figsize=(8,2.2))
for i,ax in enumerate(axes):
    ax.imshow(digits.images[i],cmap="gray",vmin=0,vmax=16)
    ax.set_title(str(digits.target[i]));ax.axis("off")
fig.suptitle("Bundled examples (dataset illustration)")
fig.tight_layout();plt.show()
```

### Required acceptance checks

- [ ] Train at least one regression model and a Dummy baseline.
- [ ] Train at least three classification algorithms plus Dummy baseline (reference notebook trains eight).
- [ ] Same test rows for all regressors within regression task and all classifiers within classification task; no overlap with train/validation.
- [ ] Fit transforms only on train.
- [ ] Metrics implemented, actual results saved, dimensionality and no-nonfinite checks.
- [ ] Confusion matrix, ROC/AUC, class metric comparison; imbalance demo using synthetic data.
- [ ] Explain observed differences with possible causes and limits, no universal-best claim.
- [ ] Run all notebook cells from fresh kernel, complete independent exercises, save Markdown and notebook to GitHub.

Demo project numbers depend on seed and versions. Actual reference results appear in the notebook and in the results section below. Do not invent model performance or change choices after seeing test numbers.

### Actual reference execution results

Executed with Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5 and fixed seed 42. Held-out metrics below are from real code execution, not fabricated numbers.

**Observed regression result (reference run):** train / validation / test = 265 / 88 / 89. The locked validation choice is **Multiple linear**, validation RMSE 49.150. On the shared test it gives MAE 46.724, MSE 3245.611, RMSE 56.970 and R² 0.4389; Dummy mean RMSE 76.906. Simple linear test RMSE 67.044, multiple linear 56.970. Retrospective test-lowest candidate: Random forest — no new choice is made. The validation RMSE difference between multiple linear and Ridge is only 0.054, so that small difference is not compelling evidence of superiority. Multiple vs simple differ in available inputs, and L2 may stabilize coefficients. Forest train RMSE 35.488 vs validation 53.494; this gap suggests variance/fit differences, not proof of a mechanism. Limited sample, outcome noise and unseen dependencies restrict conclusions. No clinical validity.

**Shared regression test results:**

| Model | MAE | MSE | RMSE | R2 |
|---|---:|---:|---:|---:|
| Dummy mean | 66.7289 | 5914.4869 | 76.9057 | -0.0225 |
| Simple linear | 55.2107 | 4494.9038 | 67.0440 | 0.2229 |
| Multiple linear | 46.7240 | 3245.6114 | 56.9703 | 0.4389 |
| Ridge | 46.7941 | 3258.5197 | 57.0834 | 0.4367 |
| Random forest | 44.5239 | 3133.8033 | 55.9804 | 0.4582 |

**Observed classification result (reference run):** train / validation / test = 1078 / 359 / 360. Frozen validation choice: **RBF SVM**, validation macro F1 0.9833; test accuracy 0.9889, macro precision 0.9894, macro recall 0.9887, macro F1 0.9888, macro OvR AUC 0.9994. It classified 356 of 360 test digits correctly. Compare 0.8117 for decision tree, 0.8247 for Gaussian NB, and 0.0186 for Dummy majority. KNN validation macro F1 0.9749, test macro F1 0.9832; the chosen SVM and KNN are close, differing by just 2 correctly classified test examples. Tree training macro F1 1.0000 versus validation 0.8526, consistent with overfitting risk. The test-leading model is RBF SVM retrospectively — selection remains RBF SVM. These results depend on feature representation, hyperparameters and particular split; no universal-best claim.

**Shared classification test results:**

| Model | accuracy | macro_precision | macro_recall | macro_F1 | macro_OVR_AUC |
|---|---:|---:|---:|---:|---:|
| Dummy majority | 0.1028 | 0.0103 | 0.1000 | 0.0186 | 0.5000 |
| Logistic regression | 0.9639 | 0.9659 | 0.9636 | 0.9640 | 0.9915 |
| KNN | 0.9833 | 0.9842 | 0.9830 | 0.9832 | 0.9968 |
| Decision tree | 0.8111 | 0.8164 | 0.8109 | 0.8117 | 0.8950 |
| Random forest | 0.9639 | 0.9654 | 0.9637 | 0.9637 | 0.9990 |
| RBF SVM | 0.9889 | 0.9894 | 0.9887 | 0.9888 | 0.9994 |
| Gaussian NB | 0.8222 | 0.8650 | 0.8229 | 0.8247 | 0.9592 |
| Bagging trees | 0.9194 | 0.9238 | 0.9193 | 0.9184 | 0.9933 |
| Gradient boosting | 0.9306 | 0.9305 | 0.9306 | 0.9301 | 0.9895 |

**Observed imbalance drill:** The validation F1 rule selected Unweighted; validation threshold 0.1798, with validation precision 0.583 and recall 0.700. On heldout, default precision/recall = 0.250/0.105; validation-chosen precision/recall = 0.524/0.579. These are observed outcomes from synthetic data, not guaranteed future operating characteristics.

---

## 26. Practice exercises (try without answers)

1. Identify X, y, sample and one leakage feature for delivery-duration prediction.
2. A matrix X has 120 rows and 6 features. What are shapes of X, y, a single example and a single-feature dataset?
3. Explain training vs inference and give two learned parameters and two hyperparameters.
4. Decide regression, binary/multiclass/multilabel: predicting temperature, spam, digit, multiple topic tags.
5. For x=[1,2,3], y=[3,5,7], calculate w,b and predict x=6.
6. For simple fit y=3+2x, evaluate prediction at x=4 and residual if observed y=10.
7. Calculate MSE/gradient for one sample x=2,y=6 at w=1,b=0; make one step η=.1 using both derivatives at old point.
8. A multiple regression yhat=5+2x1−x2. Predict x1=4,x2=3. Explain coefficients.
9. Why is explicit matrix inversion often inappropriate for multiple regression?
10. Explain multicollinearity and how Ridge may help.
11. Calculate sigmoid for z=0 and z=ln(3).
12. For model p=.8 on actual y=1 vs actual y=0, compute binary log loss.
13. Name a two-class threshold objective where threshold lower than .5 may make sense; explain cost trade-off.
14. Calculate Euclidean distances from (1,1) to (1,2),(3,1),(0,0) and nearest label if labels A,B,A and k=3.
15. Explain why scaling matters to KNN and how k affects bias/variance.
16. Compute Gini for 7 class-A and 3 class-B.
17. Compute weighted child impurity if children (5A,0B) and (2A,3B); gain from Exercise 16.
18. Train a shallow tree and inspect thresholds with export_text.
19. Compare single tree and random forest; why does combination help?
20. Three tree regressors predict [8,12,13]; compute average.
21. For SVM w=2,b=−4 in one dimension, boundary and canonical margin width?
22. Calculate hinge loss y=−1, score=.5.
23. Compare effect of C/gamma qualitatively and why scaling matters.
24. Given prior P(A)=.3 P(B)=.7 and likelihood P(x|A)=.8 P(x|B)=.2, compute posterior A.
25. Name Gaussian/Multinomial/Bernoulli Naive Bayes inputs and conditional independence meaning.
26. Explain hard vs soft voting and how stacking can leak.
27. Compare bagging vs boosting.
28. AdaBoost classic binary ε=.2; calculate alpha.
29. Squared-loss boosting y=[5,7], predictions [4,4], learner approximates residual exactly, η=.5. New prediction?
30. True [1,3,5], pred [2,3,3]. Compute MAE, MSE, RMSE, R² manually.
31. Confusion matrix [[80,10],[5,5]]. Calculate accuracy, precision, recall, F1, specificity and explain.
32. What is macro versus weighted F1? Why not report only accuracy?
33. Scores positives [.9,.4], negatives [.8,.1]. Calculate AUC via pairs.
34. Explain why ROC from hard predicted labels is limited, and precision-recall curve usefulness.
35. Imbalance with 995 negatives and 5 positives; always 0. Calculate accuracy, recall, balanced accuracy.
36. Explain why oversampling before split leaks and how class weights differ.
37. Design fair train/val/test pipeline and precommit primary metrics.
38. Run notebook and explain validation-selected classifier vs single tree with actual numbers, plausible reasons and uncertainty.
39. Describe why high test score does not guarantee deployment success.
40. Explain how to prevent unsafe leakage in future time-based/writer-grouped examples.

## 27. Worked exercise solutions

1. X: distance, traffic information known at order time, approved route/stop inputs. y: observed duration. Sample: an order. Leakage: actual arrival timestamp if predicting before travel. 2. (120,6), (120,), (1,6), (120,1). 3. Training learns; inference predicts with frozen model. Coefficients and split thresholds are learned; k and depth are hyperparameters. 4. Regression, binary, multiclass, multilabel. 5. w=2,b=1, yhat=13. 6. Prediction 11, residual = −1. 7. Prediction 2, error prediction−actual=−4, MSE=16; dw=2(−4)×2=−16, db=−8. w_new=2.6,b_new=.8. 8. 5+8−3=10; predicted marginal changes +2 and −1 holding other input fixed. 9. Rank deficiency/conditioning; use least-squares solver. 10. Correlated predictors make coefficients unstable; L2 shrinks them, may improve stability/validation.

11. .5 and .75. 12. −ln(.8)=.2231 for y=1; −ln(.2)=1.6094 for y=0. 13. If missing positives high cost, a lower threshold may improve recall at expense of false positives; select on validation. 14. 1,2,√2; A majority. 15. Units distort distances, small k often higher variance, large k smoother/high bias. 16. 1−.49−.09=.42. 17. First pure G=0, second G=1−.16−.36=.48; weighted .24, gain .18. 18. See tree implementation. 19. Forest diversity/averaging can reduce variance, not always superior. 20. Mean=11.

21. Boundary x=2, ||w||=2 so width=1. 22. max(0,1−(−1)(.5))=1.5. 23. Larger C penalizes violations more; larger RBF gamma makes local influence; feature scales affect distance and penalties. 24. .24/(.24+.14)=.63158. 25. Gaussian continuous, Multinomial nonnegative counts, Bernoulli binary; features independent given class under model assumption. 26. Hard votes class, soft combines probabilities; stacking requires out-of-fold predictions to train meta-model. 27. Independent randomized learners vs sequential additive corrections. 28. .5 ln(.8/.2)=.6931. 29. Residual [1,3], updated [4.5,5.5].

30. Residual [−1,0,2], MAE=1, MSE=5/3≈1.667, RMSE≈1.291, SST=8, R²=1−5/8=.375. 31. TN=80,FP=10,FN=5,TP=5. Accuracy=.85, precision=5/15=.333, recall=.5, F1=10/25=.4, specificity=80/90=.889. 32. Macro weights each equally; weighted by actual support, accuracy masks minority failures. 33. 3/4=.75. 34. Hard predictions yield few threshold points; PR shows positive precision/recall under imbalance. 35. Accuracy=.995, recall=0, balanced accuracy .5. 36. Duplicates/synthetic samples can cross partitions if formed before split, weight loss without changing held-out data. 37. Fixed integrity checks, split, training pipeline fit, validate/tune, lock decisions, test once. 38. Use actual notebook evidence, not generic claims. 39. Distribution shifts, missing populations, subgroup errors, unknown dependencies, calibration, latency and real decision costs. 40. Group writer records; chronological cutoff and availability-aware features, fit preprocessing on train folds, keep heldouts separate.

```python
# Verify selected arithmetic solutions.
assert np.isclose(.5*np.log(4),.69314718056)
assert np.isclose(gini([7,3])-.5*gini([5,0])-.5*gini([2,3]),.18)
a=np.array([1.,3.,5.]); h=np.array([2.,3.,3.])
assert np.isclose(mean_absolute_error(a,h),1)
assert np.isclose(mean_squared_error(a,h),5/3)
assert np.isclose(r2_score(a,h),.375)
yy=np.array([1,1,0,0]); ss=np.array([.9,.4,.8,.1])
assert np.isclose(roc_auc_score(yy,ss),.75)
print("Arithmetic checks passed")
```

---

## 28. Interview and viva questions with answers

| Question | Concise answer |
|---|---|
| 1. What is supervised learning? | Learn predictive mapping from labeled examples. |
| 2. Features vs labels? | Inputs available before prediction vs outcome. |
| 3. What is a sample? | One atomic observation at selected granularity. |
| 4. Training vs inference? | Learn parameters vs apply fitted model. |
| 5. Parameter vs hyperparameter? | Estimated coefficient vs chosen configuration. |
| 6. Regression vs classification? | Numeric target vs discrete class. |
| 7. Binary vs multiclass vs multilabel? | Two, one of many, or several simultaneous labels. |
| 8. Why split data? | Learn and estimate generalization separately. |
| 9. Validation vs test? | Tune vs independent frozen evaluation. |
| 10. Data leakage? | Use information unavailable at prediction or from holdout during fit. |
| 11. Why pipeline? | Keep preprocessing fit scope consistent. |
| 12. Underfitting? | Too restrictive or inadequately optimized; high errors even on train. |
| 13. Overfitting? | Learns noise; train good but validation weaker. |
| 14. Bias–variance intuition? | Restrictive assumption vs sensitivity to samples. |
| 15. What is OLS? | Minimize sum of squared errors. |
| 16. Slope vs intercept? | Marginal predicted change vs prediction at x=0. |
| 17. Residual? | Actual minus predicted in this convention. |
| 18. Why square errors? | Nonnegative penalty, emphasis on large errors, differentiability. |
| 19. What is gradient descent? | Repeatedly step opposite loss gradient. |
| 20. Learning rate? | Step size controlling optimization. |
| 21. Simple vs multiple linear? | One predictor vs many. |
| 22. Why no explicit inverse? | Rank/conditioning and numerical stability. |
| 23. Multicollinearity? | Correlated columns destabilize coefficient estimates. |
| 24. Ridge vs Lasso? | L2 vs L1 penalty. |
| 25. Linear coefficients prove causality? | No, require appropriate causal assumptions/design. |
| 26. Why logistic regression classification? | Models log odds, maps to class probabilities. |
| 27. Sigmoid(0)? | 0.5. |
| 28. Odds if p=.75? | 3. |
| 29. Log loss penalizes what? | Especially confident wrong probabilities. |
| 30. Softmax? | Normalize exponential class scores. |
| 31. What is C in logistic/SVC? | Inverse regularization or violation penalty trade-off, respectively. |
| 32. What is threshold? | Decision cutpoint on scores/probs. |
| 33. KNN training? | Store/organize examples. |
| 34. KNN inference? | Find neighbors, vote/average. |
| 35. Why scaling? | Distances and penalty meanings depend on units. |
| 36. Curse of dimensionality? | High-dimensional distances/sampling get challenging. |
| 37. Gini impurity formula? | 1−sum p². |
| 38. Entropy? | Negative sum p log₂p. |
| 39. Information gain? | Parent impurity minus weighted child impurity. |
| 40. Why prune trees? | Control complexity/variance. |
| 41. Why trees less dependent on scaling? | Ordered split thresholds, monotonic scale preserves ordering. |
| 42. Why random forest? | Diverse tree averaging can stabilize. |
| 43. Bootstrap? | Sample with replacement. |
| 44. OOB? | Training rows omitted from a tree's bootstrap sample. |
| 45. Forest probability in sklearn? | Average tree probability estimates. |
| 46. What is support vector? | Influential training point in learned margin solution. |
| 47. SVM margin? | Buffer/distance between canonical support planes. |
| 48. Hinge loss? | max(0,1−y score). |
| 49. Kernel trick? | Compute feature-space inner products implicitly. |
| 50. RBF gamma? | Controls distance similarity decay. |
| 51. SVC scores probabilities? | No, need proper calibration for probability. |
| 52. Naive Bayes assumption? | Feature conditional independence given class. |
| 53. Gaussian vs MultinomialNB? | Continuous Gaussian likelihood vs nonnegative counts. |
| 54. Laplace smoothing? | Add pseudocounts to avoid zero likelihood. |
| 55. Why use logs in NB? | Avoid probability-product underflow. |
| 56. Hard vs soft voting? | Classes vs probability aggregate. |
| 57. Bagging vs boosting? | Independent randomized fits vs sequential additive adjustments. |
| 58. Gradient boosting fits what? | Approximate negative gradient of loss wrt scores. |
| 59. What is AdaBoost reweight? | Emphasize prior mistakes. |
| 60. Why out-of-fold stacking? | Avoid using overoptimistic in-sample base predictions. |
| 61. MAE? | Mean absolute residual. |
| 62. MSE? | Mean squared residual. |
| 63. RMSE? | Root MSE, target units. |
| 64. Can R² be negative? | Yes, worse than evaluation-mean squared error. |
| 65. Is R² classification accuracy? | No. |
| 66. Confusion matrix orientation sklearn? | True rows, predicted columns. |
| 67. TP/FP/FN/TN? | Correct positive, false alarm, miss, correct negative. |
| 68. Precision? | Fraction predicted positives truly positive. |
| 69. Recall? | Fraction actual positives detected. |
| 70. F1? | Harmonic mean of P and R. |
| 71. Specificity? | TN/(TN+FP). |
| 72. Macro vs micro vs weighted? | Equal class average, pooled counts, support-weighted class average. |
| 73. Balanced accuracy? | Mean per-class recall. |
| 74. ROC axes? | FPR x, TPR y. |
| 75. AUC meaning? | Ranking probability with half credit ties. |
| 76. AUC same as calibration? | No. |
| 77. Why PR on rare labels? | Reveals many false positives relative to rare positives. |
| 78. Why accuracy misleading for imbalance? | Majority can dominate overall score. |
| 79. When resample? | Train folds only, not held-out data. |
| 80. What makes comparison fair? | Identical heldouts, proper fit scope, predeclared metric/selection, documented uncertainty. |

## 29. Self-assessment — 50 marks

Try closed-notes. Suggested mastery ≥40/50; revisit weak topics regardless of total.

| Task | Marks |
|---|---:|
| Define X, y, training/inference, task type and leakage example. | 5 |
| Fit simple line to x=[1,2,3], y=[2,4,5], compute w,b and prediction x=4; explain multiple regression. | 5 |
| Explain sigmoid, log-odds, binary cross-entropy, threshold. | 5 |
| KNN distance, scaling and k; tree Gini gain example. | 5 |
| Compare tree, forest, bagging, boosting, identify two hyperparameters. | 5 |
| Explain SVM margin/C/gamma and Naive Bayes assumption with Bayes calculation. | 5 |
| For Exercise 30 compute all four regression metrics. | 5 |
| For Exercise 31 compute P/R/F1/accuracy and interpret FP/FN. | 5 |
| Explain ROC/AUC, imbalance and threshold selection. | 5 |
| Use notebook results to compare locked candidates, justify validation choice, explain limitations. | 5 |

Answer key: Sections 2–4; Section 5 example; Section 7; Sections 8–9; Sections 10,13–14; Sections 11–12; solutions 30–31; Sections 21–22; actual project outputs. Award credit for correct formulas, calculations and honest interpretation, not memorized buzzwords.

---

## 30. GitHub, revision and mastery

Suggested structure:

```text
AI-Learning-Journey-2027/
├── Day-01/
├── Day-02/
├── Day-03/
├── Day-04/
└── Day-05/
    ├── Day-05-Supervised-Machine-Learning.md
    └── supervised_ml.ipynb
```

Keep local .venv, caches, secrets and notebook checkpoints out of version control (Day 4 .gitignore guidance). Notebook outputs contain public teaching data only in our examples; inspect your own outputs for sensitive information before uploading. Run from clean kernel and record package versions. From repository root:

```bash
git status
git add Day-05/Day-05-Supervised-Machine-Learning.md Day-05/supervised_ml.ipynb
git diff --cached --stat
git commit -m "Day 05: Supervised learning models and evaluation"
git push
```

Files supplied for your repository, not uploaded automatically. GitHub may render math and Mermaid differently in certain contexts; source remains readable.

### Mastery checklist

- [ ] I know every prerequisite and can distinguish target/features and train/inference.
- [ ] I can solve simple OLS, sigmoid, distance, impurity, hinge and Bayes calculations manually.
- [ ] I can explain what each of 8 classification algorithms learns and how it predicts.
- [ ] I understand bagging and boosting, forest diversity, hyperparameters, over/underfit.
- [ ] I can calculate MAE, MSE, RMSE, R², confusion, P/R/F1, ROC/AUC and class imbalance examples.
- [ ] I can design leakage-safe split/pipeline and report baseline.
- [ ] I ran project with actual results, selected by validation, did not retune on test.
- [ ] I explained observed differences without claiming universal superiority.
- [ ] I completed exercises/viva/self-assessment and reviewed code/plots.
- [ ] I committed files and wrote which concepts need revision.

### Official references (version-matched docs recommended)

- Scikit-learn supervised learning: https://scikit-learn.org/stable/supervised_learning.html
- Linear models: https://scikit-learn.org/stable/modules/linear_model.html
- Neighbors: https://scikit-learn.org/stable/modules/neighbors.html
- Trees: https://scikit-learn.org/stable/modules/tree.html
- Ensembles: https://scikit-learn.org/stable/modules/ensemble.html
- SVM: https://scikit-learn.org/stable/modules/svm.html
- Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html
- Model evaluation: https://scikit-learn.org/stable/modules/model_evaluation.html
- ROC-AUC: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
- Probability calibration: https://scikit-learn.org/stable/modules/calibration.html
- Common pitfalls: https://scikit-learn.org/stable/common_pitfalls.html
- Cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- Diabetes regression dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html
- Digits dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- NumPy quickstart: https://numpy.org/doc/stable/user/quickstart.html
- Pandas user guide: https://pandas.pydata.org/docs/user_guide/index.html
- Matplotlib plot types: https://matplotlib.org/stable/plot_types/index.html

**End of Day 05.** Model results are always context-specific. Learn the mechanics, then verify behavior on your own data with an honest evaluation.
