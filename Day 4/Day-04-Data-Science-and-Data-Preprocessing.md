# Day 04 — Data Science and Data Preprocessing

**Monday, 4 January 2027 | AI Learning Journey | From zero to practical AI engineering**

> Today's goal: take a raw table, understand what every cell means, detect and document problems, create useful charts, and prepare trustworthy features for a future model. You do not have to train an advanced model today. You do have to understand why a model cannot learn reliably from data it has not been prepared to interpret.

**Companion deliverable:** `01_exploratory_data_analysis.ipynb`

---

## 0. How to learn today

Read each concept before running its code. Predict the output on paper. Run the code, change one input, and explain the resulting change in your own words. Type some examples yourself instead of mechanically copying everything. If a term feels difficult, revisit Days 1–3. This is a teaching document, not a reference manual covering every function in every library.

### Outcomes

By the end of the day, you should be able to:

- Create and inspect numeric arrays, slice them, understand broadcasting and perform vectorized computations with NumPy.
- Load, inspect, transform, combine, summarize and clean tables with Pandas.
- Recognize structural, semantic and statistical problems, not merely Python errors.
- Explain every major preprocessing choice: missing data, duplicates, outliers, encoding, scaling, feature engineering and selection.
- Divide examples into independent training, validation and test sets and avoid information leakage.
- Draw and interpret all five required charts, with meaningful observations instead of merely saying what the chart looks like.
- Deliver a reproducible notebook documenting a public dataset, raw-to-clean decisions, EDA, model-preparation steps and limitations.

### Learning route (flexible, not an obligation to finish at a particular hour)

| Session (IST) | Study | Produce |
|---|---|---|
| 08:00–08:45 | Setup and revise Day 3 | Working environment, shape and statistics quiz |
| 08:45–11:00 | NumPy | Small arrays and shape exercises |
| 11:15–13:15 | Pandas | Mini table, files, joins, summaries |
| 14:00–16:30 | Data preprocessing | Cleaning decision log, split and transformations |
| 16:45–18:00 | Visualization | Five charts and interpretations |
| 19:00–21:00 | Full public-dataset project | Executed notebook and evidence of checks |
| 21:00–21:30 | Review and GitHub | Exercises, self-assessment, commit |

Adjust the pace as needed; understanding takes priority over duration. Use breaks, meals and adequate rest.

### Prerequisite knowledge — revise before beginning

| From | Concept | Why needed today |
|---|---|---|
| Day 1 | Variables, numbers, strings, booleans, lists, dictionaries, indexing, loops, conditionals | Data is represented as values and collections |
| Day 2 | Functions, exceptions, modules, file paths, CSV, JSON, virtual environments | Reusable data-processing code and reading files |
| Day 3 | Vectors, matrices, shape, mean, median, variance, standard deviation, quartiles, correlation, probability, sampling | Arrays, distributions, scale, anomalous measurements and data splitting |
| Today | Basic table literacy: row, column, unit, identifier, target | Understand what one observation represents |

Quick checks: `len([2,4,6])` is 3; Python indexes start at 0; the slice `[1:3]` includes index 1 and 2 but excludes index 3; the mean of 2, 4, 6 is 4. A matrix of 10 observations and 4 features has shape `(10, 4)`. If any of these are difficult, practice before moving on.

### Software and setup (before running the first program)

| Tool | Kind | Purpose |
|---|---|---|
| Python 3.11 or 3.12 (recommended baseline) | Offline runtime | Executes Python |
| VS Code with Python and Jupyter extensions | Offline editor | Write and run code/notebooks |
| JupyterLab or Jupyter Notebook | Offline, in browser | Interactive notebook and rich output |
| NumPy | Python library | Numerical arrays |
| Pandas | Python library | Tabular data |
| Matplotlib | Python library | Plotting |
| Seaborn | Python library | Statistical visualization |
| scikit-learn | Python library | Built-in dataset, splitting, preprocessing, feature selection |
| SciPy | Python library | Statistical computations and scikit-learn dependency |
| openpyxl | Python library | Read/write modern Excel `.xlsx` files |
| Git | Offline version control | Commit and history |
| GitHub | Online repository | Store notes and notebook |
| Google Colab | Optional online notebook | Alternative if local setup fails |

No GPU, API key, paid subscription, database server or Excel application is required. Internet is initially needed to install packages unless cached or preinstalled, and for GitHub/Colab. The project uses the Iris dataset shipped with scikit-learn; once installed, it can run without downloading data. For other datasets, obtain the files lawfully and read their licenses. Excel support here means modern XLSX; old XLS and other formats may require different engines.

Run in a terminal (not a Python cell):

```bash
python --version
python -m venv .venv
```

Activation on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activation on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Activation on macOS/Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn scikit-learn scipy openpyxl jupyterlab ipykernel
python -m ipykernel install --user --name ai2027 --display-name "Python (AI 2027)"
python -m jupyter lab
```

Open the supplied notebook and select **Python (AI 2027)**. Run cells from top to bottom. Notebook state persists between executions; Restart Kernel and Run All verifies fresh execution. On some systems the Python launcher is `py` or `python3` instead of `python`. In Colab, install a missing package with `%pip install package_name` in a cell, then restart if requested.

```python
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import scipy
import openpyxl

print("Python:", sys.version.split()[0])
for library in (np, pd, matplotlib, sns, sklearn, scipy, openpyxl):
    print(library.__name__, library.__version__)
```

The exact version installed in January 2027 may differ from this document's validation environment. Keep a record of package versions, do not blindly copy a version number from a tutorial, and consult the version-matched docs when an API differs. For a snapshot of your environment, `python -m pip freeze > requirements.txt`. This records transitive dependencies too; review it before committing, particularly if it contains machine-specific paths.

Common setup failures:

| Symptom | Check first |
|---|---|
| ModuleNotFoundError | Which interpreter/kernel is selected? Install using that Python via `python -m pip` |
| A file named pandas.py shadows the package | Rename your script and remove its stale cache if needed |
| Excel engine error | Is openpyxl installed in the active environment? Is the file actually XLSX? |
| Cell output is old | Restart the kernel and run all cells in order |
| File not found | Check path, filename extension, current working directory and whether the file exists |
| Import fails after upgrade | Recreate isolated environment with compatible packages, then rerun tests |
| Plot not visible | Call plt.show() and run in a notebook or configured graphical environment |

---

## 1. Data science, data and the AI pipeline

### Start with a simple example

Imagine recording ten flowers. Each flower has a petal length, petal width, sepal length, sepal width and species. These records are raw measurements. A table makes them easy to inspect. An AI system can later learn to estimate species from the four measurements.

- **Data**: recorded observations, events, text, measurements or media.
- **Information**: data interpreted in context. "Petal length is 4.8 cm" is more informative than "4.8".
- **Dataset**: organized collection of observations.
- **Data science**: asking a meaningful question, obtaining data, analyzing it with computing and statistics, testing conclusions and communicating results.
- **Data engineering**: collecting, storing, transporting and maintaining trustworthy data.
- **Data analytics**: answering questions and finding patterns in data; overlaps with data science.
- **Machine learning**: learning predictive or descriptive patterns from data.
- **AI engineering**: building dependable systems that use models, data, tools and evaluation. EDA and preprocessing are crucial parts of the workflow.

### Table vocabulary

| Attribute | Meaning | Example |
|---|---|---|
| Row / sample / record / observation | One unit at the chosen granularity | One measured flower |
| Column / variable / field | A recorded property | petal_length_cm |
| Feature (input, X) | Information available for predicting | Sepal width |
| Target (label, y) | Outcome to predict in supervised learning | Species |
| Identifier | Distinguishes a record/entity | sample_id; not automatically a feature |
| Schema | Column names, types, units and constraints | Numeric length in cm, positive |
| Granularity | What a row represents | A flower, not a species or a garden |
| Ground truth | Best available verified target | Expert-labeled species |
| Metadata | Data describing the dataset | Source, collected units, date, version |
| Missingness | Whether information is absent | Measured width not recorded |

**Do not confuse features with labels:** Our model must not be given the species as an input if its task is to predict species. A categorical label can be represented by integers even when it is not a numeric feature.

### Data lifecycle / concept map

```mermaid
flowchart TD
  A[Question and intended use] --> B[Collect authorized data and metadata]
  B --> C[Raw immutable snapshot]
  C --> D[Schema and integrity checks]
  D --> E[Record-level repairs and duplicate audit]
  E --> F[Define target, features and prediction cutoff]
  F --> G[Split by suitable units]
  G --> H[Training data exploration and decisions]
  G --> I[Validation]
  G --> J[Held-out test]
  H --> K[Fit imputers encoders scalers selectors on train]
  K --> L[Transform train]
  K --> M[Transform validation]
  K --> N[Transform test only for final evaluation]
  L --> O[Later train model]
  M --> P[Later tune on validation]
  O --> P
  P --> Q[Freeze decisions]
  Q --> R[Final evaluation]
  N --> R
  R --> S[Monitor data quality and drift]
```

For a purely descriptive report, exploring the complete dataset is fine when that is the population/snapshot you intend to describe and no independent model score is claimed. When a model evaluation is planned, reserve the holdout early; make data-dependent choices, such as which distribution suggests using a transform, using only training data (and appropriately validation). Never tune to the test set. Deterministic validity rules and known record-level errors may be applied before the split, and duplicates/group relationships must be handled to avoid overlap. Record these decisions, not just the final data.

NumPy is excellent for dense numerical values and array operations. Pandas is excellent for named columns, heterogeneous types and tabular operations. Many ML models accept a two-dimensional matrix as `X`; a DataFrame often makes preprocessing and feature names easier before conversion.

---

## 2. NumPy — arrays and dimensions

### 2.1 What is an ndarray?

A Python list can contain different objects, and `[1,2] * 2` repeats the list. A typical NumPy numerical array stores values of a common data type in a structured memory layout, supports multidimensional axes and mathematical operations. Object-dtype arrays exist but often lose the speed advantages of numerical arrays.

```python
print([1, 2] * 2)                 # [1, 2, 1, 2]
print(np.array([1, 2]) * 2)        # [2 4]

scalar = np.array(7)
vector = np.array([2, 4, 6])
matrix = np.array([[1, 2, 3], [4, 5, 6]])
tensor = np.zeros((2, 3, 4))

for name, a in [("scalar", scalar), ("vector", vector),
                ("matrix", matrix), ("tensor", tensor)]:
    print(name, "ndim=", a.ndim, "shape=", a.shape,
          "size=", a.size, "dtype=", a.dtype)
```

| Concept | Meaning | Example |
|---|---|---|
| ndim | Number of axes | Matrix has 2 |
| shape | Length of each axis | (2, 3) |
| size | Total number of elements | 6 |
| dtype | Stored type of each element | int64, float32, bool |
| itemsize | Bytes per element | float64 = 8 |
| nbytes | Bytes in array elements (not total Python overhead) | 6 float64 values = 48 bytes |

A scalar ndarray has `ndim=0` and `shape=()`. A 1-D vector of three numbers has `shape=(3,)`, not `(1,3)`. A 2-D matrix with one row has `shape=(1,3)`. In image applications, a batch can have `(N,H,W,C)` or `(N,C,H,W)` depending on framework; do not assume axis order. Tensors are general multi-axis arrays in this introductory sense.

### 2.2 Array construction and dtypes

```python
print(np.zeros((2, 3), dtype=np.float32))
print(np.ones((2, 2)))
print(np.full((2, 2), 7))
print(np.eye(3))
print(np.arange(0, 10, 2))        # [0 2 4 6 8]
print(np.linspace(0, 1, 5))       # [0.   0.25 0.5  0.75 1.  ]
rng = np.random.default_rng(42)
print(rng.integers(1, 7, size=(2, 3)))  # high excluded
numbers = np.array([1, 2, 3], dtype=np.float64)
print(numbers.dtype, numbers.itemsize, numbers.nbytes)
print(numbers.astype(np.int32))
```

- `arange(start, stop, step)` generates a grid with an exclusive stop in normal integer use. With floats, rounding can create surprises; prefer `linspace` when specifying count/endpoints.
- `linspace(start, stop, num)` returns the number of equally spaced points you requested, including the endpoint by default.
- `empty` allocates without initializing values; do not interpret those values before assignment.
- Floating point is approximate; use `np.isclose` / `np.allclose` for numerical assertions.
- Integer casting truncates fractions and fixed-width arithmetic can overflow. Do not cast unknown/missing floats to integer without a policy.
- A fixed seed makes experiments reproducible within compatible RNG implementations, not truly random across repeated runs; never use an ordinary modeling RNG as a cryptographic secret generator.

### 2.3 Axes and reductions

```python
scores = np.array([[70, 80, 90], [60, 75, 85]])
print(scores.shape)
print(scores.sum())              # 460, all entries
print(scores.sum(axis=0))        # [130 155 175], across rows
print(scores.sum(axis=1))        # [240 220], across columns
print(scores.mean(axis=0))       # [65.  77.5 87.5]
print(scores.mean(axis=1, keepdims=True).shape)  # (2, 1)
```

For a 2-D table, reducing axis 0 collapses rows, so you get one result per column; reducing axis 1 collapses columns, giving one per row. The axis denotes the dimension being reduced, not the dimension whose label you want. In a 3-D array, draw the shape and identify the axis explicitly. `keepdims=True` preserves reduced axes as length 1, useful for broadcasting.

---

## 3. NumPy — indexing, slicing and filtering

Indexing selects data by position. In a 2-D array, use `array[row, column]`. Positions begin at 0; negative positions count from the end. Slice notation is `start:stop:step` with the stop excluded.

```python
a = np.arange(1, 13).reshape(3, 4)
print(a)
# [[ 1  2  3  4]
#  [ 5  6  7  8]
#  [ 9 10 11 12]]
print(a[0, 2])       # 3
print(a[-1, -1])     # 12
print(a[1])          # [5 6 7 8]
print(a[:, 1])       # [2 6 10]
print(a[0:2, 1:3])   # [[2 3], [6 7]]
print(a[:, ::2])     # columns 0 and 2
print(a[::-1, :])    # reverse row order
print(a[1:2, :].shape, a[1, :].shape)  # (1,4), (4,)
```

### Advanced indexing and boolean masks

```python
print(a[[0, 2]])                   # selected rows; advanced indexing
print(a[[0, 2], [1, 3]])           # paired coordinates: [2 12]
print(a[np.ix_([0, 2], [1, 3])])   # Cartesian submatrix
print(a > 7)                       # bool matrix
print(a[a > 7])                    # flattened selected values
print(a[(a >= 4) & (a <= 8)])       # inclusive numeric range
print(a[a[:, 0] >= 5])             # rows where first column >= 5
```

Use parentheses around vector comparisons with `&` (AND), `|` (OR), `~` (NOT). Python's scalar `and` and `or` do not express elementwise truth for a multi-element array. A boolean mask must match the selected axis shape.

### Copies versus views

```python
orig = np.array([10, 20, 30, 40])
view = orig[1:3]          # basic slicing often returns a view
view[0] = 99
print(orig)               # [10 99 30 40]
isolated = orig[1:3].copy()
isolated[0] = 123
print(orig)               # unchanged by copy assignment
fancy = orig[[0, 2]]      # advanced indexing returns a copy
fancy[0] = -1
print(orig)
print(np.shares_memory(orig, view))
```

Basic slicing shares the underlying data in this example. Views are useful but changing them may silently change the source. Advanced/fancy indexing returns a copy when reading, although assignment directly through an advanced index updates the original. `copy()` is the explicit choice when independence matters. `reshape` may share memory or copy depending on layout. Always reason about side effects, particularly if a raw array must remain untouched.

---

## 4. NumPy — broadcasting

Broadcasting performs elementwise operations on arrays whose shapes are compatible, without typing a loop for each value. Think of a row of three adjustment factors being applied to every row of a matrix.

### Rules

Compare shapes from the **rightmost** dimension. A pair is compatible if the sizes are equal or at least one is 1. Missing leading axes are treated as 1. If a pair is incompatible, broadcasting fails. The resulting axis size is the shared or expanded size (including the special case of length zero). Broadcasting can operate efficiently without materializing every repeated input, but the result may still be large.

| First shape | Second shape | Result |
|---|---|---|
| (3, 4) | () | (3, 4) |
| (3, 4) | (4,) | (3, 4) |
| (3, 4) | (3, 1) | (3, 4) |
| (3, 1) | (1, 4) | (3, 4) |
| (2, 3, 4) | (3, 4) | (2, 3, 4) |
| (3, 4) | (3,) | Incompatible (4 vs 3) |
| (2, 3) | (2, 2) | Incompatible |

```python
X = np.array([[10, 20, 30], [40, 50, 60]])
print(X + 5)
print(X + np.array([1, 2, 3]))
row_offsets = np.array([100, 200]).reshape(-1, 1)
print(X + row_offsets)
print(X - X.mean(axis=0))  # subtract column means
```

Manual trace: row one `[10,20,30]+[1,2,3]=[11,22,33]`; row two becomes `[41,52,63]`. With row offsets, shape (2,1) expands the singleton column; row one receives 100 in each position, row two receives 200. Column means are `[25,35,45]`, so centering yields rows `[-15,-15,-15]` and `[15,15,15]`.

```python
col = np.array([1, 2, 3])[:, None]    # (3,1)
row = np.array([10, 20, 30, 40])[None, :]  # (1,4)
print(col + row)                     # (3,4) outer sum
try:
    np.ones((3, 4)) + np.ones(3)
except ValueError as error:
    print("Expected incompatible shapes:", error)
```

**AI use:** per-feature normalization, applying bias vectors in neural networks, batch operations. A batch of 32 embedding vectors with 768 features can add a bias of shape (768,) to every embedding. Be careful: broadcasting (N,1) against (N,) produces (N,N), often an accidental loss calculation! Compare `y_true.shape` and `y_pred.shape` before arithmetic.

---

## 5. NumPy — vectorization

Vectorization means expressing work as whole-array operations rather than explicit Python loops over individual elements. Many NumPy functions delegate inner loops to compiled routines; efficiency depends on dtype, memory layout, size and operation.

```python
values = [1, 2, 3, 4, 5]
loop_result = [v * v + 2*v for v in values]
v = np.array(values)
vec_result = v**2 + 2*v
print(loop_result, vec_result)
assert np.array_equal(loop_result, vec_result)
```

### Conditional vectorization

```python
amount = np.array([100, 200, 300, 400])
discount = np.where(amount >= 300, amount * 0.9, amount)
print(discount)  # [100. 200. 270. 360.]
print(np.clip(amount, 150, 350))
```

`where(condition, a, b)` selects elementwise between two arrays or scalars. Both argument expressions are normally evaluated before the call, so it is not a lazy branch (division by zero in a branch can still warn). `clip` caps values to a lower/upper bound; never clip real measurements just because it is easy.

### Ufuncs, performance and memory

Universal functions include `np.add`, `np.multiply`, `np.sqrt`, `np.exp`, `np.log` and comparisons. They operate elementwise, respect broadcasting, and can often use an output buffer. `np.vectorize` is chiefly a convenience wrapper around Python functions, not an automatic compiled acceleration.

```python
from time import perf_counter

v = np.arange(100_000, dtype=np.float64)
t0 = perf_counter()
py_result = [x*x + 2*x for x in v]
t1 = perf_counter()
np_result = v*v + 2*v
t2 = perf_counter()
assert np.allclose(py_result, np_result)
print("Loop seconds:", round(t1-t0, 5))
print("Array seconds:", round(t2-t1, 5))
```

Times vary by system; benchmark repeatedly under comparable conditions and do not infer performance from a single tiny example. Large temporary arrays can exhaust RAM even with vectorized code. Use appropriately sized batches, dtypes and profiling when necessary. Readability and correctness come first.

---

## 6. NumPy — reshaping and axis transformations

Reshaping changes how elements are organized into axes, not the element count. For ordinary row-major `reshape`, the sequence of elements stays in row-first order unless another order is requested. A transpose changes axis order, not just the shape.

```python
v = np.arange(1, 13)
print(v.reshape(3, 4))
print(v.reshape(2, 2, 3))
print(v.reshape(-1, 3))      # infer 4 rows
m = v.reshape(3, 4)
print(m.T)                  # (4,3)
print(m.reshape(4, 3))       # different from m.T
print(m.ravel())             # flattened; view when possible
print(m.flatten())           # flattened copy
print(v[:, None].shape)     # (12,1)
print(v[None, :].shape)     # (1,12)
print(np.squeeze(np.ones((1, 3, 1))).shape)  # (3,)
```

- Exactly one `-1` dimension can be inferred; its size must be compatible.
- `expand_dims(a, axis)` inserts a singleton dimension.
- `squeeze(a, axis)` removes a specified length-one axis; indiscriminate squeeze may remove an important batch axis.
- `transpose(a, axes)` reorders axes in higher dimensions.
- `ravel` returns a flattened view if possible; `flatten` always copies.
- `resize` is not the same as reshape. Changing size can repeat or fill data depending on the API; don't use it to disguise a length mismatch.

```python
x1 = np.array([[1, 2], [3, 4]])
x2 = np.array([[5, 6], [7, 8]])
print(np.concatenate([x1, x2], axis=0).shape) # (4,2)
print(np.concatenate([x1, x2], axis=1).shape) # (2,4)
print(np.stack([x1, x2], axis=0).shape)       # (2,2,2), new axis
print(np.split(np.arange(6), 3))            # 3 equal parts
```

`concatenate` joins along an existing axis; other dimensions must match. `stack` adds a new axis and requires equal shapes. ML models commonly expect `X.shape=(n_samples,n_features)` and `y.shape=(n_samples,)`. For a single feature use `feature.reshape(-1,1)`; for a single example with many features use `example.reshape(1,-1)`. These are not interchangeable.

---

## 7. NumPy — numerical operations

### Arithmetic, linear algebra and reductions

```python
p = np.array([1., 2., 3.])
q = np.array([4., 5., 6.])
print(p + q, p - q, p * q, p / q)
print(np.dot(p, q))   # 32
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A * B)         # elementwise
print(A @ B)         # matrix multiplication [[19 22], [43 50]]
print(np.linalg.norm(p))
print(np.sqrt(p), np.log(p), np.exp(p))
print(np.mean(p), np.median(p), np.var(p), np.std(p))
print(np.var(p, ddof=1), np.std(p, ddof=1))
print(np.min(q), np.max(q), np.argmax(q), np.argmin(q))
print(np.percentile(q, [25, 50, 75]))
```

Standard deviation measures typical spread relative to the mean. NumPy uses `ddof=0` by default for variance/SD (population convention); `ddof=1` divides by n−1 for sample variance, making sample variance unbiased under standard IID assumptions. The sample SD itself is not generally unbiased. Pandas SD defaults to `ddof=1`. Always state the convention.

```python
messy = np.array([2., np.nan, 4., np.inf, -np.inf])
print(np.isnan(messy))
print(np.isfinite(messy))
finite = messy[np.isfinite(messy)]
print(finite.mean())
print(np.nanmean([2., np.nan, 4.]))  # 3; ignores NaN, not infinity
print(np.isclose(0.1 + 0.2, 0.3))
```

- NaN is not equal to itself. Use `isnan` or Pandas `isna`, never `x == np.nan`.
- Infinity is not generally treated as a missing value by Pandas; decide whether it is valid and convert invalid values explicitly.
- `log(0)` and log of negative real numbers are not ordinary finite real outputs. For nonnegative counts, `np.log1p(x)` computes log(1+x), including x=0.
- Watch overflow, invalid divisions, units and near-zero denominators. `np.divide` supports `where` and a preinitialized `out` array when zero denominators are possible.
- Inverses are often unnecessary for solving systems; `np.linalg.solve(A,b)` is preferable when solving an appropriate nonsingular linear system.

```python
n = np.array([10., 20., 30.])
d = np.array([2., 0., 5.])
ratio = np.full(n.shape, np.nan)
np.divide(n, d, where=d != 0, out=ratio)
print(ratio)  # [5. nan 6.]
```

### NumPy revision checkpoint

Explain why axis=0 yields a column mean, why (3,1) + (4,) yields (3,4), why a slice may mutate its source, and why array multiplication differs from matrix multiplication. Create a 4×3 table and compute its column standard deviations, retaining dimensions for future broadcasting.

---

## 8. Pandas — Series and DataFrames

### 8.1 Series: a labeled one-dimensional array

```python
s = pd.Series([85, 72, 91], index=["Asha", "Ravi", "Neha"], name="score")
print(s)
print(s.index, s.dtype, s.shape, s.name)
print(s.loc["Ravi"])   # label
print(s.iloc[1])       # position
print(s.mean())
```

A Series has a value array and an index, sometimes a name. Unlike a Python dictionary, its index can contain duplicate labels; uniqueness matters when you expect one result. Pandas aligns data by labels in many operations, not by position.

```python
x = pd.Series([10, 20], index=["A", "B"])
y = pd.Series([1, 2], index=["B", "C"])
print(x + y)  # A NaN, B 21.0, C NaN
print(x.add(y, fill_value=0))
```

Do not use automatic fill with zero unless zero has the intended meaning. If both sides are missing, the filled addition still remains missing.

### 8.2 DataFrame: a labeled table

A DataFrame contains named columns and row labels. Columns can have different types. A two-dimensional numeric NumPy array is typically homogeneous; a DataFrame may hold text, dates, nullable integers, Booleans and floats. Think of a spreadsheet with a programmable schema.

```python
students = pd.DataFrame({
    "student_id": [101, 102, 103, 104, 105],
    "name": ["Asha", "Ravi", "Neha", "Ali", "Mira"],
    "city": ["Lucknow", "Delhi", "Lucknow", "Delhi", "Pune"],
    "hours": [4, 2, 5, 3, 4],
    "score": [82, 70, 95, 76, 88]
})
print(students)
print(students.shape, students.ndim)
print(students.columns.tolist())
print(students.dtypes)
print(students.head(3))
print(students.tail(2))
students.info()
print(students.describe(include="all"))
print(students.memory_usage(deep=True))
```

- `head(n)` previews, `tail(n)` inspects last rows.
- `info()` prints column types, counts of nonmissing values and memory information; it returns None.
- `describe()` summarizes numeric columns; `include="all"` includes categorical/text columns too, with NaN for inapplicable statistics. For numeric columns it usually includes count, mean, sample SD, min, quartiles and max.
- `shape`: row count and column count. `size`: total cells including missing ones.
- `dtypes` shows storage types, which are not the same as semantic meaning: numeric ZIP codes are identifiers, not quantities.
- `df["score"]` returns a Series; `df[["score"]]` returns a DataFrame with one column.

### 8.3 Selection, assignment and column transformations

```python
print(students["score"])
print(students[["name", "score"]])
print(students.loc[0:2, ["name", "score"]])  # label slice inclusive endpoints
print(students.iloc[0:2, [1, 4]])          # position slice stop exclusive

table = students.copy()
table["passed"] = table["score"] >= 75
table["score_per_hour"] = table["score"] / table["hours"]
table.loc[table["city"] == "Pune", "city"] = "Pune City"
print(table)
print(table.rename(columns={"score": "exam_score"}).head())
print(table.drop(columns=["score_per_hour"]).head())
```

Use `loc[row_selector, column_selector]` to modify selected cells in one operation. Avoid chained assignments like `df[mask]["score"] = 0`, which may modify a temporary object instead of your DataFrame (behavior/warnings depend on Pandas version and copy-on-write settings). Use an explicit copy when keeping a separate table and reassign the result of transformations rather than relying on `inplace=True`.

### 8.4 Data types and dates

```python
types_demo = pd.DataFrame({
    "age": ["22", "bad", "30"],
    "joined": ["2026-12-01", "2026-12-02", "invalid"],
    "category": ["A", "B", "A"]
})
types_demo["age"] = pd.to_numeric(types_demo["age"], errors="coerce").astype("Int64")
types_demo["joined"] = pd.to_datetime(types_demo["joined"], format="%Y-%m-%d", errors="coerce")
types_demo["category"] = types_demo["category"].astype("category")
print(types_demo)
print(types_demo.dtypes)
print(types_demo["joined"].dt.month)
```

`Int64` with capital I is Pandas' nullable integer type. `int64` normally cannot store missing values. `errors="coerce"` turns unparseable values into missing ones; count and investigate them, never silently hide errors. When ingesting timestamps, specify format and timezone based on the source; ambiguous dates like 03/04/2027 cannot be resolved reliably without context. Convert mixed timezone dates carefully. Categorical dtype can save memory for low-cardinality labels but does not create ML-ready one-hot features.

---

## 9. Pandas — reading and writing CSV, JSON and Excel

### Formats and trade-offs

| Format | Structure | Strength | Common pitfalls |
|---|---|---|---|
| CSV | Delimited text, usually comma | Human-readable, widely supported | No inherent schema; commas/quotes, encoding, leading zero loss |
| JSON | Objects, arrays, nested structures | APIs, flexible hierarchy | Nested records, inconsistent keys/types, orientation |
| XLSX | Workbook with sheets and cells | Business/user-friendly | Merged cells, multiple headings, formulas, mixed types |
| Parquet (preview) | Typed binary columnar file | Efficient analytical storage | Needs compatible engine such as pyarrow; less human-readable |

### Reproducible offline file experiment

This code writes only to a dedicated `day04_demo_files` folder in your current working directory; it does not require downloading any files.

```python
from pathlib import Path
demo_dir = Path("day04_demo_files")
demo_dir.mkdir(exist_ok=True)

file_table = pd.DataFrame({
    "code": ["001", "002", "003"],
    "price": [120.0, 250.5, np.nan],
    "category": ["book", "pen", "book"]
})
file_table.to_csv(demo_dir / "products.csv", index=False)
file_table.to_json(demo_dir / "products.json", orient="records", indent=2)
file_table.to_excel(demo_dir / "products.xlsx", index=False, sheet_name="Products")

csv_data = pd.read_csv(demo_dir / "products.csv", dtype={"code": "string"})
json_data = pd.read_json(demo_dir / "products.json", orient="records", dtype={"code": "string"})
excel_data = pd.read_excel(demo_dir / "products.xlsx", sheet_name="Products",
                           dtype={"code": "string"}, engine="openpyxl")
print(csv_data)
print(json_data)
print(excel_data)
assert csv_data["code"].tolist() == ["001", "002", "003"]
assert json_data["code"].tolist() == ["001", "002", "003"]
assert excel_data["code"].tolist() == ["001", "002", "003"]
```

Why `index=False`? The default RangeIndex in this example is bookkeeping, not user data. Persist it explicitly only if it has meaning. CSV/JSON/Excel may not round-trip all dtypes, exact floats, category metadata or timezone info; validate schema after loading. Excel formula results may depend on cached values saved by the spreadsheet app; Pandas is not a formula recalculation engine.

### Important read options

| Option | Use |
|---|---|
| `sep=";"` / `delimiter="\t"` | Semicolon or tab-separated file |
| `encoding="utf-8"` | UTF-8 text, select encoding based on source |
| `header=0`, `names=[...]` | Header row or explicitly provided names |
| `dtype={"id":"string"}` | Preserve identifiers/leading zeros |
| `na_values=["MISSING","?"]` | Domain-specific missing markers |
| `keep_default_na=False` | Control default NA tokens; legitimate code "NA" might mean something |
| `usecols=[...]` | Load only wanted columns |
| `nrows=100` | Inspect a small sample |
| `parse_dates=["date"]` | Parse timestamps with source-aware checks |
| `chunksize=10000` | Iterate CSV in manageable batches |
| `sheet_name="Sheet1"` | Select Excel sheet; None returns a mapping of sheets |
| `skiprows=...` | Skip known metadata lines, not arbitrary data |

Never use a bad-row skip setting simply to suppress a parser error without counting and investigating what was lost. When dealing with money, check decimal mark, thousands separator, currency and precision rather than assuming one format. Scientific measurements also need unit checks.

```python
from io import StringIO
raw_text = """id;amount;note
001;120;ok
002;?;missing
003;250;NA
"""
parsed = pd.read_csv(StringIO(raw_text), sep=";", dtype={"id": "string"},
                     na_values=["?"], keep_default_na=False)
print(parsed)
print(parsed.isna().sum())
```

### JSON records and nested data

```python
records = [
    {"id": "001", "person": {"city": "Lucknow", "age": 20}},
    {"id": "002", "person": {"city": "Pune", "age": 22}}
]
print(pd.json_normalize(records))
```

A nested object needs a deliberate flattening strategy. A nested list may need `explode` or `json_normalize(record_path=..., meta=...)` and can change the granularity by multiplying rows. JSON Lines (one object per line) can be loaded with `lines=True`. Do not confuse a JSON string with a path; use `StringIO` for in-memory JSON text. Observe file licensing and avoid publishing private datasets.

---

## 10. Pandas — filtering and sorting

Filtering chooses rows meeting a condition. Sorting arranges rows in order without necessarily filtering them. Selecting a subset can change your analytic population, so document the predicate and record count.

```python
mask = (students["city"] == "Lucknow") & (students["score"] >= 80)
print(students.loc[mask, ["name", "score"]])
print(students.loc[students["city"].isin(["Pune", "Delhi"])])
print(students[students["score"].between(75, 90)])
print(students[students["name"].str.contains("a", case=False, na=False)])
print(students.sort_values("score", ascending=False))
print(students.sort_values(["city", "score"], ascending=[True, False]))
print(students.nlargest(2, "score"))
print(students.sort_index())
```

Use `~mask` for negation. Missing values in Boolean and string conditions require attention; for example, `str.contains(..., na=False)` deliberately excludes missing strings. `between` includes endpoints by default. Sorting `na_position="first"` changes where missing values appear. Stable sorting preserves tie order where appropriate; explicitly add a tie-breaker when deterministic ranking matters. `reset_index(drop=True)` rebuilds row labels; it does not remove duplicate records.

```python
filtered = students.query("hours >= 4 and score >= 80")
print(filtered)
print("Rows before/after:", len(students), len(filtered))
```

`query` is convenient for trusted expressions; do not pass arbitrary untrusted text into expression evaluation. Column names containing spaces need suitable quoting or renaming. Explicit Boolean masks are often easiest for beginners.

---

## 11. Pandas — grouping and aggregation

Grouping answers questions such as "What is the average score in each city?" The split–apply–combine model means divide observations into groups, apply a computation independently, then combine the results.

```python
print(students.groupby("city")["score"].mean())
summary = students.groupby("city", as_index=False).agg(
    students=("student_id", "size"),
    avg_score=("score", "mean"),
    min_score=("score", "min"),
    max_score=("score", "max"),
    total_hours=("hours", "sum")
)
print(summary)
```

Manually: Lucknow contains scores 82 and 95; average is (82+95)/2 = 88.5. Delhi has (70+76)/2 = 73. Pune has 88. These are sample summaries, not proof of city-level causality or general differences.

### Count vs size vs nunique

```python
g = pd.DataFrame({"group": ["A","A","B","B",None], "value": [10,np.nan,20,20,5]})
print(g.groupby("group", dropna=False).agg(
    rows=("value","size"),
    observed=("value","count"),
    distinct=("value","nunique"),
    total=("value","sum"),
    average=("value","mean")
))
print(g["group"].value_counts(dropna=False))
```

- `size` counts all group rows, `count` counts nonmissing values in that column, `nunique` counts distinct observed values by default.
- `groupby` excludes missing keys by default; `dropna=False` makes the missing-key group visible.
- For categorical group keys, choose the `observed` option deliberately if unobserved categories matter; defaults vary with versions.
- Means of group means without weighting are not necessarily the overall mean. A mean of 2 observations and a mean of 100 observations have different weight.
- Default sums can report 0 for all-missing values; `sum(min_count=1)` preserves unknown totals.

### Aggregate vs transform vs filter; pivot table

```python
with_avg = students.copy()
with_avg["city_avg"] = with_avg.groupby("city")["score"].transform("mean")
with_avg["difference"] = with_avg["score"] - with_avg["city_avg"]
print(with_avg[["name","city","score","city_avg","difference"]])
print(students.groupby("city").filter(lambda grp: len(grp) >= 2))
print(pd.pivot_table(students, index="city", values=["hours", "score"], aggfunc="mean"))
```

Aggregation usually reduces each group to one row or a few statistics. Transform produces values aligned to the original rows. Filter keeps or removes whole groups. Pivot tables describe one or more group dimensions; `crosstab` counts combinations. In ML, calculating a target-related group average before the split can leak labels; use group summaries for EDA or properly fitted features only. A group mean from future events is particularly dangerous.

---

## 12. Pandas — merge, join and concatenate

A merge combines tables using matching keys. Imagine an order table and a product lookup table. The product name does not need to be stored repeatedly in each order.

```python
orders = pd.DataFrame({"order_id":[1,2,3,4], "product_id":[10,20,20,99], "qty":[2,1,3,1]})
products = pd.DataFrame({"product_id":[10,20,30], "product":["Notebook","Pen","Bag"]})
for method in ["inner", "left", "right", "outer"]:
    result = orders.merge(products, on="product_id", how=method,
                          validate="many_to_one", indicator=True)
    print(method, len(result))
    print(result)
```

| Join | Included records | In example |
|---|---|---|
| Inner | Keys found on both sides | 3 rows; orders 1,2,3 |
| Left | Every left record, plus matches | 4 rows; order 4 has missing product |
| Right | Every right key, plus matches | 4 rows; product 30 has no order |
| Outer | Union of keys, missing if unmatched | 5 rows |
| Cross | Every combination, no matching key | 4×3 = 12 rows |

The `indicator=True` column reports left_only, right_only or both. Use it for an integrity audit. A join is not intrinsically a cleaning step; joining on the wrong key creates convincing but false data.

```python
catalog = products.set_index("product_id")
print(orders.join(catalog, on="product_id", how="left", validate="many_to_one"))
week1 = pd.DataFrame({"day":["Mon","Tue"],"sales":[5,7]})
week2 = pd.DataFrame({"day":["Wed"],"sales":[8]})
print(pd.concat([week1, week2], ignore_index=True))
```

- `merge` joins on columns or indices. `join` is a useful index-oriented convenience. `concat(axis=0)` appends rows and aligns column names; `concat(axis=1)` aligns row labels to add columns. It is not a substitute for a key-based merge.
- Use `left_on/right_on` if column names differ, multiple names in a list for a composite key, and suffixes to disambiguate shared non-key names.
- Check cardinality: one-to-one, many-to-one, one-to-many, many-to-many. Validate expected relationships with `validate`. Many-to-many produces a Cartesian product within each matching key, which can multiply counts and cause memory pressure.
- Pandas can match null keys to null keys, unlike ordinary SQL null-equality joins. Audit missing keys separately rather than treating them as known identifiers.
- Mismatched units, leading zeros, whitespace and inconsistent types can break matches. Fix key semantics first.
- For event prediction, joining a feature table that contains post-outcome events can leak future information. Join using records valid as of the prediction timestamp.

```python
bad_catalog = pd.concat([products, products.iloc[[0]]], ignore_index=True)
try:
    orders.merge(bad_catalog, on="product_id", validate="many_to_one")
except pd.errors.MergeError as error:
    print("Expected cardinality failure:", error)
```

---

## 13. Pandas — missing values

Missing values represent unavailable, unrecorded, invalid, suppressed or not-applicable information. Missing is not automatically zero, and not always an error.

### Types and detection

```python
missing = pd.DataFrame({
    "age": [20, np.nan, 22, 24, np.nan],
    "city": ["Lucknow", None, "Delhi", "", "Pune"],
    "income": [100., 120., np.inf, np.nan, 200.]
})
print(missing.isna())
print(missing.isna().sum())
print(missing.isna().mean().mul(100))
print(missing.notna().sum())
missing["city"] = missing["city"].replace(r"^\s*$", pd.NA, regex=True)
missing["income"] = missing["income"].replace([np.inf, -np.inf], np.nan)
print(missing.isna().sum())
```

`np.nan` is a floating-point missing marker; `pd.NA` supports nullable Pandas types; `NaT` marks missing dates/times; `None` is a Python object commonly interpreted as missing. Empty strings and sentinels (`-999`, `"?"`, etc.) are not universally missing. A blank field may mean Not Applicable rather than Unknown. Map only values justified by the data dictionary.

### Why data are missing

| Mechanism | Intuition | Example |
|---|---|---|
| MCAR (missing completely at random) | Missingness independent of observed and missing values | Truly random equipment failures |
| MAR (missing at random, conditional on observed variables) | Explained by observed information | A survey field missing more often in one observed age group |
| MNAR (missing not at random) | Depends on the unobserved value even after conditioning | High incomes preferentially not disclosed |

These are assumptions about the data-generating process, not labels that can always be identified from the dataset alone. Check missingness patterns and domain knowledge. Imputation cannot guarantee recovery of unrecorded truth, especially under MNAR. Missingness indicators may help a model if available at prediction time and appropriately governed.

### Strategies and trade-offs

| Strategy | Useful when | Risks |
|---|---|---|
| Correct source/recollect | Error can be verified | Cost, permissions |
| Drop rows | Few, well-understood unusable records | Bias, reduced sample size |
| Drop columns | Too little usable/needed information | Loss of important features |
| Fill constant | "not applicable" or known default has meaning | False value if default invented |
| Mean | Simple numeric baseline with fairly symmetric data | Outliers, reduced variance |
| Median | Robust baseline for skew/outliers | Can distort relationships |
| Mode / Unknown | Categorical missingness | High-frequency bias; unknown isn't always a real category |
| Model-based / multiple imputation | More complex relationships, inference needs | Assumptions, leakage, uncertainty and compute |
| Leave missing | Supporting estimator, meaningful absence | Many algorithms reject NaNs |
| Forward/back fill, interpolation | Appropriate ordered series under known assumptions | Future leakage, interpolation across gaps or groups |

```python
print(missing.dropna())                  # any NA across selected columns
print(missing.dropna(subset=["age"]))    # age required only
filled = missing.copy()
filled["age"] = filled["age"].fillna(filled["age"].median())
filled["city"] = filled["city"].fillna("Unknown")
filled["income"] = filled["income"].fillna(filled["income"].median())
print(filled)
```

These median calculations are a small descriptive example, not the correct order for model evaluation. Split first, fit medians on training features only (Section 23). A column that is entirely missing has undefined median/mode, so handle it explicitly. If the supervised target is missing, do not invent a label; quarantine unlabeled rows from supervised training or use a separately justified unlabeled-learning method.

### Ordered data

```python
ts = pd.Series([10., np.nan, 14., np.nan], index=pd.date_range("2027-01-01", periods=4))
print(ts.ffill())  # earlier observed value forward
print(ts.bfill())  # later observation backward (may leak future)
print(ts.interpolate(method="time", limit_area="inside"))
```

Forward fill should be done within each entity and in time order, with limits based on domain knowledge. Backfill or two-sided interpolation sees future observations and often cannot be used in live forecasting. It may be legitimate for retrospective descriptive analysis if documented. Preserve the original data and record the number filled.

---

## 14. Pandas — duplicate data

A duplicate can mean an exact repeated row, duplicate identifier, repeated event, or two different records describing the same entity. Identical measured values do not necessarily mean the same flower/person: separate samples may coincidentally match.

```python
dupes = pd.DataFrame({
    "id": [1, 2, 2, 3, 3, 4],
    "score": [80, 90, 90, 75, 78, 80],
    "time": [1, 1, 1, 1, 2, 1]
})
print(dupes.duplicated())                # exact row, later occurrences
print(dupes[dupes.duplicated(keep=False)]) # all members of exact dup groups
print(dupes.duplicated(subset=["id"], keep=False))
print(dupes.drop_duplicates())
latest = dupes.sort_values("time").drop_duplicates(subset=["id"], keep="last")
print(latest)
```

Exact row duplicate and key duplicate counts differ. Rows 3 and 4 in zero-based indexing share id 3 but have different measurements/time: latest-event logic may be legitimate only if the desired granularity is one current record per id. In a transaction dataset those might be separate legitimate events. Validate expected uniqueness, identify conflicting fields, preserve provenance and never choose "first" blindly.

```python
conflicts = dupes.groupby("id")["score"].nunique()
print(conflicts[conflicts > 1])
assert latest["id"].is_unique
```

Entity overlap across train/test can create leakage even if rows aren't exactly identical. Split by patient, customer, user, device or group where needed. In the Iris lab the added repeated records deliberately reuse sample IDs; they are removed by known record identity. Identical measurement vectors from the original dataset are not automatically deleted. For model splitting we group identical vectors to make overlap less likely and report the resulting class distribution.

---

## 15. Structured vs unstructured data

| Form | Definition | Examples | Typical preprocessing |
|---|---|---|---|
| Structured | Explicit fields and schema suitable for tables | Sales, measurements, transactions | Types, missingness, joins, scaling, encoding |
| Semi-structured | Keys/tags or nested structure, flexible schema | JSON, XML, logs | Parse, validate fields, normalize nested records |
| Unstructured | No predefined tabular structure for content | Free text, photos, video, audio | Extract relevant text/frames/features, tokenize, resize, embeddings |

A photograph is unstructured at the business-record level but can be represented as an array of pixel values, with metadata. Text is not a numerical feature by itself; later techniques represent it through tokens, counts or embeddings. Missing unstructured input (blank document, corrupted image) needs its own validity rules. Multimodal data pairs several forms, such as image, text and structured metadata. Ensure paired samples remain aligned and are split by source/entity when appropriate (near-duplicate documents or photos could otherwise leak). Do not assume "unstructured" means low quality or unusable.

### Variable types inside tables

| Type | Example | Meaning / operation |
|---|---|---|
| Continuous numeric | Length in cm, temperature | Meaningful magnitudes; mean/SD often useful |
| Discrete numeric | Number of visits | Count with meaningful arithmetic |
| Nominal categorical | Color, city, species | Categories have no inherent order |
| Ordinal categorical | Low, medium, high | Ordered but gaps may not be equal |
| Boolean/binary | True/False | Indicator |
| Temporal | Timestamp, duration | Order, seasonality, intervals |
| Identifier | Customer ID, ZIP/postal code | Identity, not quantity |
| Text | Customer comment | Needs text processing, not arbitrary integer code |

A variable can be stored as a number but semantically categorical. In the Iris dataset the numeric target code 0/1/2 means species; species 2 is not "twice" species 1. Distinguish continuous measurements from class codes before selecting descriptive statistics or transformations.

---

## 16. Exploratory Data Analysis (EDA)

EDA is the process of inspecting data, finding patterns and anomalies, and generating questions before drawing strong conclusions or fitting models. It is iterative; a chart may reveal a parsing problem, which requires re-cleaning and a new chart.

### Start with questions

1. What is one row? Where did the data come from, and what does one column mean?
2. What outcome (if any) should we estimate and what features are available at prediction time?
3. Are schema, row counts, types, ranges, labels and units consistent?
4. How many values are missing, invalid, duplicated or conflicting? What might explain them?
5. How are numeric values distributed? Is there skew, multimodality, saturation or unusual heaping?
6. How are categorical classes distributed? Are rare groups underrepresented?
7. Which features co-vary? Do patterns differ across classes or subgroups?
8. Which observations are surprising? Can source information explain them?
9. Is the sample representative of the intended population? What data are absent?
10. Which decisions should be carried into preprocessing, and what uncertainties remain?

### Three levels

- **Univariate**: examine one variable at a time. Histogram, summary statistics, category counts, box plot.
- **Bivariate**: examine two variables or feature versus label. Scatter plot, grouped box plot, cross-tabulation, correlation.
- **Multivariate**: examine several variables together. Correlation matrix, pair plot, grouped scatter plot, interactions. More variables do not necessarily mean stronger evidence.

```python
eda_demo = students.copy()
print(eda_demo.shape)
print(eda_demo.describe())
print(eda_demo.isna().sum())
print(eda_demo["city"].value_counts(normalize=True))
print(pd.crosstab(eda_demo["city"], eda_demo["score"] >= 80))
print(eda_demo[["hours","score"]].corr())
```

| Technique | Answers | Does NOT prove |
|---|---|---|
| Histogram | Distribution shape, bins, possible gaps | Causal mechanism |
| Class count | Balance in this sample | Balance in target population |
| Group mean | Typical value by group | Group membership caused outcome |
| Scatter | Pattern, clusters, nonlinearity | Direction of causation |
| Correlation | Linear co-movement (Pearson) | Causation, or all relationships |
| Box plot | Spread, median, unusual tails | Every point outside whiskers is wrong |

EDA and statistical testing are related but distinct. Exploratory scanning may generate a hypothesis; confirm it on independent data or through a pre-specified analysis that accounts for multiple comparisons. Do not run many tests and report only the most favorable result as definitive. Small sample correlations can be unstable. Simpson's paradox can reverse pooled relationships after stratifying by a confounder. Collect context and write limits.

### How to write an observation

Poor: "The chart is good." Better: "In the training sample, larger petal lengths tend to accompany larger petal widths; setosa occupies a distinct low-measurement cluster, while the two other species overlap. The two petal features may be redundant, but removing either needs validation rather than a chart alone." A good observation states the scope, quantities or visible pattern, possible implication and a limitation.

For descriptive data quality analysis, the notebook shows raw source dimensions/issues. For model-related EDA, it restricts class-feature charts and learned statistics to training rows. The holdout remains out of feature decisions.

---

## 17. Outlier detection

An outlier is an observation unusual relative to a distribution, model, group or domain. It is a flag for investigation, not automatically an error. A 20 cm petal might be suspicious in Iris; a valid extreme measurement in another dataset could be valuable. A valid minority group may be unfairly removed by a simplistic global rule.

### 17.1 Domain and integrity rules

Detect impossible values (negative lengths, impossible timestamps, contradictory units) using documented constraints. If an original value can be corrected from source, repair it with an audit record; otherwise mark invalid data missing or quarantine it according to policy. Unlike learned IQR thresholds, a fixed known physical constraint need not be estimated from samples.

### 17.2 Interquartile range (IQR)

Let Q1 be the 25th percentile and Q3 the 75th percentile.

```math
IQR = Q_3 - Q_1
```

```math
L = Q_1 - 1.5 IQR,\qquad U = Q_3 + 1.5 IQR
```

A value below L or above U is an IQR flag. 1.5 is a convention, not a universal statistical guarantee. Percentile conventions vary between libraries, especially for small samples.

Manual example: sorted values 2, 3, 4, 5, 6, 7, 30. With linear interpolation at quantile position (n−1)p, Q1=3.5, Q3=6.5, IQR=3, L=−1, U=11. Value 30 is flagged. If IQR is zero, repeated-valued columns may flag every differing observation; domain and distribution matter.

```python
v = pd.Series([2, 3, 4, 5, 6, 7, 30])
q1, q3 = v.quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
mask = (v < lower) | (v > upper)
print(q1, q3, iqr, lower, upper)
print(v[mask])
```

### 17.3 Z-score

```math
z_i=\frac{x_i-\mu}{\sigma}
```

If |z| exceeds a chosen threshold (often 3 in a roughly bell-shaped setting), it is a flag. This depends on shape, sample size, SD convention and scale. Extreme observations can inflate mean/SD and hide themselves. If SD is zero or undefined, the score is undefined; handle the column explicitly.

```python
v = pd.Series([10., 11., 9., 10., 12., 100.])
z = (v-v.mean())/v.std(ddof=0)
print(pd.DataFrame({"value":v, "z":z, "flag":z.abs()>3}))
```

Notice that 100 may not exceed 3 SD for a tiny sample because the extreme itself stretches the SD. Do not declare it normal solely on this result. For skew or contamination, use robust descriptive alternatives.

### 17.4 Robust modified z-score (preview)

```math
MAD = \operatorname{median}(|x_i-\tilde{x}|),\qquad
M_i \approx 0.67449\frac{x_i-\tilde{x}}{MAD}
```

The scaling constant relates MAD to SD under normality; a common modified-z threshold is about 3.5. If MAD is zero, the formula is not usable without a separate rule. Multivariate anomalies (unusual combination of otherwise typical values) can be missed by single-column rules. Later study isolation forests and other anomaly methods. Those methods also require evaluation and careful fit scope.

### 17.5 Decide what to do

- Keep plausible rare observations, especially if rare cases are the target.
- Correct verified entry/unit errors or ask source provider.
- Mark unverifiable invalid measurements missing; preserve reason and raw copy.
- Cap/winsorize based on training quantiles only when purpose, sensitivity and expected production behavior justify it; document how much tail detail was lost.
- Consider robust scaling, transforms, appropriate robust models or group-aware analysis.
- Remove only documented unacceptable records. Do not use true test labels to decide which test rows to remove. For a production model, define an abstention policy for invalid data rather than silently changing the evaluation population.

```python
train_measure = pd.Series([2., 3., 4., 5., 6., 7., 30.])
bounds = train_measure.quantile([0.05, 0.95]).to_numpy()
new_measure = pd.Series([0., 4., 100.])
print(new_measure.clip(*bounds))  # illustrative, not a recommendation for Iris
```

In the EDA notebook, a deliberately inserted negative measurement is invalidated by a known rule. Statistically flagged but plausible observations in the training sample are retained; this distinction is critical.

---

## 18. Categorical encoding

Most conventional numerical ML algorithms require numeric representations. Categories are not inherently numbers. Encoding turns categories into features without inventing false meanings.

### 18.1 Nominal vs ordinal vs target

- Nominal input: city, color, species if used to predict another available outcome; no natural order. One-hot is a good low-cardinality baseline.
- Ordinal input: low < medium < high; ordered coding may be suitable but the numeric spacing is an assumption.
- Target label: classification species codes are acceptable as labels to many classifiers. `LabelEncoder` is intended for target labels, not arbitrary nominal input features. Never use the target as an input to predict itself.

### 18.2 One-hot encoding

```python
colors = pd.DataFrame({"color":["red","blue","green","red"]})
print(pd.get_dummies(colors, columns=["color"], dtype=int))
```

Manual:

| Color | blue | green | red |
|---|---:|---:|---:|
| red | 0 | 0 | 1 |
| blue | 1 | 0 | 0 |
| green | 0 | 1 | 0 |

Each category gets an indicator; no artificial distance ranking. For some unregularized linear models with intercept, a full set of dummies is linearly dependent (dummy variable trap); dropping a reference column may be appropriate for interpretability or model identifiability. Regularized models and other estimators need not always drop a category. `drop_first=True` changes the representation, including treatment of unknown categories. Beware that a separately created dummy table can have different columns for train and test.

```python
from sklearn.preprocessing import OneHotEncoder
import inspect

def dense_onehot(**kwargs):
    # Compatible with older and newer scikit-learn releases.
    key = "sparse_output" if "sparse_output" in inspect.signature(OneHotEncoder).parameters else "sparse"
    return OneHotEncoder(**{key: False}, **kwargs)

train_color = pd.DataFrame({"color":["red","blue","red"]})
new_color = pd.DataFrame({"color":["blue","green"]})
oh = dense_onehot(handle_unknown="ignore")
print(oh.fit_transform(train_color))
print(oh.get_feature_names_out())
print(oh.transform(new_color))
```

Fit categories on training only. Unknown "green" becomes all zeros for that feature here; it is not confidently classified as a known color. Depending on needs, unknown categories can be mapped to an explicitly trained "other" category, rejected, or monitored. For high-cardinality features, sparse one-hot avoids many stored zeros; dense arrays may consume excessive memory.

### 18.3 Ordinal encoding

```python
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
levels = pd.DataFrame({"level":["medium","low","high","medium"]})
oe = OrdinalEncoder(categories=[["low","medium","high"]],
                    handle_unknown="use_encoded_value", unknown_value=-1)
print(oe.fit_transform(levels))
le = LabelEncoder()
print(le.fit_transform(["setosa","virginica","versicolor","setosa"]))
print(le.classes_)
```

If order is known, specify it, don't rely on alphabetic order. Unknown sentinel −1 may introduce an order artifact for models treating values as continuous; choose a policy appropriate to the model. Label encodings must be persisted with the trained model. For target classes, an unseen class during deployment or validation is a modeling problem, not an input encoder's "ignore unknown" case.

### 18.4 High cardinality (overview)

- Frequency/count encoding: replace category with its training count or frequency; unrelated categories can map to the same number.
- Target encoding: use category-based target estimates; especially leakage-prone. Training features require out-of-fold or suitable time-aware estimates with smoothing; validation/test only use mappings learned from training. Do not compute full-dataset group target means.
- Hashing: fixed number of buckets; collisions trade precision for memory and stable output size.
- Embeddings: learned dense representations; often useful for many categories in neural networks; require training and careful evaluation.
- IDs often should be excluded; including them may let the model memorize entities. Use domain-motivated grouped features only if available legitimately at prediction time.

---

## 19. Normalization vs standardization

Different units and ranges can make some features numerically dominate others. For instance length in millimeters and weight in kilograms can have very different values even when both are important. Many distance-based algorithms, gradient-based models and regularized models benefit from suitable scaling. Decision trees usually do not require monotonic feature scaling. Scaling changes representation, not the source measurement.

**Terminology:** "Normalization" is used inconsistently. Here min–max scaling means scaling a feature to a requested range; vector normalization means adjusting an individual sample vector to unit norm. They are distinct.

### 19.1 Min–max scaling

For feature x with training min a and max b:

```math
x' = \frac{x-a}{b-a}
```

For 10, 20, 30: min=10, max=30, output 0, 0.5, 1. With any range [l,u], use l+(u−l)x'. A future value 40 transforms to 1.5; it is not guaranteed to stay in [0,1] unless clipped or otherwise constrained. Clipping hides extrapolation and should be a conscious choice. A constant training feature has zero denominator in the manual formula; library handling must be understood.

### 19.2 Standardization (z-score scaling)

```math
z=\frac{x-\mu_{train}}{\sigma_{train}}
```

For 10, 20, 30, mean=20, population SD=~8.165, output ≈ −1.225, 0, 1.225. StandardScaler uses population-style variance for its scale estimate and has a constant-feature guard. Standardization yields training means near zero and variances near one for nonconstant finite features; it does not make distributions normal or bounded. Future values can be far from zero.

### 19.3 Robust and unit-vector scaling

```math
x'=\frac{x-\operatorname{median}(x)}{IQR(x)}, \qquad
\hat{v}=\frac{v}{\lVert v\rVert_2}
```

RobustScaler centers by median and usually scales by IQR, reducing influence of extremes on scale estimates but not removing outliers. Unit-vector normalization acts on each row, for example [3,4] → [0.6,0.8]; it discards magnitude information. A zero vector cannot be divided by its zero norm; handle it explicitly (the library leaves zero vectors zero). In text and embeddings, unit norm can relate dot products to cosine similarity.

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, Normalizer
train_num = np.array([[10.],[20.],[30.]])
future_num = np.array([[40.]])
for scaler in (MinMaxScaler(), StandardScaler(), RobustScaler()):
    print(type(scaler).__name__, scaler.fit_transform(train_num).ravel(),
          "future=", scaler.transform(future_num).ravel())
print(Normalizer().fit_transform([[3.,4.],[0.,0.]]))
```

| Method | Uses | Output/risk |
|---|---|---|
| MinMaxScaler | Training min/max | Training bounded by chosen range; sensitive to extremes |
| StandardScaler | Training mean/SD | Centered/unit-variance nonconstant train columns; unbounded |
| RobustScaler | Training median/quantiles | Robust center/scale; unbounded |
| Normalizer | Each row's own norm | Unit norm for nonzero rows; magnitude lost |
| Log / power transform | Positive/skewed features with suitable semantics | Nonlinear; domain limits, fit parameters only on train |

Inverse transform can be useful for interpreting scaled values or predictions in original units. Scaling categorical dummy columns blindly may complicate interpretation or cause very rare indicators to receive huge scale factors. Start with an explicit numeric/categorical pipeline. Fit preprocessing only on training data.

---

## 20. Feature engineering

A feature is information the model receives. Feature engineering constructs useful representations from available raw inputs using domain knowledge, mathematics and sometimes learned transformations.

### Examples (not all should be used together)

| Type | Example | Critical checks |
|---|---|---|
| Arithmetic | total=price×quantity | Unit consistency, available at prediction |
| Ratio | petal_length / petal_width | Zero denominator, noise amplification |
| Interaction | length × width (area proxy) | Not actual area unless scientifically justified |
| Date/time | hour, weekday, days_since_event | Correct timezone and prediction cutoff |
| Cyclical | sin/cos of hour or weekday | Handles wraparound; period correctly specified |
| Binning | Age groups, measurement intervals | Edge inclusion, fit learned bin edges on train |
| Aggregation | Past 30-day count per user | Exclude future/target and avoid entity leakage |
| Text | Length, token counts, TF-IDF | Fit vocabulary/IDF on train; language/context |
| Missing indicator | measurement_missing = 1 | Avoid using sensitive proxy without review |
| Transform | log1p(nonnegative count) | Input domain; interpretation |
| Polynomial | x, x², interactions | Feature explosion, overfitting |

```python
flower_features = pd.DataFrame({"length_cm":[1.5,4.8,5.5], "width_cm":[0.2,1.4,2.]})
flower_features["petal_area_proxy_cm2"] = flower_features["length_cm"] * flower_features["width_cm"]
denom = flower_features["width_cm"].replace(0, np.nan)
flower_features["petal_ratio"] = flower_features["length_cm"] / denom
print(flower_features)

dates = pd.Series(pd.to_datetime(["2027-01-04 00:00","2027-01-04 06:00","2027-01-04 23:00"]))
hour = dates.dt.hour
print(pd.DataFrame({"hour":hour,"hour_sin":np.sin(2*np.pi*hour/24),
                    "hour_cos":np.cos(2*np.pi*hour/24)}))
```

Hour 23 and hour 0 are adjacent on a 24-hour clock, though ordinary numeric difference is 23. The sine/cosine pair encodes wraparound. For time series, lagged/rolling features must be built using only values known before the prediction time; shift before rolling as appropriate; group correctly by entity.

```python
events = pd.DataFrame({"day":pd.date_range("2027-01-01", periods=5),
                       "sales":[10,20,30,40,50]})
events["past_2_avg"] = events["sales"].shift(1).rolling(2, min_periods=2).mean()
print(events)
```

For day 3, the prior-two average is (10+20)/2 = 15, not 25; the current outcome is deliberately excluded. For real forecasting, verify which historical outcomes are actually available and their reporting delay. Keep feature generation identical in training and deployment, with a consistent unit schema. Measure usefulness with a validation experiment rather than assuming every new feature improves performance.

---

## 21. Feature selection

Feature selection chooses a subset of original or engineered columns, unlike feature extraction (e.g., PCA, which creates new components from combinations of inputs). Reasons: reduce irrelevant/noisy/redundant features, cost, memory, privacy exposure or overfitting. Removing a feature can also harm accuracy, minority-group performance or interpretability.

### Approaches

| Approach | Mechanism | Example | Limitation |
|---|---|---|---|
| Domain/manual | Known availability and purpose | Exclude identifiers, post-outcome fields | Requires knowledge |
| Filter — variance | Remove constant/near-constant features | VarianceThreshold | Rare useful indicators can have low variance |
| Filter — correlation | Inspect highly correlated inputs | Pearson absolute correlation matrix | Nonlinear relationships and conditional usefulness missed |
| Filter — univariate supervised | Score each feature vs target | ANOVA F, mutual information | Ignores interactions; must fit on training |
| Wrapper | Evaluate subsets using model | Recursive feature elimination (RFE) | Expensive, overfitting selection |
| Embedded | Selection emerges in fitting | L1-based selection, tree feature importance | Model-dependent; importance biases |
| Permutation importance | Measure performance impact when shuffling | On validation with suitable scorer | Correlated features complicate interpretation |

The chi-square feature scoring method in scikit-learn expects nonnegative features; not appropriate directly after centering negative values. Supervised feature selection sees labels and must be within the training procedure, including each fold of cross-validation. High correlation between two features does not imply either predicts the target, nor that one can always be removed without consequences.

```python
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
toyX = pd.DataFrame({"constant":[1]*8, "signal":[1,2,1,2,8,9,8,9],
                     "weak":[2,1,3,2,1,3,2,1]})
toyy = np.array([0,0,0,0,1,1,1,1])
vt = VarianceThreshold(0.0).fit(toyX)
print("Nonconstant:", toyX.columns[vt.get_support()].tolist())
reduced = toyX.loc[:, vt.get_support()]
selector = SelectKBest(f_classif, k=1).fit(reduced, toyy)
print("Selected:", reduced.columns[selector.get_support()].tolist())
```

This is a toy training set, not a performance claim. In the project, train-only correlation and optional ANOVA ranking demonstrate candidates; the primary preprocessing output preserves all approved inputs until future validation shows a reason to remove any. The resulting features' names, order and fitted transformation must be saved with a production model.

---

## 22. Data leakage — the hidden danger

Data leakage occurs when a feature or training decision uses information unavailable at prediction time, including information from held-out examples. It can make validation/test metrics look impressive while real performance collapses. A correct pipeline is more valuable than a high but invalid score.

| Type | Example | Prevention |
|---|---|---|
| Target leakage | Medical outcome reported after diagnosis used to predict that diagnosis | Define prediction time; exclude outcome proxies not available |
| Temporal leakage | Tomorrow's sales used in today's forecast | Chronological split, event-time and availability checks |
| Preprocessing leakage | Impute/scale using train + test means | Fit on train only, transform others |
| Feature selection leakage | Pick features based on all labels | Select within train/CV folds |
| Duplicate/entity leakage | Same patient's records in train and test | Group-based split |
| Text/image contamination | Near-duplicate or derived content across splits | Group by source, similarity audit |
| Test-set reuse | Try 100 models and report best test score | Separate validation; test once after freeze |
| Oversampling leakage | Duplicate minority examples before split | Resample only training folds |
| Join leakage | Merge data from an event after prediction cutoff | Time-aware join, feature lineage |
| Target encoding leakage | Mean label per group computed using all rows | Cross-fit training encodings; train-only mappings |

### Wrong versus correct order

```text
WRONG:
all examples -> fit median/scaler/feature selector on ALL -> split -> train/evaluate

CORRECT:
fixed schema & integrity checks -> split
  train -> fit imputer/encoder/scaler/selector -> transform train
  validation -> transform with fitted pipeline -> make training-stage choices
  test -> transform with frozen pipeline -> final independent evaluation
```

```python
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
train_small = pd.DataFrame({"measurement":[10.,20.,np.nan,30.]})
valid_small = pd.DataFrame({"measurement":[1000.,np.nan]})
prep = Pipeline([("impute", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler())])
Xt = prep.fit_transform(train_small)
Xv = prep.transform(valid_small)
print("Train median:", prep.named_steps["impute"].statistics_)
print(Xt.ravel())
print(Xv.ravel())
assert prep.named_steps["impute"].statistics_[0] == 20
```

The held-out 1000 did not alter the median, mean or scale. The transformed value may be large because it is unusual relative to train; that is not automatically an error. If it signals drift, document it without retuning on the test. In a full training pipeline, attach the estimator after preprocessing and pass the pipeline itself to cross-validation so each fold learns its own transformations. Never call `fit_transform` on validation or test. Even "unsupervised" preprocessors learn distribution information.

---

## 23. Train, validation and test splitting

### Purpose

| Dataset | Role | Typical usage |
|---|---|---|
| Train | Learn model and preprocessing parameters | Fitting, EDA for feature decisions |
| Validation | Estimate candidate performance during development | Tune hyperparameters, select features/pipeline |
| Test | Final independent estimate on held-out examples | Evaluate once decisions frozen |

70/15/15, 60/20/20, 80/20 or cross-validation with final test are common choices, not fixed rules. Ratios depend on available data, statistical precision, class/subject counts, temporal coverage, deployment objective. Explicitly document counts, not just percentages.

### Random and stratified splitting

For independent classification samples, stratification approximately preserves class proportions. With 150 observations and 3 balanced labels, a 60/20/20 split gives 90 train, 30 validation, 30 test; if ungrouped and evenly divisible, each class has 30/10/10. The project groups identical clean vectors before assigning partitions, so actual counts may vary.

```python
from sklearn.model_selection import train_test_split
ids = np.arange(150)
labels = np.repeat([0,1,2], 50)
tr, hold = train_test_split(ids, test_size=0.4, stratify=labels, random_state=42)
va, te = train_test_split(hold, test_size=0.5,
                           stratify=labels[hold], random_state=42)
for name, ix in [("train",tr),("validation",va),("test",te)]:
    print(name,len(ix),np.bincount(labels[ix], minlength=3))
assert not set(tr) & set(va)
assert not set(tr) & set(te)
assert not set(va) & set(te)
assert set(tr) | set(va) | set(te) == set(ids)
```

First hold out 40%; then split that holdout in half (0.5 of 40% = 20% each). If you want 70/15/15, hold 30% then split half. Integer rounding can affect small samples; verify rare classes present. Random state does not make a dataset representative. It lets you reproduce a split.

### Grouped and chronological splits

```python
from sklearn.model_selection import GroupShuffleSplit
group_ids = np.repeat(np.arange(10), 3)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
gtr, gte = next(gss.split(np.zeros((30,1)), groups=group_ids))
assert not set(group_ids[gtr]) & set(group_ids[gte])
print("Train/test groups:", len(set(group_ids[gtr])), len(set(group_ids[gte])))
```

GroupShuffleSplit separates groups and its size parameter refers to groups; row proportions can differ. For group-aware class balance consider StratifiedGroupKFold or a documented stratified group assignment where feasible. Too few groups or rare classes may make exact balance impossible; report it. For time-ordered data, use earlier times for training, later for validation/test, often with a gap if features/labels overlap. TimeSeriesSplit can help during tuning; never shuffle a forecasting problem blindly. If samples are IID and no holdout test is needed yet, k-fold CV reduces dependence on a single validation split. Repeated use of a test set makes it a de facto validation set; obtain a new untouched test to recover independent evaluation.

```python
time_rows = pd.DataFrame({"date":pd.date_range("2027-01-01",periods=10),
                          "value":np.arange(10)})
time_train = time_rows.iloc[:6]
time_val = time_rows.iloc[6:8]
time_test = time_rows.iloc[8:]
assert time_train["date"].max() < time_val["date"].min()
assert time_val["date"].max() < time_test["date"].min()
```

Check chronological observation order, reporting delay, event/label windows, and overlap introduced by rolling windows. Split distinct entities or temporal blocks at the correct granularity. When datasets have no target (unsupervised learning), choose evaluation splits suited to the objective; clustering labels are not always externally available.

---

## 24. Data quality and privacy

### Dimensions of quality

| Dimension | Question | Example check |
|---|---|---|
| Accuracy | Is the measurement correct? | Compare against verified source, calibration |
| Completeness | Is expected information present? | Column NA %, coverage by subgroup |
| Validity | Does value meet schema/range/type? | Positive lengths, valid enumerations |
| Consistency | Do units/related fields agree? | Convert mm to cm, dates ordered |
| Uniqueness | Does a supposed unique key repeat? | duplicated(subset=[id]) |
| Timeliness | Is information current and available when used? | Data age, source timestamp |
| Integrity | Are relationships reliable? | join coverage and cardinality checks |
| Representativeness | Do samples reflect deployment population? | Coverage, selection bias, subgroup counts |
| Provenance | Can origin/transformations be traced? | Source URL, version, raw snapshot, decision log |

A complete table can still be inaccurate, biased or stale. Data quality is contextual: a precision sufficient for a teaching notebook may be insufficient for a scientific instrument. Avoid silently correcting out-of-range values based only on statistical appearance.

```python
def audit_table(df, id_col):
    return {
        "rows":len(df), "columns":len(df.columns),
        "missing_by_column":df.isna().sum().to_dict(),
        "exact_duplicates":int(df.duplicated().sum()),
        "missing_ids":int(df[id_col].isna().sum()),
        "duplicate_ids":int(df[id_col].duplicated().sum())
    }

print(audit_table(students, "student_id"))
assert students["student_id"].notna().all()
assert students["student_id"].is_unique
assert students["score"].between(0,100).all()
```

For real pipelines, raise clear exceptions rather than relying solely on assertions (Python optimization can disable assertions), and monitor quality over time. Save a cleaning log: input rows, rule, count affected, output rows, reason, date, version and limitations. Keep raw data read-only where feasible. Data drift is a change in input distribution; concept drift is a change in the input–outcome relationship. Both require appropriate monitoring, labeled outcomes where available, and investigation, not automatic removal of surprising cases.

### Privacy and responsible AI engineering

- Use authorized data, understand the source/license, collect only necessary fields and honor intended purpose and retention policies.
- Personally identifying data includes names, addresses, phone numbers, contact info, exact locations, IDs and combinations of quasi-identifiers. Sensitive data can include health, financial or biometric data. Do not commit real personal information, raw private datasets, API keys or passwords.
- Pseudonymization replaces identifiers; a hash or stable token may remain linkable or re-identifiable. Removing names alone does not guarantee anonymization. Aggregation of very small groups may reveal individuals; use vetted disclosure controls and restrict access.
- Use environment variables or secret managers, restricted storage, role-based access, encryption and secure transmission where applicable. Do not print secrets to notebooks or logs.
- Git history and notebook cell outputs can retain deleted secrets. If exposed, rotate/revoke the credential, seek appropriate support for history cleanup and verify access. Merely deleting the file in the latest commit is not enough.
- Review sampling bias and missingness by relevant, authorized groups. Removing sensitive columns does not automatically remove proxy bias; evaluate fairness and limitations when decisions affect people.
- Avoid copying private raw records into online AI tools without authorization. Use synthetic practice tables or public, properly licensed datasets.
- Don't treat a preprocessing notebook as legal compliance certification; real projects may be governed by specific laws, organizational policies and consent conditions, which require appropriate expert review.

Iris contains flower measurements rather than personal records. We add artificial sample identifiers and training-only transformations for pedagogy. Those IDs are not features. This does not mean every public dataset is privacy-safe or authorized for every use.

---

## 25. Visualization — choose the correct chart

A visualization encodes data through position, length, area, color or other visual marks. Start with the question; do not choose a chart because it is colorful. The following five chart types form today's required visualization syllabus.

### Setup

```python
sns.set_theme(style="whitegrid", context="notebook")
plot_data = pd.DataFrame({
    "length":[1.2,1.5,1.7,2.1,3.9,4.3,4.6,5.1,5.4,6.0],
    "width":[0.2,0.2,0.4,0.3,1.2,1.3,1.5,1.8,2.0,2.3],
    "group":["A"]*4+["B"]*3+["C"]*3
})
```

- Matplotlib gives control of figures and axes: `fig, ax = plt.subplots(figsize=(...))`.
- Seaborn works with tidy DataFrames and statistical plots, typically drawing on Matplotlib axes.
- Label axes, include units, use readable text, disclose sample scope, use consistent colors, avoid unnecessary 3D and preserve meaningful scales.
- An Axes is one plotting area; Figure can contain several Axes. `fig.tight_layout()` or constrained layout avoids labels overlapping. `plt.show()` displays; `fig.savefig(path, dpi=150, bbox_inches="tight")` exports.
- Missing values may be automatically excluded in plots; report how many observations were included and whether missingness could bias the pattern.
- Choose accessible colors and markers; never use only red/green or conflate categorical hues with ordered numerical magnitudes.

### 25.1 Histogram — distribution of a numerical variable

A histogram divides a continuous numerical range into bins and shows frequency, proportion or density. In a conventional count histogram, bar height represents number of observations in that interval. For unequal bins, comparing counts by heights can mislead; a density histogram uses area to represent probability proportion.

```python
fig, ax = plt.subplots(figsize=(7,4))
ax.hist(plot_data["length"], bins=[0,2,4,6,8], edgecolor="white", color="#2563eb")
ax.set(title="Length distribution (toy examples)", xlabel="Length (cm)", ylabel="Count")
fig.tight_layout()
plt.show()
```

Manual bin trace with edges 0, 2, 4, 6, 8: bins [0,2), [2,4), [4,6), [6,8] have counts 3,2,4,1. NumPy/Matplotlib normally treat all but the last as left-closed, right-open with the last right endpoint included. If data appear to have two peaks, check bin sensitivity. Sturges' rule suggests roughly 1+log₂(n) bins, Freedman–Diaconis bin width ≈ 2 IQR / n^(1/3); these are starting points, not mandates. Zero IQR, small samples or skew may need another choice.

```python
fig, ax = plt.subplots(figsize=(7,4))
sns.histplot(data=plot_data, x="length", hue="group", bins=6, element="step",
             common_norm=False, ax=ax)
ax.set(xlabel="Length (cm)", ylabel="Count", title="Length by group")
fig.tight_layout()
plt.show()
```

A density histogram has total area near 1 for the plotted data; y values may exceed 1 depending on units/bin width. Compare groups with consistent bins; normalize for shape comparison when group sizes differ and label which statistic is used. A KDE smooths the sample; bandwidth may conceal or invent apparent peaks, and smooth tails can extend outside physical bounds.

### 25.2 Bar chart — compare categories or aggregate values

A bar chart uses separate categorical bars. The category order can be meaningful or chosen for comparison. Bars should usually start at zero because bar length encodes magnitude. Do not confuse the continuous intervals of a histogram with arbitrary category codes.

```python
counts = plot_data["group"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6,4))
bars = ax.bar(counts.index, counts.values, color="#0f766e")
ax.bar_label(bars)
ax.set(title="Counts by group", xlabel="Group", ylabel="Observations")
ax.set_ylim(0, max(counts)*1.25)
fig.tight_layout()
plt.show()
```

Counts A=4, B=3, C=3. This sample is not exactly balanced. If plotting mean by group using `sns.barplot`, its default estimate and uncertainty interval vary by options/version; specify estimator and interval meaning. Use counts instead of accidentally averaging raw values with a mean plot. Include sample sizes, not just averages. Category bars can represent counts, sums or means—say which.

### 25.3 Scatter plot — relationships between two numerical variables

Each dot represents an observation, with x and y positions showing values. Use to look for positive/negative association, nonlinearity, clusters, spread changes and unusual observations. Overlapping points may hide count; use transparency, size, or hexbin for very large datasets.

```python
fig, ax = plt.subplots(figsize=(7,4.5))
sns.scatterplot(data=plot_data, x="length", y="width", hue="group",
                style="group", s=80, alpha=.85, ax=ax)
ax.set(title="Length versus width", xlabel="Length (cm)", ylabel="Width (cm)")
fig.tight_layout()
plt.show()
```

The toy scatter suggests positive association. This does not imply length causes width; both may depend on group or other variables. A curved pattern can have a small Pearson correlation. Correlation can also be dominated by outliers. Plot the points before summarizing.

### 25.4 Box plot — median, quartiles, spread and flags

A box extends from Q1 to Q3 (middle 50%); the line inside is the median. In a conventional Tukey-style Matplotlib/Seaborn box plot, whiskers extend to the most extreme observed points inside the IQR-based fences, not necessarily to the mathematical fence itself. Points beyond whiskers are shown as fliers. Whisker rules are configurable. Neither whiskers nor fliers are error labels.

```python
fig, ax = plt.subplots(figsize=(7,4.5))
sns.boxplot(data=plot_data, x="group", y="length", color="#60a5fa", ax=ax)
sns.stripplot(data=plot_data, x="group", y="length", color="#1e293b",
              jitter=False, alpha=.7, ax=ax)
ax.set(title="Length by group", xlabel="Group", ylabel="Length (cm)")
fig.tight_layout()
plt.show()
```

With three or four points per group, the box plot hides considerable detail; overlay individual points. Group C is higher in length in this toy sample. You cannot infer a population difference with confidence from such a small invented dataset. In real projects, show sample size and uncertainty, and inspect group-specific distributions.

### 25.5 Correlation heatmap — relationships among many features

Pearson's r for two numerical columns quantifies linear association:

```math
r_{xy}=\frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}
{\sqrt{\sum_i(x_i-\bar{x})^2\sum_i(y_i-\bar{y})^2}}
```

- r near +1: strong positive linear association; near −1: strong negative linear association.
- r near 0: little linear association, not necessarily no relationship.
- Correlation of a nonconstant feature with itself is 1; constant columns have undefined correlation.
- Pearson can be sensitive to extreme observations. Spearman uses ranked values to assess monotonic association (including many nonlinear monotonic relationships). Kendall is another rank association measure.
- Pandas uses pairwise valid observations for correlation; different pairs may have different sample sizes. Check sample counts, and beware missingness-induced bias.
- Do not include arbitrary numeric category codes or row IDs as though they were ordinary continuous variables. For nominal feature versus class, group summaries and appropriate categorical scores are more meaningful.

```python
corr = plot_data[["length","width"]].corr(method="pearson")
print(corr)
fig, ax = plt.subplots(figsize=(5,4))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0,
            vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Pearson correlation (toy example)")
fig.tight_layout()
plt.show()
```

Use a diverging palette centered at 0 and fixed −1 to 1 scale for comparable correlation plots. Color should correspond to actual values; annotations help precise reading. For wide matrices, remove duplicate triangles or plot subsets if labels become illegible. A high correlation may suggest redundancy; it does not alone establish causation or prove removal is optimal.

### Visualization selection quick reference

| Ask | Choose | Avoid |
|---|---|---|
| How is a length distributed? | Histogram | Bar chart of every unique value |
| How many records per class? | Bar chart | Histogram of arbitrary class IDs |
| Do length and width vary together? | Scatter | Only reporting means |
| Which group has larger spread? | Box + points | Comparing only max values |
| Which numeric features co-vary? | Correlation heatmap | Unscaled arbitrary color legend |

---

## 26. Practical work — complete public-dataset EDA

### Project: Iris flower data

**Question:** What patterns and quality issues are visible in flower measurements, and how can they be prepared for a later species classification model without leakage?

The public Iris dataset included with scikit-learn is a classic botanical classification dataset associated with R. A. Fisher's 1936 work. The bundled version contains 150 records, four numerical measurements in cm and 3 species (50 records each): setosa, versicolor, virginica. Scikit-learn's version corrects two historical data points compared with the original UCI repository variant. Use the library version and record the dependency version; do not expect every online CSV to match byte-for-byte. This project is offline after installation and does not require a Kaggle account or external download.

| Column | Type | Unit / purpose |
|---|---|---|
| sample_id | string | Synthetic stable row identifier; not a feature |
| sepal_length_cm | numeric | Length of sepal in cm |
| sepal_width_cm | numeric | Width of sepal in cm |
| petal_length_cm | numeric | Length of petal in cm |
| petal_width_cm | numeric | Width of petal in cm |
| species | category/string | Supervised target (never part of X) |
| measurement_group (metadata) | string | Groups originally identical four-feature vectors for split only |

Sepals are the outer leaf-like parts that often protect the flower bud. Petals are inner flower structures, often colorful. Length and width are distinct measurements. The area proxy length×width is a rectangular proxy, not actual measured petal area.

### Why deliberately corrupt a practice copy?

The source data contain no missing values and have a repeated measurement vector. To learn realistic cleaning without misrepresenting the source, preserve an untouched reference and put controlled problems only into a separate working copy: missing numeric values, an invalid negative length, an unparseable numeric string, inconsistent whitespace/case in target text, and explicit copies of known record IDs. Keep a log of affected IDs and field changes in the notebook. Never inject artificial problems and claim they occurred in the original dataset. The original reference is not used to restore the intentionally missing measurements or estimate model parameters.

### Pipeline and acceptance criteria

| Stage | What you must demonstrate | Evidence |
|---|---|---|
| 1. Environment | Libraries and versions | Version output |
| 2. Source | Load and document actual data | Source link, raw table, shape, schema |
| 3. Quality audit | Types, missingness, known record duplicates, exact measurement duplicates, invalid entries | Before-quality report and cleaning ledger |
| 4. Clean | Harmonize labels, parse types, invalidate impossible lengths, remove known repeated IDs | After-quality report and raw copy retained |
| 5. Split | Group originally identical measurement vectors; stratify groups where possible | Disjoint sample IDs and groups, partition counts |
| 6. EDA | Training-only descriptive statistics and charts for future feature decisions | All 5 required plots with observations |
| 7. Preprocess | Train-only median imputer, indicator features, engineering, scaling | Named feature matrix, train/val/test shape, no nonfinite output |
| 8. Selection | Demonstrate train-only ANOVA scores; don't automatically drop variables | Train score table; retain primary output until proper validation |
| 9. Privacy & documentation | Record source/limitations and outputs | Conclusion, clean data dictionary, checklist |

The project purposely lacks a genuine categorical **input**. Species is the target. Categorical encoding is practiced separately using a small nominal input example, not by feeding the species label into the model. The primary Iris preprocessing pipeline operates on numerical measurements. Treat the companion notebook as the worked reference and rerun it from a clean kernel.

### Start the project

```python
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
iris_features = ["sepal_length_cm","sepal_width_cm","petal_length_cm","petal_width_cm"]
flowers = iris.data.copy()
flowers.columns = iris_features
flowers["species"] = [iris.target_names[i] for i in iris.target.to_numpy()]
flowers.insert(0, "sample_id", [f"iris-{i:03d}" for i in range(len(flowers))])
print(flowers.shape)
print(flowers["species"].value_counts())
print(flowers.isna().sum())
print("Repeated feature vectors:", flowers.duplicated(subset=iris_features).sum())
```

The reference is 150×6 after adding ID and species names. The companion notebook adds metadata for grouping and preserves the repeated vector group instead of assuming that two measured flowers must be the same. Since controlled corruption and group information are known in this teaching experiment, group membership is assigned from the original measurements **before** data corruption. In real work, use legitimate real-world entity keys/provenance and appropriately defined duplication/near-duplication rules, not a hidden "clean answer" unavailable during deployment.

### Practical checklist

- [ ] Open the notebook and read the dataset card before running anything.
- [ ] Run the source and raw audit cells; identify actual vs injected issues.
- [ ] Explain why invalid negative length is changed to missing instead of guessing a value.
- [ ] Explain why copied IDs are removed but repeated original measurement vectors are grouped.
- [ ] Verify the clean table has the expected unique real record count; check no invalid nonmissing lengths and labels are valid.
- [ ] Verify all partitions are mutually disjoint for sample IDs AND original measurement groups.
- [ ] Inspect training EDA: histogram, bar chart, scatter, box plot, correlation heatmap; record each observation in words.
- [ ] Explain why the imputer statistics are computed on train and do not fill the descriptive clean dataset with invented measurements.
- [ ] Verify engineered columns are finite after imputation, and scaler fitted statistics equal training statistics.
- [ ] Test unknown category handling using the separate encoding exercise.
- [ ] Explain how ANOVA scoring is exploratory training-only selection, not a proof of best model.
- [ ] Run all notebook cells from a fresh kernel, inspect warnings and outputs, then commit.

### Reference run: expected numerical checks

The companion notebook was executed with Python 3.12.16, NumPy 2.3.5, Pandas 2.2.3, scikit-learn 1.8.0, Matplotlib 3.10.8 and Seaborn 0.13.2. These are recorded results of this reference run, not required future versions. Your seed and library behavior can affect exact assignment or rounding.

| Check | Reference result |
|---|---:|
| Authentic source records | 150 |
| Rows after adding 3 known copies | 153 |
| Distinct IDs after cleaning | 150 |
| Missing cells remaining after marking invalid measurements missing | 5 |
| Distinct original measurement groups | 149 |
| Training records | 90 |
| Validation records | 30 |
| Test records | 30 |
| Training species counts | 30 each |
| Training missing numeric cells | 2 |
| Training Pearson correlation: petal length vs petal width | 0.968 (rounded) |
| Training IQR flags | 1 sepal-width flag retained |
| Final numerical candidates | 6 continuous + 4 binary missing flags |
| Output feature matrix dimensions | (90,10), (30,10), (30,10) |

The charts show a distinct small-petal setosa cluster, with overlapping larger species. Training medians for observed petal length are 1.50 cm (setosa), 4.30 cm (versicolor) and 5.60 cm (virginica). These findings are descriptive, not a classification score. The notebook also includes optional local CSV exports (disabled by default).

### What makes your EDA complete?

A good EDA notebook should be readable by a person who did not create it. Include a title, problem statement, source and license/provenance context, data dictionary, reproducible imports, raw and post-clean audits, decision log, training split rules, legible visualizations with interpretations, preprocessing output checks, limitations, next steps and sources. Do not fill the notebook with unrelated plots. Do not claim classifier accuracy: model training and evaluation are later lessons. Test data are transformed using frozen preprocessing for future use, not used to choose features or estimate a model score.

---

## 27. Practice exercises — attempt first

Use fresh cells or scripts. Review the reference answers in Section 28 only after attempting each question.

### NumPy (1–8)

1. Create a float32 array of 12 zeros with shape (3,4); print ndim, size, nbytes.
2. Create 1 to 20 inclusive and reshape to 4×5. Extract rows 1–2 (zero-based) and columns 2–4.
3. Extract numbers divisible by 3 from the array in Exercise 2.
4. Add [10,20,30] to both rows of [[1,2,3],[4,5,6]]. Explain shapes.
5. Subtract each row mean from [[1,2,3],[4,5,6]] using keepdims.
6. Show the shape difference of (6,), (1,6), (6,1) and the result of adding the last two.
7. Calculate a dot product of [1,2,3] and [4,5,6], then compare its result with elementwise multiplication.
8. Detect finite numbers in [1, NaN, 3, inf] and compute the mean of finite entries.

### Pandas (9–18)

9. Build a DataFrame with three employees, departments, hours and scores; display types, shape, head and stats.
10. Save it as CSV, JSON records and Excel to a new local folder. Re-read and verify row count.
11. Filter rows of the students table (Section 8) with score >= 80 and hours >= 4.
12. Sort by city ascending, score descending.
13. Compute count and mean score by city. Why do counts differ for size versus count if scores are missing?
14. Create a new city mean "city_avg" aligned to every student.
15. Left-merge orders and products; show unmatched orders using merge indicator; assert cardinality.
16. In a series [10, missing, 30, missing], compute missing count and median-fill for a descriptive table.
17. In a DataFrame with ids [1,2,2,3] and values [5,7,7,9], remove a verified copied id; confirm count.
18. Convert ["010","020","bad"] to nullable integers with invalid value as missing. Explain why ID strings should not be converted this way unless they truly have numeric meaning.

### Preprocessing and visualization (19–32)

19. Classify these: photos, relational table, JSON logs, customer comments; and variable types age, city, employee ID, ordered satisfaction.
20. Compute IQR fences manually for [2,3,4,5,6,7,30] and name flagged values.
21. Min-max scale [5,10,15]. Use same min/max on 20.
22. Explain whether standardization makes a skewed distribution normal.
23. Encode colors red/blue/green as one-hot. Then test unknown yellow with a train-only encoder.
24. Create a ratio feature with zero denominator for one example. Avoid a nonfinite infinity.
25. Use VarianceThreshold on a column of ones and a varying column.
26. Split 100 balanced labeled examples 60/20/20 and verify no overlap.
27. Fit a median imputer on [1,2,3,NaN]. Transform [1000,NaN]; prove median stays 2.
28. Explain leakage in both: scaling on all data before split; using the outcome date as an input for an earlier prediction.
29. Draw a histogram with fixed bins for [1,2,2,3,4,8]. Interpret it.
30. Draw a bar chart of class counts and explain why it is not a histogram.
31. Draw a scatter and group box plot for the toy table; write two observations and one limitation.
32. Plot a Pearson correlation heatmap of three numeric columns. Explain why a high absolute correlation is not causal evidence.

## 28. Practice solutions

Below are concise runnable reference answers, grouped by exercises. Many valid solutions exist.

```python
# 1–8
arr = np.zeros((3,4), dtype=np.float32)
print(arr.shape, arr.ndim, arr.size, arr.nbytes)
arr = np.arange(1,21).reshape(4,5)
print(arr[1:3,2:5])             # [[8,9,10],[13,14,15]]
print(arr[arr % 3 == 0])
m = np.array([[1,2,3],[4,5,6]])
print(m+[10,20,30])
print(m-m.mean(axis=1, keepdims=True))
v = np.arange(6)
print(v.shape, v[None,:].shape, v[:,None].shape,
      (v[:,None]+v[None,:]).shape)
p,q = np.array([1,2,3]),np.array([4,5,6])
print(p@q,p*q)                  # 32 vs [4,10,18]
v = np.array([1.,np.nan,3.,np.inf])
print(v[np.isfinite(v)].mean()) # 2
```

```python
# 9–10
employees = pd.DataFrame({"employee":["E1","E2","E3"],"dept":["IT","HR","IT"],
                          "hours":[4,5,3],"score":[90,80,75]})
print(employees.dtypes,employees.shape,employees.head(),employees.describe())
folder=Path("day04_exercise_files"); folder.mkdir(exist_ok=True)
employees.to_csv(folder/"employees.csv",index=False)
employees.to_json(folder/"employees.json",orient="records")
employees.to_excel(folder/"employees.xlsx",index=False)
assert len(pd.read_csv(folder/"employees.csv")) == 3
assert len(pd.read_json(folder/"employees.json")) == 3
assert len(pd.read_excel(folder/"employees.xlsx")) == 3
```

```python
# 11–18
print(students[(students["score"]>=80) & (students["hours"]>=4)])
print(students.sort_values(["city","score"],ascending=[True,False]))
print(students.groupby("city")["score"].agg(["size","count","mean"]))
print(students.assign(city_avg=students.groupby("city")["score"].transform("mean")))
joined=orders.merge(products,on="product_id",how="left",indicator=True,validate="many_to_one")
print(joined[joined["_merge"]=="left_only"])
s2=pd.Series([10.,np.nan,30.,np.nan])
print(s2.isna().sum(),s2.fillna(s2.median()))
known=pd.DataFrame({"id":[1,2,2,3],"value":[5,7,7,9]})
print(known.drop_duplicates("id"))
print(pd.to_numeric(pd.Series(["010","020","bad"]),errors="coerce").astype("Int64"))
```

19. Photos/comments: unstructured content; relational table: structured; JSON logs: typically semi-structured. Age: numeric age measurement (can be continuous or discretized by collection); city: nominal; employee ID: identifier; satisfaction: ordinal if order defined.

20. Q1=3.5, Q3=6.5, IQR=3, fences −1 and 11; flag 30. Investigate instead of automatically deleting.

21. Min=5, max=15, scaled values [0,.5,1]; new 20 transforms to 1.5.

22. No: centering and rescaling are affine transformations, preserving distribution shape (up to scale/direction); they do not remove skewness.

```python
# 23–25
encoder=dense_onehot(handle_unknown="ignore").fit(pd.DataFrame({"color":["red","blue","green"]}))
print(encoder.get_feature_names_out())
print(encoder.transform(pd.DataFrame({"color":["yellow","red"]})))
numerator=np.array([2.,4.,6.]); denominator=np.array([1.,0.,2.])
out=np.full(3,np.nan)
np.divide(numerator,denominator,where=denominator!=0,out=out)
print(out)
f=pd.DataFrame({"constant":[1,1,1],"varying":[1,2,3]})
print(f.columns[VarianceThreshold().fit(f).get_support()])
```

```python
# 26–27
idx=np.arange(100); yy=np.repeat([0,1],50)
tr,hold=train_test_split(idx,test_size=.4,stratify=yy,random_state=42)
va,te=train_test_split(hold,test_size=.5,stratify=yy[hold],random_state=42)
assert (len(tr),len(va),len(te)) == (60,20,20)
assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
im=SimpleImputer(strategy="median").fit([[1.],[2.],[3.],[np.nan]])
print(im.transform([[1000.],[np.nan]]).ravel(),im.statistics_)
```

28. Scaling before split exposes the test distribution to training decisions. The outcome date might not exist at prediction time, so using it creates target/temporal leakage. Use only training fit statistics and features known at the cutoff.

```python
# 29–32
fig,ax=plt.subplots()
ax.hist([1,2,2,3,4,8],bins=[0,2,4,6,8,10],edgecolor="white")
ax.set(xlabel="Value",ylabel="Count",title="Numeric distribution")
plt.show()
fig,ax=plt.subplots()
plot_data["group"].value_counts().sort_index().plot.bar(ax=ax,color="#0f766e")
ax.set(xlabel="Class",ylabel="Count",title="Class counts")
plt.show()
fig,axes=plt.subplots(1,2,figsize=(10,4))
sns.scatterplot(data=plot_data,x="length",y="width",hue="group",ax=axes[0])
sns.boxplot(data=plot_data,x="group",y="length",ax=axes[1],color="#60a5fa")
fig.tight_layout(); plt.show()
fig,ax=plt.subplots()
c=plot_data.assign(area_proxy=plot_data["length"]*plot_data["width"])
sns.heatmap(c[["length","width","area_proxy"]].corr(),annot=True,center=0,
            vmin=-1,vmax=1,cmap="vlag",ax=ax)
plt.show()
```

29. Most points are low to middle, few in upper bins, a possible right tail. Very small sample and bin choice matter. 30. The bar chart shows discrete labels; histogram shows adjacent numerical intervals. 31. Toy length and width generally increase together, and group C has higher observed lengths than A/B. Limitation: only ten invented points; no population inference. 32. Area proxy is mathematically constructed using length and width, so strong associations are unsurprising. Correlation does not establish causal relationships.

---

## 29. Interview and viva revision — short answers

| Question | Short answer |
|---|---|
| 1. What is a NumPy ndarray? | Typed n-dimensional array supporting numeric operations. |
| 2. Shape vs ndim vs size? | Axis lengths vs number of axes vs total elements. |
| 3. (5,) vs (5,1)? | One-dimensional vector vs 2-D single-column matrix. |
| 4. How does negative indexing work? | Counts positions from end. |
| 5. What does slicing stop mean? | Stop index excluded in NumPy/Python. |
| 6. View vs copy? | View shares underlying data; copy is independent. |
| 7. Boolean vs fancy indexing? | Mask selects by truth; integer index arrays choose positions. |
| 8. Broadcasting conditions? | Right-align shapes; axes equal or size 1 (or leading implicit 1). |
| 9. Why vectorize? | More concise array operations and often compiled loops. |
| 10. Does np.vectorize make Python code compiled? | No, generally convenience. |
| 11. reshape vs transpose? | Reorganize dimensions vs reorder axes. |
| 12. concatenate vs stack? | Existing axis vs new axis. |
| 13. * vs @? | Elementwise vs matrix product for ndarray. |
| 14. axis=0 mean? | Reduce row axis, get means per column in 2-D. |
| 15. np.std and pd.Series.std defaults? | Usually ddof=0 vs ddof=1. |
| 16. Why use isna? | Missing markers cannot reliably be detected by equality. |
| 17. Series vs DataFrame? | Labeled 1-D data vs labeled table. |
| 18. loc vs iloc? | Label-based vs positional selection. |
| 19. How does Pandas align Series? | By index labels in many operations. |
| 20. Why preserve ID dtype as string? | Meaning and leading zeros; no invented arithmetic. |
| 21. read_csv vs read_json? | Different file structures and parser options. |
| 22. Excel engine? | openpyxl commonly used for XLSX. |
| 23. Boolean filtering syntax? | Parenthesized conditions with &, \|, ~. |
| 24. Sort vs filter? | Rearrange vs subset rows. |
| 25. Groupby concept? | Split, apply, combine. |
| 26. count vs size? | Nonmissing value count vs all rows. |
| 27. agg vs transform? | Reduced summary vs output aligned to original rows. |
| 28. Inner vs left join? | Matching keys only vs preserve left rows. |
| 29. What is many-to-many explosion? | Product of row counts for each matched key. |
| 30. How do you audit join coverage? | indicator, key uniqueness, validate and row counts. |
| 31. merge vs concat? | Match keys vs concatenate aligned axes. |
| 32. Missing vs zero? | Unknown/not recorded vs known numeric zero. |
| 33. MCAR/MAR/MNAR? | Different assumptions about missingness mechanism. |
| 34. Mean or median imputation? | Median robust to extremes; both introduce assumptions. |
| 35. Exact duplicates vs repeated IDs? | Row equality vs same entity/key, potentially valid repeated events. |
| 36. Structured vs unstructured? | Explicit tabular schema vs content without a predefined row/column structure. |
| 37. Purpose of EDA? | Understand distributions, integrity, relationships and generate questions. |
| 38. Univariate vs bivariate? | One variable vs relationship between two. |
| 39. IQR? | Q3−Q1; middle 50% spread. |
| 40. Are outliers always wrong? | No, they can be real and important. |
| 41. Why one-hot encode? | Represent nominal categories without false order. |
| 42. LabelEncoder for features? | Generally no; intended for target labels. |
| 43. Ordinal encoding risks? | Implies order and possibly spacing; use only meaningful order. |
| 44. Unknown category after fit? | Apply deliberate unknown policy; monitor. |
| 45. Min–max vs standardization? | Train extrema/range vs train center and SD. |
| 46. Does StandardScaler remove outliers? | No. |
| 47. Can min-max result exceed 1? | Yes for new values beyond training max unless clipped. |
| 48. RobustScaler? | Uses median and quantiles. |
| 49. Unit norm scaling? | Adjust each nonzero sample vector to chosen norm. |
| 50. Feature engineering vs selection? | Create representations vs choose subset. |
| 51. PCA vs selection? | PCA builds components; selection retains columns. |
| 52. Why avoid identifier as input? | May memorize entities or proxies, and not generalize. |
| 53. What is data leakage? | Information unavailable at prediction enters model development. |
| 54. Fit vs transform? | Estimate parameters vs apply frozen transformation. |
| 55. Why split before learned preprocessing? | Avoid held-out distribution or label information. |
| 56. Train vs validation vs test? | Learn vs tune vs final independent evaluation. |
| 57. Stratification? | Approximate class proportion preservation. |
| 58. When group split? | Related records/entities must not cross partitions. |
| 59. When chronological split? | Predicting future data; preserve availability order. |
| 60. Histogram vs bar? | Numeric intervals vs discrete categories/aggregates. |
| 61. Box plot whiskers? | Usually farthest in-fence points, not fence values themselves. |
| 62. Pearson vs Spearman? | Linear vs rank-monotonic association. |
| 63. Does correlation imply causation? | No. |
| 64. Data quality checks? | Validity, missingness, uniqueness, consistency, integrity, provenance, coverage. |
| 65. Does removing names ensure anonymity? | No; other fields can link records. |
| 66. How can notebook outputs expose data? | Stored cell outputs and Git history retain printed data/secrets. |
| 67. Why log cleaning? | Reproducibility, accountability and auditability. |
| 68. Why not always remove high-correlation features? | Redundancy and predictive usefulness depend on task/model/validation. |
| 69. Why a fixed random seed? | Reproducibility, not representativeness. |
| 70. Why no accuracy in today's project? | It prepares data; no trained/finally evaluated classifier yet. |

---

## 30. Day 4 self-assessment (40 marks)

Attempt closed-notes first. Suggested mastery target ≥32/40; revisit any error even if total is high.

| Question | Marks |
|---|---:|
| Define feature, target, sample, schema; name correct granularity in Iris. | 4 |
| Explain and calculate broadcasting (2,3)+(3,) with example. Explain shape (2,1)+(3,). | 4 |
| Demonstrate filtering with two conditions and groupwise mean in Pandas. | 4 |
| Given left table 3 rows with keys [1,2,2] and right keys [2,2], count matched inner rows and discuss validation. | 3 |
| Explain MCAR/MAR/MNAR, median imputation and its limitations. | 4 |
| Compute IQR fences for [2,3,4,5,6,7,30]; decide what to do. | 4 |
| Compare one-hot, ordinal, min–max, standardization. | 4 |
| Design leakage-safe train/val/test workflow and group/time adaptations. | 5 |
| Choose chart for distribution, class count, two numeric variables, group spread and many correlations. | 4 |
| Describe two quality checks and two privacy safeguards. | 4 |

**Marking guide:** Award 1 per distinct correct definition or justified step, up to the marks. For join question: 2 matching left rows × 2 right rows = 4 output rows; expected many-to-one validation would fail because right key repeats. For IQR: 3.5, 6.5, IQR=3, fences −1 and 11; flag 30 and investigate. For split: fixed validity rules, proper split, fit transforms on train, apply same mapping to held-out, preserve group/time and reserve test. Use Section 29 for remaining answers.

---

## 31. GitHub repository and notebook hygiene

Suggested organization:

```text
AI-Learning-Journey-2027/
├── Day-01/
├── Day-02/
├── Day-03/
└── Day-04/
    ├── Day-04-Data-Science-and-Data-Preprocessing.md
    ├── 01_exploratory_data_analysis.ipynb
    ├── requirements.txt           (optional, your environment snapshot)
    └── day04_outputs/             (optional generated public practice files)
```

Copy the supplied files into your own repository. Do not commit a virtual environment, credentials, private raw data, generated cache folders, or huge intermediate outputs. Add a `.gitignore` such as:

```gitignore
.venv/
__pycache__/
.ipynb_checkpoints/
.env
.env.*
day04_demo_files/
day04_exercise_files/
day04_outputs/
```

Only remove the output-folder ignore rule if you intentionally wish to version the public, documented outputs. Review the notebook output before pushing. Then, from repository root:

```bash
git status
git add Day-04/Day-04-Data-Science-and-Data-Preprocessing.md Day-04/01_exploratory_data_analysis.ipynb
git diff --cached --stat
git commit -m "Day 04: Data science, preprocessing and Iris EDA"
git push
```

If remote is not configured, follow Day 1 GitHub setup first. The notebook and notes are supplied as files, not pushed automatically. GitHub renders Markdown, many Mermaid diagrams and notebooks; if a particular renderer does not render a math or Mermaid block, inspect the source or open it in VS Code/Jupyter.

---

## 32. Mastery checklist and next steps

- [ ] Explain array shape, slicing, axes, broadcasting, vectorization, reshaping and numerical operations without notes.
- [ ] Create a Pandas DataFrame and read/write CSV, JSON and Excel.
- [ ] Filter, sort, group, aggregate, merge, validate matches and detect duplicate/missing data.
- [ ] Distinguish structured/unstructured and types of variables.
- [ ] Explain EDA, IQR and z-score flags, encoding, scaling, engineering and selection.
- [ ] Explain leakage with at least three examples.
- [ ] Split independent observations properly or explain why groups/time require a different procedure.
- [ ] Explain how preprocessing fit is limited to training.
- [ ] Read every required chart aloud and state limits.
- [ ] Finish the Iris notebook and all exercises, including notebook assertions.
- [ ] Record software versions and commit clean notes and code.
- [ ] Answer viva questions, take assessment and note weak areas.

Do not jump to ML models if you cannot explain what your features represent or why your train/test sets are independent. A trustworthy pipeline is part of the model. Your next lessons can reuse the preprocessing concepts for supervised learning, evaluation and production workflows.

### Official references and further reading

The explanations and examples in these notes are original instructional examples. Consult the documentation corresponding to your installed version. The Iris source is attributed here and in the notebook.

- NumPy quickstart: https://numpy.org/doc/stable/user/quickstart.html
- NumPy broadcasting: https://numpy.org/doc/stable/user/basics.broadcasting.html
- NumPy indexing: https://numpy.org/doc/stable/user/basics.indexing.html
- Pandas User Guide: https://pandas.pydata.org/docs/user_guide/index.html
- Pandas I/O: https://pandas.pydata.org/docs/user_guide/io.html
- Pandas merging: https://pandas.pydata.org/docs/user_guide/merging.html
- Pandas missing data: https://pandas.pydata.org/docs/user_guide/missing_data.html
- Pandas groupby: https://pandas.pydata.org/docs/user_guide/groupby.html
- Scikit-learn Iris loader: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
- Scikit-learn toy datasets: https://scikit-learn.org/stable/datasets/toy_dataset.html
- UCI Iris dataset (original repository variant): https://archive.ics.uci.edu/dataset/53/iris
- Scikit-learn preprocessing: https://scikit-learn.org/stable/modules/preprocessing.html
- Scikit-learn feature selection: https://scikit-learn.org/stable/modules/feature_selection.html
- Scikit-learn common pitfalls and leakage: https://scikit-learn.org/stable/common_pitfalls.html
- Scikit-learn cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- Matplotlib plot types: https://matplotlib.org/stable/plot_types/index.html
- Seaborn tutorial: https://seaborn.pydata.org/tutorial.html
- JupyterLab documentation: https://jupyterlab.readthedocs.io/en/stable/
- GitHub Markdown guide: https://docs.github.com/en/get-started/writing-on-github

**End of Day 04.**
