# Project AI 2027 — Day 03: Mathematics and Statistics for AI

**Planned lesson:** Sunday, 3 January 2027  
**Level:** Absolute beginner → mathematical foundations for practical AI engineering  
**Prerequisites:** Day 1 Python basics and Day 2 functions, imports and testing.  
**Deliverable:** `mathematics_for_ai.ipynb` (worked examples, graphs, four core practical labs, practice questions and solutions).  
**Goal:** Understand how computers represent data numerically, optimize model parameters, describe uncertainty and evaluate statistical evidence.

> **Study rule:** We will not memorize formulas blindly. First visualize the idea, understand every symbol, solve a small example by hand, implement it in Python, check the answer, and connect it to an AI application. Mathematics is a language for describing patterns, not an obstacle.

---

## Contents

- [0. Prerequisites and setup](#0-prerequisites-and-setup)
- [Mathematics concept map](#mathematics-concept-map)
- [1. Scalars, vectors, matrices and tensors](#1-scalars-vectors-matrices-and-tensors)
- [2. Dot product](#2-dot-product)
- [3. Matrix multiplication](#3-matrix-multiplication)
- [4. Transpose and inverse](#4-transpose-and-inverse)
- [5. Norms and vector distances](#5-norms-and-vector-distances)
- [6. Eigenvalues and eigenvectors](#6-eigenvalues-and-eigenvectors)
- [7. Cosine similarity](#7-cosine-similarity)
- [8. Functions and derivatives](#8-functions-and-derivatives)
- [9. Partial derivatives](#9-partial-derivatives)
- [10. Chain rule](#10-chain-rule)
- [11. Gradients](#11-gradients)
- [12. Loss functions](#12-loss-functions)
- [13. Gradient descent](#13-gradient-descent)
- [14. Learning rate](#14-learning-rate)
- [15. Mean, median and mode](#15-mean-median-and-mode)
- [16. Variance and standard deviation](#16-variance-and-standard-deviation)
- [17. Conditional probability](#17-conditional-probability)
- [18. Bayes' theorem](#18-bayes-theorem)
- [19. Probability distributions](#19-probability-distributions)
- [20. Normal distribution](#20-normal-distribution)
- [21. Sampling](#21-sampling)
- [22. Correlation and covariance](#22-correlation-and-covariance)
- [23. Hypothesis testing fundamentals](#23-hypothesis-testing-fundamentals)
- [24. Four practical assignments](#24-four-practical-assignments)
- [25. Independent practice and solutions](#25-independent-practice-and-solutions)
- [26. Interview questions, revision and assessment](#26-interview-questions-revision-and-assessment)
- [27. GitHub deliverable and references](#27-github-deliverable-and-references)

## 0. Prerequisites and setup

### 0.1 Today's software

| Tool/library | Why we use it | Required |
|---|---|---|
| Python 3.12 or compatible Python 3 | Execute examples | Yes |
| VS Code + Python/Jupyter extensions | Local coding and notebooks | Recommended |
| JupyterLab + ipykernel | Run the companion notebook locally | Yes if using local notebook interface |
| NumPy (import numpy as np) | Arrays, vectors, matrices, numeric operations | Yes |
| Matplotlib (import matplotlib.pyplot as plt) | Draw readable mathematical plots | Yes |
| SciPy (from scipy import stats) | Probability functions and statistical hypothesis tests | Yes for statistics section |
| SymPy | Symbolic differentiation and algebra | Optional, not needed for supplied notebook |
| math, statistics | Standard-library mathematics | Included with Python |
| Git and GitHub | Version learning files | Required for uploading |
| Google Colab | Online alternative to local setup | Optional |

You do not need GPU, CUDA, an AI model, API credentials, Docker, paid services or an ML framework. Basic numerical operations work on CPU. After downloading packages, the notebook can run offline; it uses only synthetic teaching data.

### 0.2 Install libraries in your existing environment

Open terminal in your learning repository, then activate the virtual environment used on Days 1–2. Create `.venv` only if you haven't already created one.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Installation (requires internet unless packages are cached):

```bash
python --version
python -m pip install numpy matplotlib scipy jupyterlab ipykernel
```

Optional symbolic computation:

```bash
python -m pip install sympy
```

Use `py` on Windows or `python3` on macOS/Linux for the initial interpreter command if `python` is unavailable. Do not install standard-library modules math/statistics with pip.

Verify the environment:

```python
import sys
import numpy as np
import scipy
import matplotlib

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)
print(np.array([1, 2, 3]) * 2)
```

Exact versions depend on your installation. Last line should be [2 4 6]. Select the corresponding interpreter/kernel in VS Code. Open `mathematics_for_ai.ipynb` and execute cells in order using Shift+Enter. For browser alternative, upload the notebook to Colab, select CPU runtime, install missing packages if necessary and save your own copy.

### 0.3 Knowledge prerequisites from Days 1 and 2

- Variables, int/float, arithmetic operators and comparisons.
- Lists, nested lists, comprehensions and for loops.
- Functions, parameters, return, imports and error handling.
- Testing a small example using expected outputs and assertions.

Mathematics foundations from zero:

| Concept | Baby explanation | Example |
|---|---|---|
| Natural/whole numbers | Counting values; whole numbers include zero | 0, 1, 2, 3 |
| Integers | Whole numbers with sign | -3, 0, 7 |
| Fractions | Parts of a whole | 1/4 = 0.25 |
| Real numbers | Points along number line, including rational/irrational | -2, 0.5, √2 |
| Variable | Symbol standing for varying value | x |
| Constant | Value held fixed in a context | 3 in 2x+3 |
| Equation | Statement that two expressions are equal | 2x+3=7 |
| Inequality | Comparison of quantities | x ≥ 0 |
| Exponent | Repeated multiplication for positive integers | 2³=8 |
| Square root | Nonnegative number whose square gives input | √9=3 |
| Absolute value | Distance from zero | &#124;-5&#124;=5 |
| Summation | Add terms (sigma symbol Σ) | Σ from i=1 to 3 of i = 6 |
| Product | Multiply terms (Π) | 1×2×3=6 |
| Percentage | Per hundred | 25%=0.25 |
| Ratio | Compare quantities by division | 2/5=0.4 |
| Coordinates | Numbers identifying position | (3,4) on x-y plane |
| Function | Each allowed input has exactly one assigned output | f(x)=2x+1 |

**Symbols you'll see today**

| Symbol | Read as |
|---|---|
| x, y, z | variables or coordinates |
| a, b, c, w | constants, coefficients or model parameters |
| vector x (bold x) | ordered coordinates/features |
| A, B, X | matrices |
| n, N | number of values or observations |
| i, j | indices |
| μ (mu) | population mean |
| x̄ (x bar) | sample mean |
| σ² (sigma squared) | population variance |
| σ (sigma) | population standard deviation |
| s², s | sample variance and sample standard deviation |
| λ (lambda) | eigenvalue in linear algebra |
| η (eta) | learning rate |
| ∂ | partial derivative symbol |
| ∇ (nabla) | gradient operator |
| θ (theta) | parameter, angle or set of parameters depending on context |
| ≈ | approximately equal |
| ∈ | belongs to |
| ℝ | real numbers |
| P(A) | probability of event A |

**Algebra recap:** Solve 2x+3=7 by subtracting 3 from both sides (2x=4), then dividing by 2 (x=2). To rearrange equations, use the same valid operation on both sides. Division by zero is not allowed.

```python
import math

print(2**3)
print(math.sqrt(9))
print(abs(-5))
print(sum([1, 2, 3]))
print(25/100)
```

Output: 8; 3.0; 5; 6; 0.25.

### 0.4 Why mathematics matters for AI

| Branch | Question it answers | AI use |
|---|---|---|
| Linear algebra | How do we store and transform numbers? | Features, embeddings, neural layers, attention |
| Calculus | How does output change when input changes? | Derivatives and backpropagation |
| Optimization | How can model parameters reduce error? | Gradient descent |
| Probability | How do we represent uncertainty? | Predictions, language-token distributions |
| Statistics | What can data tell us, and how uncertain are conclusions? | Evaluation, experiments, data quality |

### 0.5 Study schedule

| Session | Focused time |
|---|---:|
| Setup, notation and algebra recap | 30 min |
| Scalars through matrix operations | 1 h 15 min |
| Norms, eigensystems and similarity | 1 h |
| Derivatives, partials, chain rule and gradients | 1 h 15 min |
| Loss functions, gradient descent and learning rate | 1 h |
| Descriptive statistics and probability | 1 h 15 min |
| Distributions, sampling, association and testing | 1 h |
| Practical labs, assessment, GitHub | 45 min |
| **Total** | **8 h** |

This is a target, not a deadline. Give the mathematical examples and coding labs more time if needed.

---

## Mathematics concept map

The supplied GitHub Mermaid viewing link did not expose its source diagram. This original Mermaid map reconstructs the curriculum using all listed topics and highlights how they fit together. GitHub renders the fenced Mermaid source in Markdown.

```mermaid
flowchart TD
    M["Mathematics for AI Engineering"]
    M --> LA["Linear Algebra"]
    M --> CO["Calculus and Optimization"]
    M --> PS["Probability and Statistics"]
    LA --> T["Scalars, vectors, matrices, tensors"]
    T --> DP["Dot product"]
    DP --> MM["Matrix multiplication"]
    T --> TI["Transpose and inverse"]
    T --> ND["Norms and vector distances"]
    MM --> EV["Eigenvalues and eigenvectors"]
    DP --> CS["Cosine similarity"]
    ND --> CS
    MM --> NN["Neural layers and tensor computations"]
    EV --> PCA["PCA and data transformations"]
    CS --> RAG["Embeddings and semantic search"]
    CO --> FD["Functions and derivatives"]
    FD --> PD["Partial derivatives"]
    FD --> CR["Chain rule"]
    PD --> G["Gradients"]
    CR --> BP["Backpropagation"]
    CO --> L["Loss functions"]
    L --> GD["Gradient descent"]
    G --> GD
    GD --> LR["Learning rate"]
    LR --> TR["Model training and convergence"]
    BP --> G
    PS --> DS["Mean, median, mode"]
    DS --> VS["Variance and standard deviation"]
    PS --> CP["Conditional probability"]
    CP --> B["Bayes theorem"]
    PS --> D["Probability distributions"]
    D --> N["Normal distribution"]
    D --> S["Sampling"]
    VS --> CC["Correlation and covariance"]
    S --> HT["Hypothesis testing"]
    N --> HT
    B --> PR["Prediction under uncertainty"]
    CC --> EDA["Data analysis and feature relationships"]
    HT --> E["Experiment and model evaluation"]
    TR --> E
    NN --> PR
    classDef core fill:#234b70,color:#fff,stroke:#16354f
    class M,LA,CO,PS core
```

Text fallback for notebook viewers without Mermaid support:

```text
LINEAR ALGEBRA           CALCULUS/OPTIMIZATION          PROBABILITY/STATISTICS
Represent data           Describe change               Describe uncertainty
  -> vectors/matrices      -> derivatives/gradient       -> distributions
  -> matrix products       -> loss and chain rule         -> sampling
  -> norms/similarity      -> gradient descent           -> summary/evaluation
  -> eigensystems/PCA      -> tune learning rate         -> hypothesis tests
          |                         |                              |
          +-------------------------+------------------------------+
                                    |
                       BUILD, TRAIN AND EVALUATE AI
```

---

# PART A — LINEAR ALGEBRA

## 1. Scalars, vectors, matrices and tensors

### 1.1 Scalars

Baby analogy: one number describes one thing. Temperature = 25, age = 22, loss = 0.35.

A scalar is a single value (usually a real number in basic AI mathematics; complex scalars also exist). It has no array axes. Common examples: learning rate η, loss, bias of one neuron.

### 1.2 Vectors

Imagine a point on a map described by two coordinates. A vector stores an ordered list of components. In geometry a vector can represent displacement/direction and length; in ML it often represents features or an embedding.

A simple learner feature vector: [hours_studied, exercises_solved, prior_score] = [8, 15, 80]. This is a 3-dimensional feature representation.

```text
2-D vector [3, 4]:
      y
      ^
    4 |      * (3,4)
      |     /
      |    /  length = 5
      |   /
      |  /
    0 +--------------> x
         0    3
```

A column vector convention:

$$
\mathbf{x} = \begin{bmatrix}3\\4\end{bmatrix}
$$

A row vector is written [3, 4]. NumPy's ordinary 1-D ndarray has shape (2,), neither explicitly row nor column. Use reshape(1, -1) for row, reshape(-1, 1) for column when required.

### 1.3 Matrices

Imagine a table. Rows correspond to observations; columns correspond to features (common ML convention, not the only convention).

$$
X=\begin{bmatrix}2&1&5\\4&3&7\end{bmatrix}
$$

This matrix has 2 rows and 3 columns, shape 2 × 3. Entry X_12 (mathematical 1-based indexing) equals 1; in Python X[0, 1] also equals 1 because indexing starts at 0.

Example: an image represented as grayscale pixel intensities is a 2-D array. An input batch X shaped (number_of_examples, number_of_features) is a matrix.

### 1.4 Tensors

In practical deep learning, a tensor is a multidimensional numeric array. Strict mathematical tensors have additional transformation rules; here we use the array-oriented ML meaning.

| Entity | Example | Shape | Number of array axes |
|---|---|---|---:|
| Scalar | 5 | () | 0 |
| Vector | [2,3,4] | (3,) | 1 |
| Matrix | [[1,2],[3,4]] | (2,2) | 2 |
| Color image tensor | height × width × channels | (224,224,3) | 3 |
| Batch of images | batch × height × width × channels | (32,224,224,3) | 4 |
| Language-model embedding batch | batch × sequence × embedding dimension | (8,128,768) | 3 |

Some DL systems use channels-before-spatial axes, e.g. (batch, channels, height, width). Always confirm the layout required by your library/model. Tensor order (number of axes) and matrix rank (number of independent directions) are different concepts.

### 1.5 NumPy arrays — setup and shape

```python
import numpy as np

scalar = np.array(5)
vector = np.array([3, 4])
matrix = np.array([[1, 2, 3], [4, 5, 6]])
tensor = np.zeros((2, 3, 4), dtype=np.float64)

for name, arr in [("scalar", scalar), ("vector", vector), ("matrix", matrix), ("tensor", tensor)]:
    print(name, "shape:", arr.shape, "axes:", arr.ndim, "items:", arr.size)
print("Tensor dtype:", tensor.dtype)
```

Expected:

```text
scalar shape: () axes: 0 items: 1
vector shape: (2,) axes: 1 items: 2
matrix shape: (2, 3) axes: 2 items: 6
tensor shape: (2, 3, 4) axes: 3 items: 24
Tensor dtype: float64
```

- np.array creates an ndarray from compatible data.
- shape is a tuple of axis lengths.
- ndim is number of axes.
- size is total number of elements.
- dtype describes element type; float64 stores a double-precision floating-point number.
- NumPy arrays normally store homogeneous dtype data and support fast vectorized numerical operations.
- Unlike Python's arbitrary-precision int, many NumPy integer dtypes have fixed ranges; overflow can occur.
- Float calculations may have small rounding differences. Compare using np.isclose or np.allclose where appropriate.

### 1.6 Creation, indexing and reshape

```python
import numpy as np

a = np.arange(1, 7).reshape(2, 3)
print(a)
print("First row:", a[0, :])
print("Second column:", a[:, 1])
print("Last value:", a[-1, -1])
print("Identity matrix:", np.eye(2))
print("Ones:", np.ones((2, 2)))
print("Evenly spaced:", np.linspace(0, 1, 5))
```

Output: a = [[1,2,3],[4,5,6]]; first row [1 2 3]; second column [2 5]; last value 6; identity [[1,0],[0,1]], ones matrix, linspace [0.,0.25,0.5,0.75,1.].

reshape changes axis sizes while keeping element count constant; -1 infers one axis. Views may share memory with the original; copy() makes a new array. Basic slicing commonly returns views; advanced indexing commonly returns copies.

```python
import numpy as np

a = np.array([1, 2, 3])
view = a[:2]
view[0] = 99
print(a)
copy = a.copy()
copy[0] = 7
print(a, copy)
```

Output: [99 2 3]; [99 2 3] [7 2 3]. Think about mutability from Day 1.

### 1.7 Element-wise operations vs broadcasting

```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(a + b, a - b, a * b)
print(2 * a, a ** 2)
print(np.sum(a), np.mean(a))
```

Outputs: [5 7 9], [-3 -3 -3], [4 10 18]; [2 4 6], [1 4 9]; 6, 2.0. Python lists would concatenate with + or repeat with an integer multiplier, not perform these elementwise numerical operations.

Broadcasting applies compatible shapes automatically. Compare trailing axis lengths: compatible if equal or one is 1. Missing leading axes act as length 1. Example:

```python
import numpy as np

X = np.array([[2, 4, 6], [1, 3, 5]])
bias = np.array([10, 20, 30])
print(X + bias)
print("Column sums:", X.sum(axis=0))
print("Row sums:", X.sum(axis=1))
```

Output:
```text
[[12 24 36]
 [11 23 35]]
Column sums: [3 7 11]
Row sums: [12 9]
```

The axis argument identifies which axis is reduced; axis=0 collapses row axis, giving one value per column. Incompatible shapes error; confirm shape instead of relying blindly on broadcasting.

**AI link:** a batch of hidden representations can add one bias vector across all examples using broadcasting.

## 2. Dot product

### 2.1 Baby explanation

You buy 2 apples costing 4 each and 3 bananas costing 1 each. Multiply matching quantities and prices, then add. Total = 2×4 + 3×1 = 11.

A dot product of two equally sized real vectors multiplies matching coordinates then sums. It returns a scalar.

$$
\mathbf{a}\cdot\mathbf{b}=\sum_{i=1}^{n} a_i b_i
$$

For a = [2,3], b = [4,1]:

$$
2(4)+3(1)=8+3=11
$$

### 2.2 Geometric meaning

For nonzero real vectors:

$$
\mathbf{a}\cdot\mathbf{b}=\|\mathbf{a}\|_2\|\mathbf{b}\|_2\cos\theta
$$

- Positive: smaller than 90° angle (some directional alignment).
- Zero: perpendicular/orthogonal if both nonzero.
- Negative: angle larger than 90°.
- A zero vector has dot product zero with all vectors but no defined direction/angle.

Dot product is symmetric for real vectors, distributive over addition, and linear in each argument. For complex vectors the usual Hermitian inner product conjugates one operand; today's examples are real.

```python
import numpy as np

a = np.array([2, 3])
b = np.array([4, 1])
manual = sum(x*y for x,y in zip(a, b))
print(manual, np.dot(a, b), a @ b)
print(np.dot([1, 0], [0, 1]))
assert manual == 11
```

Output: 11 11 11; 0. zip silently truncates mismatched lengths in ordinary use, so manually validate equal shape before multiplying outside this controlled example. np.dot and @ differ for some higher-dimensional inputs; for two 1-D real vectors both perform the same ordinary dot product.

### 2.3 AI example — weighted feature score

$$
z=\mathbf{w}\cdot\mathbf{x}+b
$$

Given normalized input x=[0.5, 1.0, 0.2], weights w=[2, -1, 3], bias b=0.4:

z = 2×0.5 − 1×1.0 + 3×0.2 + 0.4 = 1.0.

```python
import numpy as np

x = np.array([0.5, 1.0, 0.2])
w = np.array([2.0, -1.0, 3.0])
b = 0.4
z = x @ w + b
print(round(float(z), 4))
```

Output: 1.0. This computes an affine score, not a trained predictor yet. Neural network layers perform many weighted sums, followed by nonlinear activations.

## 3. Matrix multiplication

### 3.1 Rule of shapes

For A shaped (m,n), B shaped (n,p), product AB has shape (m,p). Inner dimensions must match; outer dimensions survive.

```text
(m × n) @ (n × p) -> (m × p)
      ^     ^
      must match
```

Each output position (i,j) is dot product of row i from left matrix and column j from right matrix:

$$
C_{ij}=\sum_{k=1}^n A_{ik}B_{kj}
$$

### 3.2 Solve by hand

$$
A=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},\quad
B=\begin{bmatrix}7&8\\9&10\\11&12\end{bmatrix}
$$

A: 2×3, B: 3×2, C: 2×2.

- C11 = 1×7 + 2×9 + 3×11 = 58.
- C12 = 1×8 + 2×10 + 3×12 = 64.
- C21 = 4×7 + 5×9 + 6×11 = 139.
- C22 = 4×8 + 5×10 + 6×12 = 154.

$$
AB=\begin{bmatrix}58&64\\139&154\end{bmatrix}
$$

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[7, 8], [9, 10], [11, 12]])
C = A @ B
print(C)
print(C.shape)
assert np.array_equal(C, [[58, 64], [139, 154]])
```

Output: above matrix, shape (2,2). `np.matmul(A,B)` is another way to compute ordinary matrix multiplication.

### 3.3 Implement with loops

```python
def matmul_manual(A, B):
    """Small nonempty rectangular real-valued matrices."""
    if not A or not B or not A[0] or not B[0]:
        raise ValueError("nonempty matrices required")
    m, n, p = len(A), len(A[0]), len(B[0])
    if len(B) != n or any(len(row) != n for row in A) or any(len(row) != p for row in B):
        raise ValueError("incompatible or ragged matrix shapes")
    return [[sum(A[i][k]*B[k][j] for k in range(n))
             for j in range(p)] for i in range(m)]

print(matmul_manual([[1,2,3],[4,5,6]], [[7,8],[9,10],[11,12]]))
```

Output: [[58, 64], [139, 154]]. The implementation explicitly calculates the dot product for each output cell. Native NumPy uses optimized implementations for real workloads.

### 3.4 Elementwise multiplication is different

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[2, 0], [1, 3]])
print("Elementwise:", A * B)
print("Matrix product:", A @ B)
print("Reverse product:", B @ A)
```

Results:
- A*B = [[2,0],[3,12]]
- A@B = [[4,6],[10,12]]
- B@A = [[2,4],[10,14]]

Matrix multiplication generally is **not commutative**: AB needn't equal BA (sometimes reverse shape not even valid). It is associative and distributes over addition when dimensions fit. Multiplying by an identity matrix of compatible size leaves entries unchanged.

### 3.5 AI example: dense layer for a batch

X = 3 learners × 2 features, W = 2 input features × 2 output units, bias length 2.

```python
import numpy as np

X = np.array([[1., 2.], [2., 1.], [3., 0.]])
W = np.array([[0.5, 1.0], [1.5, -0.5]])
b = np.array([0.1, 0.2])
Z = X @ W + b
print(Z)
print("Output shape:", Z.shape)
```

Output: [[3.6,0.2],[2.6,1.7],[1.6,3.2]], shape (3,2). Each row represents a separate example; each column a different output unit. Later neural-network frameworks handle these operations efficiently in batches.

### 3.6 Matrix-vector product as transformation

A vector [1,2] multiplied by diagonal matrix [[2,0],[0,3]] gives [2,6]. The matrix scales x by 2 and y by 3. Rotation, reflection, projection and many other linear transformations are expressed as matrix multiplication. Affine transformations add offsets.

## 4. Transpose and inverse

### 4.1 Transpose — swap rows and columns

$$
A=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},
\quad A^T=\begin{bmatrix}1&4\\2&5\\3&6\end{bmatrix}
$$

A is 2×3, A transpose is 3×2. Element (i,j) becomes (j,i).

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
print(A.T)
v = np.array([1, 2, 3])
print(v.shape, v.T.shape, v.reshape(-1, 1).shape)
```

Output: [[1,4],[2,5],[3,6]]; (3,) (3,) (3,1). Transpose of ordinary 1-D array does not create a column. For a tensor, np.transpose allows explicit axis permutation; A.T reverses axis order by default. A transpose may be a view.

Properties (where shapes valid):
- (A^T)^T = A.
- (AB)^T = B^T A^T.
- A symmetric real matrix satisfies A=A^T.

### 4.2 Identity matrix and inverse

Identity I is matrix equivalent of multiplication by 1, ones on main diagonal and zeros elsewhere.

$$
I_2=\begin{bmatrix}1&0\\0&1\end{bmatrix}
$$

If A is a nonsingular square matrix, inverse A^{-1} satisfies A A^{-1}=A^{-1} A=I. It undoes the linear transformation. Inverse isn't element-by-element reciprocal.

For 2×2 matrix

$$
A=\begin{bmatrix}a&b\\c&d\end{bmatrix},\quad \det(A)=ad-bc
$$

If determinant is nonzero:

$$
A^{-1}=\frac{1}{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}
$$

Determinant is a number associated with a square matrix, capturing signed area/volume scaling of the transformation. Zero determinant means the transformation collapses some nonzero direction so it cannot be inverted.

### 4.3 Manual inverse example

A = [[4,7],[2,6]].

- det = 4×6 − 7×2 = 24 − 14 = 10.
- Swap main diagonal entries; negate off-diagonal entries.
- Divide by 10.

$$
A^{-1}=\begin{bmatrix}0.6&-0.7\\-0.2&0.4\end{bmatrix}
$$

```python
import numpy as np

A = np.array([[4., 7.], [2., 6.]])
det = np.linalg.det(A)
A_inv = np.linalg.inv(A)
print("Determinant:", round(float(det), 6))
print("Inverse:", np.round(A_inv, 6))
print("Identity check:", np.allclose(A @ A_inv, np.eye(2)))
```

Expected: det 10; inverse above; True.

### 4.4 Singular matrix, rank and solving systems

A=[[1,2],[2,4]] has second row = twice first row, so determinant 0. It has no ordinary inverse. A square matrix is invertible exactly when it is full rank over its field. Matrix rank measures number of linearly independent rows/columns.

Rather than compute explicit inverse to solve Ax=b, generally use a direct solver (often numerically preferable):

```python
import numpy as np

A = np.array([[2., 1.], [1., 3.]])
b = np.array([5., 5.])
x = np.linalg.solve(A, b)
print(x)
print("Check:", np.allclose(A @ x, b))
print("Singular rank:", np.linalg.matrix_rank([[1.,2.],[2.,4.]]))
```

Output: [2. 1.]; True; 1. Equations: 2x+y=5 and x+3y=5. A direct solve requires a square nonsingular coefficient matrix.

For overdetermined problems such as linear regression, least-squares solutions can be computed with np.linalg.lstsq. Pseudoinverse np.linalg.pinv generalizes inverse for rectangular/singular matrices in a particular least-squares sense. Do not use determinants alone as a robust floating-point condition check; very ill-conditioned matrices can amplify small errors even when invertible. np.linalg.cond estimates condition number. Numerical linear algebra uses stable algorithms rather than blindly taking explicit inverses.

**AI link:** row/column alignment, covariance matrices, least-squares fitting and linear transformations.

## 5. Norms and vector distances

### 5.1 Vector norm — size or length

A norm maps a vector to a nonnegative number and obeys positive definiteness, absolute homogeneity and triangle inequality. Intuitively it measures vector magnitude. Norm of zero vector = 0.

L1 norm (Manhattan length):

$$
\|x\|_1=\sum_i |x_i|
$$

L2 norm (Euclidean length):

$$
\|x\|_2=\sqrt{\sum_i x_i^2}
$$

L-infinity norm:

$$
\|x\|_\infty=\max_i|x_i|
$$

General Lp norm for p≥1: the p-th root of the sum of absolute components raised to p. The so-called L0 count of nonzero elements is not a genuine norm; it is often used as shorthand in sparsity discussions.

For vector x=[3,-4]:
- L1 = 3+4=7.
- L2 = √(9+16)=5.
- L∞ = max(3,4)=4.

```python
import numpy as np

x = np.array([3., -4.])
print(np.linalg.norm(x, ord=1))
print(np.linalg.norm(x, ord=2))
print(np.linalg.norm(x, ord=np.inf))
print(np.count_nonzero(x))
```

Output: 7.0; 5.0; 4.0; 2. The last is a count, not a mathematical norm. Matrix norms have separate definitions (Frobenius, induced operator norms, etc.). Default np.linalg.norm on a 2-D matrix without axis/ord gives Frobenius norm.

### 5.2 Distance — how far apart are two vectors?

For points a=(1,2), b=(4,6), difference b−a=(3,4).
- Euclidean: sqrt((4−1)²+(6−2)²)=5.
- Manhattan: &#124;4−1&#124;+&#124;6−2&#124;=7.
- Chebyshev: max(3,4)=4.

```python
import numpy as np
import matplotlib.pyplot as plt

a = np.array([1., 2.])
b = np.array([4., 6.])
d = b - a
print("Euclidean:", np.linalg.norm(d))
print("Manhattan:", np.linalg.norm(d, ord=1))
print("Chebyshev:", np.linalg.norm(d, ord=np.inf))

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot([a[0], b[0]], [a[1], b[1]], color="#2563eb", lw=2.5, label="Straight distance = 5")
ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], "--", color="#d97706", lw=2, label="Manhattan path = 7")
ax.scatter(*a, color="#1e3a8a", zorder=3)
ax.scatter(*b, color="#1e3a8a", zorder=3)
ax.annotate("A (1, 2)", a, xytext=(-48, -20), textcoords="offset points")
ax.annotate("B (4, 6)", b, xytext=(6, 5), textcoords="offset points")
ax.set(xlabel="x coordinate", ylabel="y coordinate", xlim=(0, 5.4), ylim=(0.8, 7.1), title="Two ways to measure distance")
ax.set_aspect("equal")
ax.grid(alpha=0.2)
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
plt.show()
```

Distances derived from norms satisfy properties of a metric. Squared Euclidean distance is useful in optimization but fails the triangle inequality and is not itself a metric.

### 5.3 Applying feature scaling

Suppose vectors contain [age_in_years, annual_income_in_rupees]. Income differences can be thousands while age differences are tens, so raw Euclidean distances can be dominated by income. If units/ranges differ, select suitable transformations or scaling.

Standardization (z-score) for a feature:

$$
z=\frac{x-\mu}{\sigma}
$$

Use training data to estimate statistics in ML, then transform validation/test with those same fitted training parameters. Zero standard deviation requires handling; do not divide by zero. Standardization is not the same as normality.

### 5.4 Normalizing a vector to unit length

$$
\hat{x}=\frac{x}{\|x\|_2}
$$

For x=[3,4], normalized = [0.6,0.8], length 1.

```python
import numpy as np

x = np.array([3., 4.])
norm = np.linalg.norm(x)
if norm == 0:
    raise ValueError("zero vector has no unit direction")
unit = x / norm
print(unit)
print(np.linalg.norm(unit))
```

Output: [0.6 0.8]; 1.0. Normalizing vector length preserves direction for nonzero x and helps use angular similarity. Feature scaling and row-wise vector normalization serve different purposes.

## 6. Eigenvalues and eigenvectors

### 6.1 Baby explanation

Many arrows change direction when a matrix transforms them. Some special arrows remain on the same line: they may stretch, shrink, reverse direction or become zero. A nonzero vector with this property is an eigenvector, and the associated scaling factor is its eigenvalue.

$$
A\mathbf{v}=\lambda\mathbf{v},\quad \mathbf{v}\ne\mathbf{0}
$$

If λ>1 it stretches; 0<λ<1 shrinks; λ negative reverses orientation; λ=0 maps the vector to zero. Eigenvectors are nonzero by definition. Multiplying an eigenvector by a nonzero scalar gives another eigenvector with same eigenvalue.

Not all real matrices have real eigenvalues/eigenvectors; e.g., certain planar rotations have complex eigenvalues. Ordinary eigenproblem is for square matrices.

### 6.2 Work a diagonal example

A=[[2,0],[0,3]]. For v=[1,0], Av=[2,0]=2v, λ=2. For v=[0,1], Av=[0,3]=3v, λ=3. Other directions in general change.

### 6.3 Solve a non-diagonal 2×2 example

$$
A=\begin{bmatrix}2&1\\1&2\end{bmatrix}
$$

To find eigenvalues, rearrange: (A−λI)v=0. A nonzero solution exists only if this matrix is singular:

$$
\det(A-\lambda I)=(2-\lambda)^2-1=0
$$

Thus 2−λ=±1 → λ=1 or λ=3.

For λ=3:
(A−3I)v=0 gives −v1+v2=0, so v1=v2. An eigenvector [1,1].

For λ=1:
(A−I)v=0 gives v1+v2=0, so v1=−v2. An eigenvector [1,−1].

Often normalized eigenvectors have length 1, such as [1/√2,1/√2]. Their signs can flip without changing the eigensystem.

```python
import numpy as np

A = np.array([[2., 1.], [1., 2.]])
values, vectors = np.linalg.eigh(A)
print("Eigenvalues:", values)
print("Eigenvectors (columns):", np.round(vectors, 6))
for i, value in enumerate(values):
    v = vectors[:, i]
    print("Check", value, np.allclose(A @ v, value*v))
```

Expected eigenvalues [1.,3.], unit eigenvectors in columns with sign conventions depending on implementation; both checks True. eigh is designed for real symmetric (or complex Hermitian) matrices and returns ascending eigenvalues. eig works for general square matrices, order need not be sorted and vectors may be complex. Eigenvectors need not form an independent basis in all matrices (defective matrices exist).

### 6.4 Visualize eigenvectors

```python
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2., 1.], [1., 2.]])
directions = [np.array([1., 1.]), np.array([1., -1.]), np.array([1., 0.])]
titles = ["Eigenvector: eigenvalue 3", "Eigenvector: eigenvalue 1", "Not an eigenvector"]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharex=True, sharey=True)
for ax, v, title in zip(axes, directions, titles):
    transformed = A @ v
    ax.quiver(0, 0, *transformed, angles="xy", scale_units="xy", scale=1, color="#2563eb", width=0.025, label="Av")
    ax.quiver(0, 0, *v, angles="xy", scale_units="xy", scale=1, color="#f59e0b", width=0.012, label="v")
    ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), title=title)
    ax.axhline(0, color="gray", lw=0.7)
    ax.axvline(0, color="gray", lw=0.7)
    ax.set_aspect("equal")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("A linear transformation preserves eigenvector directions")
fig.tight_layout()
plt.show()
```

The blue transformed arrow is parallel to the original orange eigenvector in the first two panels. The third changes direction. In the λ=1 panel the arrows coincide.

### 6.5 Why AI engineers care: PCA preview

Principal Component Analysis finds directions of high variance in centered data. For a real symmetric covariance matrix, eigenvectors give principal directions and eigenvalues give variance along them. Sort decreasing eigenvalues to choose top components. Projection onto fewer directions reduces dimension while preserving as much variance as possible under ordinary PCA's criterion (not necessarily task relevance).

```python
import numpy as np

X = np.array([[1.,2.], [2.,4.], [3.,6.], [4.,8.]])
centered = X - X.mean(axis=0)
cov = np.cov(centered, rowvar=False, ddof=1)
eigenvalues, eigenvectors = np.linalg.eigh(cov)
top_direction = eigenvectors[:, -1]
projection = centered @ top_direction
print("Covariance:", cov)
print("Eigenvalues:", np.round(eigenvalues, 6))
print("One-dimensional projected shape:", projection.shape)
```

Covariance matrix approximately [[1.6667,3.3333],[3.3333,6.6667]], eigenvalues approximately [0.,8.333333]. Since points lie on a line, one direction captures all nonzero sample variance in this toy example. Practice PCA on Day 6; concept preview only today. Singular value decomposition (SVD) is another widely useful stable factorization and commonly used to compute PCA.

## 7. Cosine similarity

### 7.1 Baby explanation

Two people point in nearly same direction even if one arm is longer. Cosine similarity compares direction rather than magnitude. It is central to text embeddings and semantic search.

$$
\mathrm{cosine}(a,b)=\frac{a\cdot b}{\|a\|_2\|b\|_2}
$$

For nonzero real vectors, values range from −1 to 1:
- +1 same direction (positive scalar multiples).
- 0 perpendicular.
- −1 opposite direction.

A zero vector has undefined cosine similarity because denominator is zero. Pick an explicit application policy (raise error, exclude, or clearly documented fallback), not silent division by zero. Floating-point rounding may slightly exceed theoretical bounds; clipping small numerical overshoot can help.

### 7.2 Manual calculation

Take a=[1,2,3], b=[4,5,6].

- Dot = 1×4 + 2×5 + 3×6 = 32.
- Norm a = √(1+4+9)=√14.
- Norm b = √(16+25+36)=√77.
- Cosine = 32 / √(14×77) ≈ 0.9746318462.

```python
import math
import numpy as np

def cosine_manual(a, b):
    """Cosine similarity for equal-length nonzero finite real vectors."""
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("vectors must be nonempty and equally sized")
    if not all(math.isfinite(x) for x in [*a, *b]):
        raise ValueError("vectors must have finite components")
    norm_a = math.hypot(*a)
    norm_b = math.hypot(*b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("zero vectors have undefined cosine")
    # Normalize first to reduce avoidable overflow in a raw dot product.
    value = sum((x/norm_a)*(y/norm_b) for x, y in zip(a, b))
    return max(-1.0, min(1.0, value))

a = [1, 2, 3]
b = [4, 5, 6]
result = cosine_manual(a, b)
numpy_result = np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))
print("Manual:", round(result, 10))
print("NumPy:", round(float(numpy_result), 10))
assert math.isclose(result, numpy_result, rel_tol=1e-12)
```

Expected: both 0.9746318462. The helper is intended for typical finite real-valued practice vectors, not arbitrarily huge magnitudes whose norm overflows floating-point range.

### 7.3 Compare cosine similarity and Euclidean distance

a=[1,0], b=[10,0], c=[1,1]. Euclidean distance from a to b = 9, cosine=1. From a to c = 1, cosine≈0.7071. One measure highlights difference in position/magnitude, the other angle.

If all vectors have unit L2 norm, squared Euclidean distance equals 2(1−cosine). The rankings agree under these conditions. Cosine distance defined as 1−cosine is commonly used for search, but is not a metric in general.

```python
import numpy as np
import matplotlib.pyplot as plt

origin = np.array([0., 0.])
vectors = [(np.array([1.,0.]), "a", "#2563eb"), (np.array([3.,0.]), "b", "#16a34a"), (np.array([1.,1.]), "c", "#d97706")]
fig, ax = plt.subplots(figsize=(6, 4.1))
for v, name, color in reversed(vectors):
    ax.quiver(*origin, *v, angles="xy", scale_units="xy", scale=1, color=color, width=.013)
    ax.text(v[0]+.06, v[1]+.06, name, color=color, weight="bold")
ax.set(xlim=(-.3,3.5), ylim=(-.4,1.65), xlabel="x", ylabel="y", title="Same direction does not mean same magnitude")
ax.set_aspect("equal")
ax.grid(alpha=.2)
fig.tight_layout()
plt.show()
```

### 7.4 Simple retrieval example using toy embeddings

```python
import numpy as np

query = np.array([1., 1., 0.])
documents = {
    "AI and machine learning": np.array([2., 2., .1]),
    "Python coding": np.array([.8, .5, .1]),
    "Cricket scores": np.array([0., .1, 2.]),
}
scores = []
for title, vector in documents.items():
    similarity = float(query @ vector / (np.linalg.norm(query)*np.linalg.norm(vector)))
    scores.append((title, similarity))

for title, score in sorted(scores, key=lambda row: row[1], reverse=True):
    print(title, f"{score:.4f}")
```

Expected ranking: AI and machine learning first, Python coding second, Cricket scores last. These manually chosen toy vectors demonstrate geometry, not real language embeddings or learned semantic understanding. Actual embeddings later come from models. Similarity scores are not automatically probabilities that documents are relevant.

---

# PART B — CALCULUS AND OPTIMIZATION

## 8. Functions and derivatives

### 8.1 Function — a machine that maps input to output

A function assigns exactly one output to each input in its domain. Imagine a machine that doubles a number and adds one.

$$
f(x)=2x+1
$$

f(0)=1, f(1)=3, f(2)=5. The domain is allowed inputs; codomain is declared output set; range is outputs actually achieved. A multivariable function can take many inputs, e.g. f(x,y)=x²+y². In AI, model prediction is a function of features and parameters.

```python
def f(x):
    return 2*x + 1

for value in [0, 1, 2]:
    print(value, f(value))
```

Output: 0 1; 1 3; 2 5. Mathematical functions describe relationships; Python functions may have side effects or return differently depending on hidden state, unlike this pure example.

### 8.2 Coordinates, graphs and slope

A graph of y=f(x) shows how outputs change with x. Slope is vertical change divided by horizontal change:

$$
m=\frac{y_2-y_1}{x_2-x_1}
$$

For points (1,3),(3,7), slope=(7−3)/(3−1)=2. Linear f(x)=mx+c has constant slope m and y-intercept c.

A nonlinear curve can have different slopes at different points. We need a derivative to describe instantaneous rate of change.

### 8.3 Derivative — how sensitive is output?

Imagine position increasing as time passes. Average speed over an interval is change in position / elapsed time. Instantaneous speed describes change at one moment.

Derivative of f at x:

$$
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}
$$

h is a small nonzero change in input. The limit asks what slope approaches as h becomes arbitrarily close to zero. A derivative exists when the appropriate finite two-sided limit exists at an interior point.

Example f(x)=x²:
- f(x+h)=(x+h)²=x²+2xh+h².
- subtract f(x)=x² → 2xh+h².
- divide by h → 2x+h.
- take limit as h→0 → 2x.

Therefore f'(x)=2x. At x=3 derivative=6. For a very small change Δx, change in f is approximately f'(x)Δx.

At x=3, Δx=0.01:
- predicted change ≈6×0.01=0.06.
- actual f(3.01)−f(3)=9.0601−9=0.0601.
- approximation improves as step shrinks within numerical limits.

### 8.4 Secant and tangent illustration

```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-1, 4, 300)
x0, h = 2., 1.
y0 = x0**2
slope = 2*x0
secant_slope = ((x0+h)**2 - y0)/h
fig, ax = plt.subplots(figsize=(7,4.5))
ax.plot(x, x**2, color="#2563eb", label="f(x) = x²", lw=2.4)
ax.plot(x, y0+slope*(x-x0), "--", color="#16a34a", label="Tangent slope = 4")
ax.plot([x0, x0+h], [y0, (x0+h)**2], color="#d97706", lw=2, label="Secant slope = 5")
ax.scatter([x0,x0+h],[y0,(x0+h)**2], color="#1f2937", zorder=3)
ax.annotate("(2, 4)",(x0,y0),xytext=(-52,9),textcoords="offset points")
ax.set(xlabel="x",ylabel="f(x)",xlim=(-.8,4),ylim=(-3,17),title="Derivative as the slope of a tangent")
ax.grid(alpha=.2)
ax.legend()
fig.tight_layout()
plt.show()
```

The orange secant uses two points; as its second point moves closer to the first, it approaches the green tangent for the differentiable curve.

### 8.5 Essential derivative rules

| Function | Derivative | Conditions/notes |
|---|---|---|
| constant c | 0 | No change |
| x | 1 | Identity |
| x^n | n x^(n−1) | Where defined/differentiable |
| c f(x) | c f'(x) | Constant multiple |
| f(x)+g(x) | f'(x)+g'(x) | Sum rule |
| f(x)g(x) | f'g+fg' | Product rule |
| f(x)/g(x) | (f'g−fg')/g² | g nonzero |
| e^x | e^x | Natural exponential |
| ln(x) | 1/x | x>0 |
| sin(x) | cos(x) | x in radians |
| cos(x) | −sin(x) | x in radians |

Example: f(x)=3x³+2x²−5x+7 → f'(x)=9x²+4x−5. At x=2: 36+8−5=39.

```python
def f(x):
    return 3*x**3 + 2*x**2 - 5*x + 7

def derivative(x):
    return 9*x**2 + 4*x - 5

print(f(2), derivative(2))
```

Output: 29, 39.

### 8.6 Numerical differentiation

Forward difference: (f(x+h)−f(x))/h.

Central difference: (f(x+h)−f(x−h))/(2h), often more accurate for smooth functions at suitable h. This is an approximation, not symbolic differentiation or automatic differentiation.

```python
def central_derivative(f, x, h=1e-5):
    if h <= 0:
        raise ValueError("h must be positive")
    return (f(x+h) - f(x-h))/(2*h)

value = central_derivative(lambda x: x**2, 3.)
print(value)
assert abs(value-6) < 1e-8
```

Expected approximately 6. Extremely large h causes poor local approximation; extremely small h can suffer floating-point cancellation. In practice autodiff computes derivatives using chain rules through operations, not by repeatedly perturbing each parameter. SymPy computes symbolic derivatives (optional); PyTorch autodiff comes on Day 7.

### 8.7 Differentiability, stationary points and curvature

- Positive derivative: function locally increasing when derivative stays positive.
- Negative derivative: function locally decreasing when derivative stays negative.
- Zero derivative: stationary point, not always minimum/maximum.
- At x=0, |x| has a sharp corner; ordinary derivative doesn't exist there.
- Second derivative f'' describes change of first derivative. Positive second derivative at a stationary point can indicate strict local minimum; negative can indicate maximum (under usual second derivative test assumptions). Zero gives no conclusive result.
- x³ has derivative 0 at x=0 but no local minimum there.
- Boundary minima can occur without zero derivative.
- In higher-dimensional problems, stationary points may be saddle points.

AI often uses differentiable objectives or practical subgradient conventions. ReLU (max(0,x)) is not differentiable at 0; frameworks choose a convention for backpropagation there.

## 9. Partial derivatives

### 9.1 Baby explanation

A pizza's price depends on size and toppings. Ask how price changes with size while holding toppings fixed. That is one partial derivative. Then ask how it changes with toppings while holding size fixed.

For f(x,y), partial derivative with respect to x treats y as constant:

$$
\frac{\partial f}{\partial x}
=\lim_{h\to0}\frac{f(x+h,y)-f(x,y)}{h}
$$

Analogous for y holding x fixed.

### 9.2 Solve by hand

$$
f(x,y)=x^2+3xy+2y^2
$$

With respect to x: derivative x²→2x, 3xy→3y (y fixed), 2y²→0.

$$
\frac{\partial f}{\partial x}=2x+3y
$$

With respect to y: x²→0, 3xy→3x, 2y²→4y.

$$
\frac{\partial f}{\partial y}=3x+4y
$$

At (x,y)=(2,1): partial x =4+3=7; partial y=6+4=10. Locally changing x alone by 0.01 changes f approximately 0.07; changing y alone by 0.01 changes approximately 0.10.

```python
def f(x, y):
    return x*x + 3*x*y + 2*y*y

x, y, h = 2., 1., 1e-5
df_dx = (f(x+h,y)-f(x-h,y))/(2*h)
df_dy = (f(x,y+h)-f(x,y-h))/(2*h)
print(round(df_dx, 6), round(df_dy, 6))
```

Output: 7.0 10.0.

### 9.3 Practical AI meaning

A model can have parameters w1,w2,b, or billions of weights. Loss depends on all parameters. Partial derivative for one parameter asks how changing only that parameter changes loss locally. These partial derivatives combine into the gradient. Partial derivatives alone do not guarantee full differentiability in all pathological cases; smooth objectives usually make the standard gradient interpretation useful.

## 10. Chain rule

### 10.1 Baby explanation

Imagine converting minutes to seconds, then seconds to milliseconds. A change in minutes propagates through both stages. Chain rule multiplies the rates at which changes travel through composed functions.

If y=f(g(x)), then

$$
\frac{dy}{dx}=f'(g(x))g'(x)
$$

If u=g(x), y=f(u), then dy/dx=(dy/du)(du/dx). This notation is useful shorthand; derivatives are not ordinary fractions in all contexts.

### 10.2 Hand example: y=(3x+2)²

Let u=3x+2; y=u².
- du/dx = 3.
- dy/du = 2u.
- dy/dx = 2u×3 = 6(3x+2)=18x+12.

At x=2, u=8, derivative=48. Expanding first gives 9x²+12x+4 → derivative 18x+12, same result.

```python
def f(x):
    return (3*x+2)**2

x, h = 2., 1e-5
analytical = 6*(3*x+2)
numerical = (f(x+h)-f(x-h))/(2*h)
print(analytical, round(numerical, 5))
```

Output: 48.0 48.0 (rounded).

### 10.3 Backpropagation baby preview — one neuron

Prediction ŷ = wx+b; error e=ŷ−y; loss L=e². Assume input x=2, true y=5, w=1, b=0. Then:
- ŷ=2.
- e=2−5=−3.
- L=9.
- ∂L/∂e=2e=−6.
- ∂e/∂ŷ=1.
- ∂ŷ/∂w=x=2.
- ∂ŷ/∂b=1.
- ∂L/∂w=(−6)×1×2=−12.
- ∂L/∂b=(−6)×1×1=−6.

```text
Forward computation:
x, w, b -> prediction y_hat -> error e -> loss e²

Backward sensitivity:
dL/dw <- dL/dy_hat × x
dL/db <- dL/dy_hat × 1
```

```python
x, target = 2., 5.
w, b = 1., 0.
prediction = w*x+b
error = prediction-target
loss = error**2
grad_w = 2*error*x
grad_b = 2*error
print("Prediction:", prediction, "Loss:", loss)
print("dL/dw:", grad_w, "dL/db:", grad_b)
```

Output: prediction 2.0, loss 9.0; gradients −12.0 and −6.0. Backpropagation efficiently computes gradients through a computational graph using multivariable chain rule; gradients from multiple downstream paths add. It is not itself parameter update: optimization uses those gradients to update parameters.

### 10.4 Multivariable chain rule awareness

If z=f(x(t), y(t)), then total derivative:

$$
\frac{dz}{dt}=\frac{\partial f}{\partial x}\frac{dx}{dt}
+\frac{\partial f}{\partial y}\frac{dy}{dt}
$$

Example z=x²+y², x=t, y=2t. dz/dt=2x×1+2y×2=2t+8t=10t. Directly z=5t², derivative 10t. In neural networks, vector-valued transformations use Jacobians (matrices of partial derivatives), but automatic differentiation tools typically avoid materializing enormous full Jacobians.

## 11. Gradients

### 11.1 Gradient — bundle all partial derivatives

For differentiable scalar-valued function f(x1,...,xn):

$$
\nabla f=\begin{bmatrix}\partial f/\partial x_1\\\vdots\\\partial f/\partial x_n\end{bmatrix}
$$

The gradient is a vector of local sensitivities. Under usual Euclidean geometry, for a nonzero gradient, its direction gives steepest instantaneous increase per unit distance; negative gradient gives steepest local decrease. It is perpendicular to smooth level sets at nonzero-gradient points.

For f(x,y)=x²+y², gradient=[2x,2y]. At (3,4), ∇f=(6,8), norm 10. The unit direction of steepest ascent is (0.6,0.8); steepest descent is (−0.6,−0.8).

### 11.2 Directional derivative

For unit vector u, directional derivative = gradient dot u. At (3,4), moving in direction (1,0) has derivative 6; (0,1) derivative 8. A small movement Δp changes f approximately ∇f·Δp when f is differentiable. Again dot products connect calculus and linear algebra.

```python
import numpy as np

p = np.array([3., 4.])
gradient = 2*p
direction = -gradient / np.linalg.norm(gradient)
print("Gradient:", gradient)
print("Steepest descent unit direction:", direction)
print("Directional derivative:", gradient @ direction)
```

Output: [6. 8.], [-0.6 -0.8], -10.0.

### 11.3 Visual gradient field

```python
import numpy as np
import matplotlib.pyplot as plt

grid = np.linspace(-3, 3, 121)
X, Y = np.meshgrid(grid, grid)
Z = X**2 + Y**2
fig, ax = plt.subplots(figsize=(6, 5))
ax.contour(X, Y, Z, levels=[1,2,4,9,16], colors="#94a3b8")
px, py = np.meshgrid(np.arange(-2,3), np.arange(-2,3))
ax.quiver(px, py, -2*px, -2*py, color="#2563eb", angles="xy", scale_units="xy", scale=6)
ax.scatter(0,0,color="#16a34a",s=70,label="Minimum at (0,0)")
ax.set(xlabel="x",ylabel="y",title="Negative gradients point downhill",xlim=(-3,3),ylim=(-3,3))
ax.set_aspect("equal")
ax.legend()
fig.tight_layout()
plt.show()
```

Contour lines represent equal f values. Arrows point toward decreasing f. A gradient of zero identifies a stationary point, but alone does not prove global minimum. Convex objectives have stronger guarantees; nonconvex neural losses can have local minima, saddle points and flat regions.

### 11.4 Numerical gradient check

```python
import numpy as np

def f(p):
    return float(p[0]**2 + 3*p[0]*p[1] + 2*p[1]**2)

def finite_gradient(function, p, h=1e-5):
    p = np.asarray(p, dtype=float)
    g = np.zeros_like(p)
    for i in range(p.size):
        step = np.zeros_like(p)
        step[i] = h
        g[i] = (function(p+step)-function(p-step))/(2*h)
    return g

p = np.array([2., 1.])
g = finite_gradient(f, p)
print(np.round(g, 6))
assert np.allclose(g, [7,10], atol=1e-6)
```

Output: [7. 10.]. Numerical gradient checking is useful on small smooth functions; repeated evaluations cost time and are inaccurate near nondifferentiable points. Neural models usually use automatic differentiation.

## 12. Loss functions

### 12.1 Baby explanation

Suppose actual answer is 10 and a model predicts 7. A loss function measures error numerically, giving learning an objective to improve. Lower loss is generally better for that defined objective, but not necessarily for every real-world aim.

Terms:
- Prediction ŷ is model output.
- Target y is expected label/value.
- Residual/error e=ŷ−y (some books use y−ŷ; squared loss unchanged).
- Per-example loss describes one prediction.
- Aggregate objective combines losses, often mean over training data plus penalties. The terms loss/cost/objective are sometimes used interchangeably.
- Metric measures performance; it need not be a differentiable loss.
- Regularization adds or otherwise imposes preferences on model parameters/complexity.

### 12.2 MAE, MSE and RMSE

For n predictions:

$$
\mathrm{MAE}=\frac1n\sum_{i=1}^n |\hat y_i-y_i|
$$

$$
\mathrm{MSE}=\frac1n\sum_{i=1}^n (\hat y_i-y_i)^2
$$

$$
\mathrm{RMSE}=\sqrt{\mathrm{MSE}}
$$

True [3,5,7], predicted [2,5,10]. Errors [−1,0,3].
- MAE = (1+0+3)/3=4/3≈1.3333.
- MSE = (1+0+9)/3=10/3≈3.3333.
- RMSE = √(10/3)≈1.8257.

MSE emphasizes larger absolute errors; its units are squared target units. MAE and RMSE have original target units. MAE is less sensitive to large errors than MSE, but has a kink at zero. Squared loss differentiable everywhere in prediction; MSE derivative with respect to ŷ_i = (2/n)(ŷ_i−y_i).

```python
import numpy as np

y = np.array([3.,5.,7.])
prediction = np.array([2.,5.,10.])
errors = prediction-y
mae = np.mean(np.abs(errors))
mse = np.mean(errors**2)
rmse = np.sqrt(mse)
print("MAE:", round(float(mae),4))
print("MSE:", round(float(mse),4))
print("RMSE:", round(float(rmse),4))
```

Output: 1.3333, 3.3333, 1.8257.

### 12.3 Huber loss (awareness)

Huber loss with positive δ behaves quadratically for small errors and linearly for large errors, combining smoothness around zero with reduced sensitivity to large errors compared with squared loss:

$$
L_\delta(e)=\begin{cases}
\frac12e^2 & |e|\le\delta\\
\delta(|e|-\frac12\delta) & |e|>\delta
\end{cases}
$$

Use when suitable for data/error characteristics. The threshold δ is a design choice, not universal. MAE/MSE are main Day 3 regression losses.

### 12.4 Binary cross-entropy (classification preview)

If target y is 0 or 1 and model predicts probability p for class 1:

$$
L(y,p)=-\left[y\log(p)+(1-y)\log(1-p)\right]
$$

Here log is natural logarithm. For y=1, loss=−log(p); confident correct prediction p=.9 has loss≈0.1054; confident wrong p=.1 has loss≈2.3026. If y=0, it penalizes probability p assigned to class 1.

```python
import math

def bce(y, p, eps=1e-12):
    if y not in (0, 1) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("binary target and probability required")
    p = min(max(p, eps), 1-eps)
    return -(y*math.log(p) + (1-y)*math.log1p(-p))

print(round(bce(1,.9),4))
print(round(bce(1,.1),4))
print(round(bce(0,.2),4))
```

Output: 0.1054, 2.3026, 0.2231. Clipping avoids log(0) in this illustration; in production use a stable logit-based BCE implementation to avoid avoidable numerical errors. Mathematical cross-entropy may grow unbounded for assigning zero probability to true event.

### 12.5 Multiclass cross-entropy intuition

For one-hot true class c, objective −log(p_c). For a target distribution q and predicted distribution p:

$$
H(q,p)=-\sum_i q_i\log(p_i)
$$

Requirements: probabilities nonnegative and sum to one; use appropriate conventions for zero probabilities. Example target class 2, predictions [0.1,0.7,0.2] gives loss −ln(.7)≈.3567. Softmax can convert real logits into class probabilities:

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Numerically subtract max logit before exponentiating (same normalized probabilities). Class probabilities need not be calibrated; a 0.9 model score doesn't guarantee 90% real accuracy.

```python
import numpy as np

logits = np.array([1., 2., 0.])
exps = np.exp(logits - logits.max())
p = exps/exps.sum()
print(np.round(p, 4))
print("Sum:", round(float(p.sum()),6))
```

Output approximately [0.2447,0.6652,0.0900]; sum 1.

### 12.6 Selecting what to optimize

- Regression: MSE/MAE and task-specific objectives.
- Classification: cross-entropy and related objectives.
- Ranking/retrieval: ranking-specific losses and metrics.
- Regularized objective: e.g. MSE + λ times squared L2 norm (λ ≥0 controls penalty).
- Evaluate on held-out data; small training loss can coexist with poor generalization.
- Loss ≠ accuracy. Loss can be reduced while accuracy stays constant if probabilities change but predicted classes don't.

## 13. Gradient descent

### 13.1 Baby explanation

Imagine standing on a hill in fog and wanting to reach a valley. Feel nearby slope, take a small step downhill, check again. Gradient descent repeatedly changes model parameters opposite the local gradient to reduce loss.

For parameter vector θ and objective J:

$$
\theta_{t+1}=\theta_t-\eta\nabla J(\theta_t)
$$

η>0 is learning rate. Compute all partials at current parameters before updating together. If learning rate is too large, a step can overshoot; no guarantee every step reduces arbitrary objectives.

### 13.2 Single parameter example

Minimize J(w)=(w−3)². Minimum w=3, J=0. Derivative J'(w)=2(w−3).
Start w0=0, η=0.1:

| Iteration | w before update | Gradient | Next w | Loss after update |
|---:|---:|---:|---:|---:|
| 0 | 0 | −6 | 0.6 | 5.76 |
| 1 | 0.6 | −4.8 | 1.08 | 3.6864 |
| 2 | 1.08 | −3.84 | 1.464 | 2.359296 |
| 3 | 1.464 | −3.072 | 1.7712 | 1.50994944 |

Because gradient negative before optimum, subtracting it increases w. As w gets closer to 3, gradient magnitude decreases.

```python
# Pure-Python gradient descent: no NumPy, SciPy, scikit-learn or ML framework.
def quadratic_loss(w):
    return (w-3)**2

def quadratic_gradient(w):
    return 2*(w-3)

w = 0.0
learning_rate = 0.1
for step in range(1, 11):
    grad = quadratic_gradient(w)
    w -= learning_rate*grad
    if step <= 3 or step == 10:
        print(f"Step {step:2d}: w={w:.6f}, loss={quadratic_loss(w):.6f}")
```

First values as table; step 10 w≈2.677877, loss≈0.103763. With more steps it approaches 3.

### 13.3 Gradient descent visualization

```python
import numpy as np
import matplotlib.pyplot as plt

w = 0.
history = [w]
for _ in range(10):
    w -= .1 * 2*(w-3)
    history.append(w)
curve = np.linspace(-.5, 6.3, 400)
fig, ax = plt.subplots(figsize=(7,4.5))
ax.plot(curve, (curve-3)**2, label="Loss = (w−3)²", color="#1e40af", lw=2.5)
loss_history = [(p-3)**2 for p in history]
ax.plot(history, loss_history, "o-", color="#ea580c", ms=5, label="GD steps")
ax.scatter(3,0,color="#16a34a",s=65,label="Optimum")
ax.set(xlabel="Parameter w",ylabel="Loss",title="Gradient descent moves toward minimum")
ax.grid(alpha=.2)
ax.legend()
fig.tight_layout()
plt.show()
```

### 13.4 Train a linear regression model from scratch

Dataset: x=[0,1,2,3,4], y=[1,3,5,7,9], true relationship y=2x+1. Model ŷ=wx+b.

Mean squared loss:

$$
J(w,b)=\frac1n\sum_{i=1}^n(wx_i+b-y_i)^2
$$

By partial derivatives and chain rule:

$$
\frac{\partial J}{\partial w}=\frac{2}{n}\sum_i(wx_i+b-y_i)x_i
$$

$$
\frac{\partial J}{\partial b}=\frac{2}{n}\sum_i(wx_i+b-y_i)
$$

At w=b=0: predictions all zero; errors [−1,−3,−5,−7,−9]. Sum errors = −25, sum errors×x = 0−3−10−21−36=−70. Thus grad w=(2/5)(−70)=−28; grad b=(2/5)(−25)=−10. With η=.05, w becomes 1.4, b=.5 after first update.

```python
import math

def mse_loss(xs, ys, w, b):
    if not xs or len(xs) != len(ys):
        raise ValueError("nonempty matching datasets required")
    return sum((w*x+b-y)**2 for x,y in zip(xs,ys))/len(xs)

def train_line(xs, ys, learning_rate=0.05, epochs=500):
    if not xs or len(xs) != len(ys):
        raise ValueError("nonempty matching datasets required")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or type(epochs) is not int or epochs < 1:
        raise ValueError("positive finite learning rate and positive integer epochs required")
    if not all(math.isfinite(x) for x in [*xs, *ys]):
        raise ValueError("inputs must be finite")
    w, b = 0., 0.
    history = [mse_loss(xs,ys,w,b)]
    n = len(xs)
    for _ in range(epochs):
        errors = [w*x+b-y for x,y in zip(xs,ys)]
        dw = 2/n * sum(e*x for e,x in zip(errors,xs))
        db = 2/n * sum(errors)
        w -= learning_rate*dw
        b -= learning_rate*db
        history.append(mse_loss(xs,ys,w,b))
        if not math.isfinite(history[-1]):
            raise ArithmeticError("training diverged")
    return w, b, history

xs = [0.,1.,2.,3.,4.]
ys = [1.,3.,5.,7.,9.]
w,b,losses = train_line(xs,ys)
print(f"w={w:.6f}, b={b:.6f}")
print(f"Initial loss={losses[0]:.6f}, final loss={losses[-1]:.10f}")
print(f"Prediction for x=5: {w*5+b:.6f}")
assert math.isclose(w,2,abs_tol=1e-5)
assert math.isclose(b,1,abs_tol=1e-5)
```

Expected w near 2, b near 1, final loss near zero, predicted y≈11. This learning uses pure Python arithmetic and loops; no ML library optimizer. It demonstrates model, training objective, analytic gradients, update loop and inference. It is a toy noiseless dataset; it does not demonstrate real-world generalization.

```python
import numpy as np
import matplotlib.pyplot as plt

# Reproduce the same training with the pure-Python function above.
xs, ys = [0.,1.,2.,3.,4.], [1.,3.,5.,7.,9.]
w,b = 0.,0.
losses=[]
for _ in range(300):
    errs=[w*x+b-y for x,y in zip(xs,ys)]
    losses.append(sum(e**2 for e in errs)/len(errs))
    dw=2/len(xs)*sum(x*e for x,e in zip(xs,errs))
    db=2/len(xs)*sum(errs)
    w-=.05*dw
    b-=.05*db

fig, axes=plt.subplots(1,2,figsize=(10,4))
xx=np.linspace(0,5,100)
axes[0].scatter(xs,ys,color="#2563eb",label="Training points")
axes[0].plot(xx,w*xx+b,color="#ea580c",label="Learned line")
axes[0].set(xlabel="x",ylabel="y",title="Fit: prediction matches toy data")
axes[0].legend(fontsize=8)
axes[1].semilogy(np.arange(len(losses)),losses,color="#2563eb")
axes[1].set(xlabel="Epoch",ylabel="MSE (log scale)",title="Training loss decreases")
for ax in axes: ax.grid(alpha=.2)
fig.tight_layout()
plt.show()
```

The log-scale learning curve makes both early and small later losses visible.

### 13.5 Batch, stochastic and mini-batch descent

- Batch gradient descent computes gradient across entire training dataset per update.
- Stochastic gradient descent (SGD) updates using one randomly selected or sequentially sampled example at a time (terminology sometimes broadly includes mini-batches).
- Mini-batch gradient descent averages gradients over small batches, common in DL because efficient vectorized hardware and manageable memory.
- Epoch: one pass through training data (under usual batching interpretation); iteration/update: one parameter update, not always one epoch.
- Shuffle training samples as appropriate. Batch size impacts noise, compute, memory and convergence.
- Momentum and Adam are optimization algorithms that modify update behavior; understand ordinary GD first.

## 14. Learning rate

### 14.1 Baby explanation

Too small a step makes progress slow. Too large a step can repeatedly jump over the minimum or diverge. The learning rate η sets update scale, along with gradient magnitude and parameter scaling.

For J(w)=(w−3)²,

$$
w_{t+1}-3 = (1-2\eta)(w_t-3)
$$

For this specific simple quadratic, convergence from a nonoptimal start occurs when |1−2η|<1, i.e. 0<η<1. At η=.5, one exact step lands at optimum. η=.8 causes alternating damped oscillations; η=1 causes oscillation with unchanged magnitude; η>1 diverges. This range is **specific to this example**, not a general rule for all models.

### 14.2 Compare 4 learning rates

```python
import matplotlib.pyplot as plt

rates = [0.03, 0.1, 0.8, 1.1]
fig, axes = plt.subplots(1, 2, figsize=(10.5,4.3))
for rate in rates:
    w=0.
    params=[w]
    error=[(w-3)**2]
    for _ in range(16):
        w-=rate*2*(w-3)
        params.append(w)
        error.append((w-3)**2)
    axes[0].plot(range(len(params)),params,marker="o",ms=2,label=f"η={rate}")
    axes[1].semilogy(range(len(error)),error,marker="o",ms=2,label=f"η={rate}")
axes[0].axhline(3,color="gray",ls="--",label="Optimum")
axes[0].set(title="Parameter trajectories",xlabel="Update",ylabel="w")
axes[1].set(title="Loss trajectories",xlabel="Update",ylabel="Loss (log scale)")
for ax in axes:
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
```

Observe: .03 improves slowly, .1 approaches optimum steadily, .8 oscillates and converges fast here, 1.1 diverges. For different objectives and feature scales, suitable rates can be very different.

### 14.3 Practical model training considerations

- Scale numerical features where appropriate.
- Start with a reasonable learning-rate setting for the chosen optimizer/data; evaluate training/validation curves rather than treating one rate as universal.
- If loss increases or becomes nonfinite, inspect learning rate, objective, gradients, input scaling and bugs.
- If progress is very slow, rate may be too small, gradients vanish, or objective landscape difficult.
- Learning-rate schedules change rate during training; warmup, decay and adaptive optimizers are later concepts.
- Early stopping based on validation performance can help avoid overfitting; it differs from optimizer convergence.
- Training loss can oscillate due to mini-batch noise even with useful learning.
- Convex smooth problems have convergence theory under assumptions; deep networks usually nonconvex, so do not promise global optimum.

---

# PART C — PROBABILITY AND STATISTICS

## 15. Mean, median and mode

### 15.1 Statistics from zero

Statistics helps describe data and reason about populations using observations.

- **Population:** complete set/distribution of interest (e.g. all future support tickets).
- **Sample:** observed subset of data from a population.
- **Parameter:** fixed but often unknown population characteristic, e.g. μ.
- **Statistic:** calculation from sample, e.g. sample mean x̄.
- **Descriptive statistics:** summarize observations.
- **Inferential statistics:** estimate or test population properties from sample using assumptions.

Data types matter: nominal categories (e.g. AI/ML), ordinal categories (low/medium/high), discrete numerical counts and continuous measurements. Choose a statistic appropriate to scale.

### 15.2 Mean (arithmetic average)

$$
\bar{x}=\frac1n\sum_{i=1}^n x_i
$$

Dataset [10,20,30,40,50], sum=150, n=5, mean=30. All observations contribute, so extreme values can strongly influence mean. Weighted mean uses nonnegative weights with positive sum: Σ w_i x_i / Σ w_i. Use weighting only when appropriate.

### 15.3 Median (middle)

First sort observations. Odd n: middle entry. Even n: average of two middle numerical entries.

- [9,1,5] → [1,5,9], median=5.
- [1,3,7,9], median=(3+7)/2=5.

Median is robust against many extremes relative to mean. It is a measure of center, not scatter.

### 15.4 Mode (most frequent)

Dataset [2,3,3,5], mode=3. Multiple values may tie as modes; if all occur equally often, there may be no uniquely informative mode. Mode is meaningful for categories as well as repeated discrete numbers. For continuous values, modal density/interval is often more useful than exact repetition.

```python
import statistics as st
import numpy as np

data = [2,3,3,5,7]
print("Mean:", st.mean(data))
print("Median:", st.median(data))
print("Modes:", st.multimode(data))
print("NumPy mean:", np.mean(data))
print("Mean with outlier:", np.mean([2,3,3,5,100]))
print("Median with outlier:", np.median([2,3,3,5,100]))
print("Bimodal example:", st.multimode([1,1,2,2,3]))
```

Output: mean 4, median 3, modes [3], NumPy mean 4.0, outlier mean 22.6, outlier median 3.0, bimodal [1,2].

### 15.5 Range, quartiles and outliers awareness

Range=max−min. Quartiles summarize cutoffs: Q1≈25th percentile, Q2=median, Q3≈75th percentile. Interquartile range IQR=Q3−Q1. There are several sample quantile calculation conventions; state the chosen method. Boxplots often mark observations beyond 1.5×IQR fences as potential unusual values, not automatic deletion decisions.

```python
import numpy as np
import matplotlib.pyplot as plt

original = [2,3,3,5,7]
with_outlier = [2,3,3,5,100]
q = np.percentile(original,[25,50,75])
print("Quartiles:", q, "IQR:", q[2]-q[0])
fig, axes=plt.subplots(1,2,figsize=(9.5,3.7))
for ax, data, title in zip(axes,[original,with_outlier],["Original values","One large value"]):
    ax.scatter(data,[0]*len(data),color="#2563eb",s=48,zorder=3)
    ax.axvline(np.mean(data),color="#ea580c",ls="--",label=f"Mean {np.mean(data):.1f}")
    ax.axvline(np.median(data),color="#16a34a",ls="-",label=f"Median {np.median(data):.1f}")
    ax.set(title=title,xlabel="Value",yticks=[],ylim=(-.3,.3))
    ax.legend(fontsize=8)
    ax.grid(axis="x",alpha=.2)
fig.tight_layout()
plt.show()
```

An outlier may be an error or a meaningful rare observation. Investigate context; don't discard indiscriminately, particularly rare classes.

## 16. Variance and standard deviation

### 16.1 Baby explanation

Two sets can have mean 5 but different spread. [5,5,5] always equals 5; [1,5,9] varies substantially. Variance describes squared deviations from mean.

Population variance:

$$
\sigma^2=\frac{1}{N}\sum_{i=1}^N(x_i-\mu)^2
$$

Sample variance (usual unbiased estimator of population variance under IID sampling with finite variance):

$$
s^2=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar{x})^2
$$

Using n−1 corrects degrees of freedom lost by estimating mean in that estimator (Bessel's correction). Requires ≥2 observations. Population-form calculation with n divisor describes observed values as full set; choice depends on purpose. Sample standard deviation sqrt(s²) is not generally itself an unbiased estimator of population SD.

Standard deviation = square root of variance. Variance units are squared; SD returns original units.

### 16.2 Worked calculation

Data [2,4,6]; mean 4.

| x | x−mean | Squared deviation |
|---:|---:|---:|
| 2 | −2 | 4 |
| 4 | 0 | 0 |
| 6 | 2 | 4 |
| Sum | 0 | 8 |

Population-form variance =8/3≈2.6667. SD =√(8/3)≈1.6330.
Sample variance =8/(3−1)=4. SD=2.

Why square? Raw signed deviations sum to zero, so nonnegative magnitudes are needed. Squares emphasize larger deviations and are algebraically convenient. Mean absolute deviation is another spread measure.

```python
import numpy as np
import math

values = [2.,4.,6.]
mean = sum(values)/len(values)
ss = sum((v-mean)**2 for v in values)
pop_var = ss/len(values)
sample_var = ss/(len(values)-1)
print("Population:", round(pop_var,6), round(math.sqrt(pop_var),6))
print("Sample:", sample_var, math.sqrt(sample_var))
print("NumPy:", np.var(values), np.std(values))
print("NumPy sample:", np.var(values, ddof=1), np.std(values, ddof=1))
assert np.isclose(pop_var, np.var(values))
assert np.isclose(sample_var, np.var(values,ddof=1))
```

np.var and np.std default ddof=0 (denominator N); ddof=1 uses sample divisor n−1. For vectorized feature columns, axis=0 calculates per-feature statistics.

### 16.3 Compare spread and standardization

```python
import numpy as np
import matplotlib.pyplot as plt

low = np.array([4.,5.,5.,5.,6.])
high = np.array([0.,3.,5.,7.,10.])
print("Means:", low.mean(), high.mean())
print("Population SDs:", round(float(low.std()),4), round(float(high.std()),4))
fig,ax=plt.subplots(figsize=(7,3.5))
ax.scatter(low,np.zeros_like(low)-.03,s=62,color="#2563eb",alpha=.7,label="Lower spread")
ax.scatter(high,np.ones_like(high)-.03,s=62,color="#ea580c",alpha=.7,label="Higher spread")
ax.axvline(5,ls="--",color="#64748b",label="Both means = 5")
ax.set(xlabel="Observed value",yticks=[0,1],yticklabels=["Low","High"],ylim=(-.5,1.5),title="Same mean, different variability")
ax.grid(axis="x",alpha=.2)
ax.legend(fontsize=8,loc="upper left")
fig.tight_layout()
plt.show()
```

Duplicate values overlap in the figure. Mean=5 each. Low SD≈0.6325; high SD≈3.4059. Larger SD means more spread under squared-deviation summary; skewed distributions can need additional summaries.

```python
import numpy as np

X = np.array([[2.,100.],[4.,150.],[6.,200.]])
means=X.mean(axis=0)
stds=X.std(axis=0)
if np.any(stds==0):
    raise ValueError("handle constant features first")
Z=(X-means)/stds
print(np.round(Z,4))
print("New means:", np.round(Z.mean(axis=0),6))
print("New population SDs:", np.round(Z.std(axis=0),6))
```

Expected columns standardized to mean near zero and population SD one. Different scaling choices may be appropriate; fit transforms on training split only.

## 17. Conditional probability

### 17.1 Probability fundamentals

Probability quantifies uncertainty under a specified model. It lies in [0,1].

- Experiment: e.g. roll a fair die.
- Outcome: e.g. 4.
- Sample space Ω={1,2,3,4,5,6}.
- Event: subset of outcomes, e.g. even={2,4,6}.
- Complement A^c: event A does not occur.
- A∩B: both occur (intersection).
- A∪B: at least one occurs (union).

For equally likely finite outcomes, P(A)=favorable outcomes / total outcomes. Not all outcomes in real situations are equally likely.

Fair die: P(even)=3/6=1/2; P(roll≥5)=2/6=1/3.
Rules:
- P(Ω)=1, P(empty)=0.
- P(not A)=1−P(A).
- P(A∪B)=P(A)+P(B)−P(A∩B).
- For disjoint/mutually exclusive events, intersection probability 0.
- Probabilities of mutually exclusive exhaustive events add to 1.

### 17.2 Conditional probability

P(A given B) asks probability of A among outcomes satisfying B.

$$
P(A\mid B)=\frac{P(A\cap B)}{P(B)},\quad P(B)>0
$$

Baby example: in 100 fictional students, 40 practice Python; 30 of those also pass a quiz. Probability of passing **given Python practice**=30/40=.75. This is different from overall pass rate.

Use a die. A=even={2,4,6}; B=greater than 3={4,5,6}. Intersection={4,6}. P(A|B)=(2/6)/(3/6)=2/3.

```python
outcomes = set(range(1,7))
A = {n for n in outcomes if n%2==0}
B = {n for n in outcomes if n>3}
p_a_given_b = len(A & B)/len(B)
print("A:", sorted(A), "B:", sorted(B), "both:", sorted(A&B))
print("P(A given B):", round(p_a_given_b,6))
```

Output: A [2,4,6], B [4,5,6], both [4,6], .666667.

### 17.3 Joint, marginal and multiplication rule

From definition, P(A∩B)=P(A|B)P(B)=P(B|A)P(A) when relevant conditioning probabilities are positive.

Example student table (fictional):

| | Pass | Not pass | Total |
|---|---:|---:|---:|
| Practiced | 30 | 10 | 40 |
| Did not practice | 20 | 40 | 60 |
| Total | 50 | 50 | 100 |

- Joint P(practiced and passed)=30/100=.30.
- Marginal P(passed)=50/100=.50.
- P(passed given practiced)=30/40=.75.
- P(practiced given passed)=30/50=.60.

Do not confuse reversal of condition. The data suggests association, not automatically causation (other factors may influence practice and performance).

### 17.4 Independence vs mutually exclusive

Events independent if P(A∩B)=P(A)P(B). If P(B)>0, independence equivalent to P(A|B)=P(A). Two independent fair coin flips: P(first heads and second heads)=.5×.5=.25. Mutually exclusive positive-probability events cannot be independent because intersection is zero but product positive. Pairwise independence vs mutual independence differs for more than two events.

## 18. Bayes' theorem

### 18.1 Baby explanation

A robot starts with a belief about whether email is spam, then sees evidence, such as a keyword. Bayesian reasoning updates the prior belief based on how likely that evidence would be under each possibility.

$$
P(H\mid E)=\frac{P(E\mid H)P(H)}{P(E)}
$$

Where H=hypothesis; E=evidence.
- Prior P(H): belief/probability before observing E.
- Likelihood P(E|H): probability of evidence if H true.
- Evidence/marginal P(E): overall probability of evidence.
- Posterior P(H|E): updated probability after evidence.

For two exhaustive hypotheses H and not H, total probability:

$$
P(E)=P(E\mid H)P(H)+P(E\mid H^c)P(H^c)
$$

### 18.2 Hand example: detecting spam

Suppose among fictional emails:
- P(spam)=0.20.
- P(keyword|spam)=0.90.
- P(keyword|not spam)=0.10.

Then:
- P(not spam)=.80.
- P(keyword)=.90×.20 + .10×.80 = .18+.08=.26.
- P(spam|keyword)=.18/.26≈.6923077.

Baby count visualization, 1000 emails:

| Type | Keyword present | Keyword absent | Total |
|---|---:|---:|---:|
| Spam | 180 | 20 | 200 |
| Not spam | 80 | 720 | 800 |
| Total | 260 | 740 | 1000 |

Among 260 emails with keyword, 180 spam; 180/260≈69.23%. Keyword alone is not proof of spam.

```python
prior=.2
likelihood_if_spam=.9
likelihood_if_not=.1
evidence=likelihood_if_spam*prior+likelihood_if_not*(1-prior)
posterior=likelihood_if_spam*prior/evidence
print(f"Evidence probability: {evidence:.2f}")
print(f"Posterior spam: {posterior:.4f} ({posterior*100:.2f}%)")
```

Output: .26; .6923 (69.23%). This is a hypothetical probability example, not measured email-filter performance.

### 18.3 Visualize impact of base rate

```python
import numpy as np
import matplotlib.pyplot as plt

priors=np.linspace(.001,.999,400)
posteriors=.9*priors/(.9*priors+.1*(1-priors))
fig,ax=plt.subplots(figsize=(6.5,4.4))
ax.plot(priors,posteriors,color="#2563eb",lw=2.5,label="Posterior after keyword")
ax.plot([0,1],[0,1],color="#94a3b8",ls="--",label="Prior without update")
ax.scatter(.2,.18/.26,color="#ea580c",s=60,zorder=3)
ax.annotate("Prior 20% → posterior 69.23%",(.2,.18/.26),xytext=(15,-30),textcoords="offset points")
ax.set(xlabel="Prior P(spam)",ylabel="Posterior P(spam given keyword)",xlim=(0,1),ylim=(0,1.03),title="Bayes: evidence updates the prior")
ax.grid(alpha=.2)
ax.legend(fontsize=8,loc="lower right")
fig.tight_layout()
plt.show()
```

Different prior rates affect posterior even with the same likelihood. Ignoring base rates is a common reasoning error.

### 18.4 AI application — Naive Bayes preview

Naive Bayes classifiers apply Bayes and a conditional independence assumption: given the class, features are assumed independent for calculation. This simplifies likelihood into products. In real language, words can be dependent, so the assumption is approximate; models may still perform well for suitable tasks. Use log probabilities to avoid floating-point underflow from multiplying many tiny values. Smoothing helps avoid zero-frequency issues.

Bayesian inference is broader than the Naive Bayes algorithm. Continuous probability uses densities as appropriate. All posterior conclusions depend on chosen prior, likelihood/model and evidence quality.

## 19. Probability distributions

### 19.1 Random variable

A random variable assigns numerical values to uncertain outcomes. Example X=number of heads in 3 coin flips (0,1,2,3). Distribution describes probabilities of possible values/ranges. A parameter (like p) controls distribution shape.

- Discrete random variables have countable possible values.
- Continuous random variables can range over intervals, represented by density where applicable.
- Some distributions mix discrete and continuous components.

### 19.2 PMF, PDF and CDF

**Probability mass function (PMF):** P(X=x) for discrete x. Nonnegative; sum over all values=1.

**Probability density function (PDF):** f(x) for a continuous distribution with density. Nonnegative; total area under curve=1. Probability over interval [a,b] is integral of density. Density at a single point isn't probability; it may exceed 1. P(X=x)=0 for a continuous random variable with density.

**Cumulative distribution function (CDF):** F(x)=P(X≤x). Applies to both discrete and continuous cases, nondecreasing from 0 to 1 in limits. For continuous case interval probability F(b)−F(a) (endpoints have probability zero). For discrete case inclusive lower endpoint may need F(a−) or sum of masses.

### 19.3 Bernoulli distribution

One experiment with outcomes 1/0 (success/failure), P(success)=p. P(X=1)=p and P(X=0)=1−p.
Mean E[X]=p, variance p(1−p).

### 19.4 Binomial distribution

Number of successes in n independent Bernoulli trials with same p. X∼Binomial(n,p):

$$
P(X=k)=\binom{n}{k}p^k(1-p)^{n-k},\quad k=0,\ldots,n
$$

Combination n choose k = n!/(k!(n−k)!). Means np; variance np(1−p). With 3 fair flips:
P(exactly 2 heads)=3×(.5)²×.5=3/8=.375.

```python
from math import comb
import numpy as np
import matplotlib.pyplot as plt

n,p=3,.5
k=np.arange(n+1)
prob=np.array([comb(n,int(i))*p**i*(1-p)**(n-i) for i in k])
print(prob, "Sum:", prob.sum())
assert np.isclose(prob.sum(),1)
fig,ax=plt.subplots(figsize=(5.8,3.8))
ax.bar(k,prob,color="#2563eb",width=.55)
for x,v in zip(k,prob): ax.text(x,v+.013,f"{v:.3f}",ha="center",fontsize=9)
ax.set(xlabel="Number of heads in 3 fair flips",ylabel="Probability mass",xticks=k,ylim=(0,.46),title="Binomial PMF")
ax.grid(axis="y",alpha=.2)
fig.tight_layout()
plt.show()
```

Expected [0.125,0.375,0.375,0.125]; sum 1. Bernoulli is special case n=1.

### 19.5 Other distributions and AI applications

| Distribution | Type | Parameters | Typical modeling context |
|---|---|---|---|
| Bernoulli | Discrete | probability p | Binary outcome |
| Binomial | Discrete | number n, probability p | Count successes in independent equal-p trials |
| Categorical | Discrete | vector of probabilities | One of K categories/tokens |
| Multinomial | Discrete | trials n, category probabilities | Counts across K outcomes |
| Discrete uniform | Discrete | finite equally likely set | Fair die |
| Continuous uniform | Continuous | endpoints a,b with a<b | Values uniformly spread across interval |
| Poisson | Discrete | rate λ>0 | Count with suitable constant-rate/independence assumptions |
| Exponential | Continuous | rate λ>0 | Waiting time in ideal Poisson process |
| Normal/Gaussian | Continuous | mean μ, SD σ>0 | Bell-shaped variability/approximation in some contexts |

Poisson mean=variance=λ; exponential mean=1/λ and variance=1/λ²; uniform [a,b] mean=(a+b)/2 and variance=(b−a)²/12. These formulae depend on assumptions; e.g. arrival counts with overdispersion may not fit Poisson.

### 19.6 Expected value and variance of random variable

For discrete X:

$$
E[X]=\sum_x xP(X=x),\quad \mathrm{Var}(X)=E[(X-E[X])^2]=E[X^2]-E[X]^2
$$

For a continuous density, replace summation with integration with respect to density. Expected value is long-run mean under suitable conditions, not necessarily possible observed value. Fair die E[X]=(1+...+6)/6=3.5.

```python
import numpy as np

x=np.arange(1,7)
prob=np.ones(6)/6
expected=np.sum(x*prob)
variance=np.sum((x-expected)**2*prob)
print("Expected value:", expected)
print("Variance:", round(float(variance),6))
```

Output: 3.5, approximately 2.916667 (rounding differences possible). Linearity of expectation holds for integrable variables even without independence. Variances of sums require covariance terms unless uncorrelated.

### 19.7 Explore SciPy distributions

```python
from scipy import stats

print("Binomial P(X=2):", stats.binom.pmf(2,3,.5))
print("Binomial P(X≤1):", stats.binom.cdf(1,3,.5))
print("Poisson P(X=0), rate=2:", round(float(stats.poisson.pmf(0,2)),6))
print("Uniform P(X≤.25), range 0–1:", stats.uniform.cdf(.25,loc=0,scale=1))
```

Expected: .375, .5, .135335, .25. For SciPy distributions, check parameterization: e.g. exponential scale is reciprocal rate; normal scale is SD not variance.

## 20. Normal distribution

### 20.1 Bell curve

A normal distribution (Gaussian) is a continuous distribution with parameters mean μ and positive SD σ, symmetric about μ.

$$
X\sim\mathcal N(\mu,\sigma^2),\quad
f(x)=\frac1{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

Mean=median=mode=μ for a normal distribution. Changing μ shifts center; increasing σ widens curve and lowers peak because total area remains 1. It has unbounded real support; some real-world variables (e.g. counts, bounded scores) may not be truly normal. Do not assume normality based solely on mean/SD.

### 20.2 Empirical 68–95–99.7 rule

Under a normal distribution approximately:
- 68.27% within μ±1σ.
- 95.45% within μ±2σ.
- 99.73% within μ±3σ.

Illustrative measurement scores with μ=50, σ=10: approximately 68% between 40 and 60, 95% between 30 and 70, 99.7% between 20 and 80, **if modeled as normal**. This is not a universal rule for arbitrary data.

### 20.3 Standard normal and z-score

Standard normal Z∼N(0,1). If X∼N(μ,σ²), then Z=(X−μ)/σ follows standard normal.

For x=70 under μ=50, σ=10, z=(70−50)/10=2. Means two SD above mean.
P(X≤70)=Φ(2)≈.97725; P(X>70)≈.02275.
A z-score can be computed for any nonconstant numerical dataset; distribution only becomes standard normal if original distribution was normal.

```python
from scipy.stats import norm

mu,sigma=50.,10.
x=70.
z=(x-mu)/sigma
print("z:", z)
print("P(X≤70):", round(float(norm.cdf(x,loc=mu,scale=sigma)),6))
print("P(X>70):", round(float(norm.sf(x,loc=mu,scale=sigma)),6))
for k in [1,2,3]:
    print(f"Within {k} SD:", round(float(norm.cdf(k)-norm.cdf(-k))*100,4), "%")
```

Output: z 2.0; CDF .977250, survival .022750; approximately 68.2689%, 95.4500%, 99.7300%. sf is survival function P(X>x), useful for tail calculations.

### 20.4 Visualize normal density, standard deviation and samples

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

x=np.linspace(-5,5,600)
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
for sigma,color in [(0.6,"#2563eb"),(1.0,"#16a34a"),(1.7,"#ea580c")]:
    axes[0].plot(x,norm.pdf(x,loc=0,scale=sigma),color=color,lw=2,label=f"σ={sigma}")
axes[0].set(title="Same mean, different SD",xlabel="Value",ylabel="Probability density")
axes[0].legend(fontsize=8)
axes[1].plot(x,norm.pdf(x),color="#1e3a8a",lw=2)
for lo,hi,c in [(-3,3,"#dbeafe"),(-2,2,"#93c5fd"),(-1,1,"#2563eb")]:
    selected=(x>=lo)&(x<=hi)
    axes[1].fill_between(x,norm.pdf(x),where=selected,color=c,alpha=.8)
for v in [-3,-2,-1,0,1,2,3]:
    axes[1].axvline(v,color="#64748b",ls=":",lw=.7)
axes[1].set(title="Approx. 68% / 95% / 99.7% within 1 / 2 / 3 SD",xlabel="Standard deviations (z)",ylabel="Density")
for ax in axes: ax.grid(alpha=.15)
fig.tight_layout()
plt.show()
```

Nested shaded areas in right panel represent intervals ±3 (lightest), ±2, ±1 (darkest). Density vertical values are not probabilities; interval area is probability.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

rng=np.random.default_rng(2027)
samples=rng.normal(loc=50,scale=10,size=2000)
x=np.linspace(12,88,500)
fig,ax=plt.subplots(figsize=(7.5,4.5))
ax.hist(samples,bins=32,density=True,color="#93c5fd",edgecolor="white",label="Simulated histogram (n=2000)")
ax.plot(x,norm.pdf(x,loc=50,scale=10),color="#1e3a8a",lw=2.5,label="Theoretical normal PDF")
ax.axvline(50,color="#ea580c",ls="--",label="Population mean 50")
ax.set(xlabel="Simulated value",ylabel="Density",title="Sampling from a normal distribution")
ax.legend(fontsize=8)
ax.grid(axis="y",alpha=.2)
fig.tight_layout()
plt.show()
print("Sample mean:", round(float(samples.mean()),3))
print("Sample SD:", round(float(samples.std(ddof=1)),3))
```

Sample statistics should be near 50 and 10, not exactly. Density=True scales histogram area to one, allowing comparison with theoretical PDF. Results from fixed-seed generator are reproducible within compatible software/runtime behavior; random generator algorithms/version changes may affect exact output.

## 21. Sampling

### 21.1 Population vs sample

A company wants to estimate average model processing time across its future requests. It cannot observe all possible future requests, so collect a representative sample and use statistical inference with appropriate assumptions.

- Sampling frame: list/mechanism from which sample drawn.
- Sampling unit: individual selected item.
- Sample size n: number selected.
- Random sampling: selection according to known random mechanism.
- Representative: sample reflects relevant population characteristics; random selection helps but does not guarantee perfection in one draw.
- Sampling error: variability from observing a sample rather than population.
- Bias: systematic deviation, e.g. selecting only fast requests.
- Larger samples often improve precision under good design but cannot fix systematic selection bias alone.

### 21.2 Sampling methods

| Method | Description | Example/caveat |
|---|---|---|
| Simple random | Every sample of given size equally likely (ideal SRS without replacement) | Randomly choose records from an authorized frame |
| Stratified | Divide into groups and sample within each | Ensure rare categories represented; use weights for unequal sampling fractions when estimating population |
| Systematic | Random start, then every k-th item | Periodic patterns can bias design |
| Cluster | Randomly select clusters, then inspect members | Correlations within clusters affect effective sample size |
| Convenience | Use easily available data | Often selection bias |
| With replacement | Item can be selected multiple times | Bootstrap |
| Without replacement | Each item at most once | Random train/test selection in simple IID setting |

```python
import numpy as np

rng=np.random.default_rng(42)
population=np.arange(1,21)
without=rng.choice(population,size=5,replace=False)
with_replacement=rng.choice(population,size=8,replace=True)
print("Population mean:", population.mean())
print("Without replacement:",without, "unique count:",len(set(without)))
print("With replacement:",with_replacement)
```

Population mean 10.5; first sample has 5 unique values; second permits repeats even if a particular draw happens to have none.

### 21.3 Sampling distribution, LLN and CLT

**Law of large numbers (LLN):** under suitable conditions such as IID observations with finite expectation, sample mean converges toward population mean as n grows. A large sample is not guaranteed exactly equal to true mean.

**Central limit theorem (CLT):** under typical IID finite nonzero variance conditions, the properly centered and scaled sample mean approaches standard normal distribution as n grows, even if individual data are not normal. It concerns distribution of sample means across repeated samples, not raw data becoming normal. Dependence, heavy tails, bias and small samples may complicate applicable results; no universal magic threshold n=30.

**Standard error of mean:** for IID observations with population SD σ, SD of sample mean is σ/√n. Estimate with s/√n when σ unknown, under suitable assumptions. This is not the individual observation SD.

```python
import numpy as np
import matplotlib.pyplot as plt

rng=np.random.default_rng(2027)
# Exponential scale=2 means population mean=2, SD=2.
raw=rng.exponential(scale=2,size=6000)
small=rng.exponential(scale=2,size=(4000,5)).mean(axis=1)
large=rng.exponential(scale=2,size=(4000,40)).mean(axis=1)
fig,axes=plt.subplots(1,3,figsize=(12,3.9))
for ax,data,title in zip(axes,[raw,small,large],["Raw exponential","Means of n=5","Means of n=40"]):
    ax.hist(data,bins=35,density=True,color="#93c5fd",edgecolor="white")
    ax.axvline(2,color="#ea580c",ls="--")
    ax.set(title=title,xlabel="Value / sample mean",ylabel="Density")
    ax.grid(axis="y",alpha=.15)
fig.tight_layout()
plt.show()
print("SD of individual values:",round(float(raw.std()),3))
print("SD of sample means n=5:",round(float(small.std()),3),"Theory:",round(2/np.sqrt(5),3))
print("SD of sample means n=40:",round(float(large.std()),3),"Theory:",round(2/np.sqrt(40),3))
```

Observe: raw distribution skewed, means become more concentrated and approximately bell-shaped. Standard errors approx .894 for n=5 and .316 for n=40; empirical values vary.

### 21.4 Confidence intervals and bootstrap (preview)

A frequentist 95% confidence interval procedure is designed to cover the fixed true parameter in about 95% of repeated comparable samples under its assumptions. It does **not** mean there is a 95% frequentist probability that the fixed parameter lies in one realized interval.

For estimating a normal population mean with unknown σ using independent observations and Student t assumptions:
x̄ ± t_{1−α/2,n−1}×s/√n.

A bootstrap resamples observations with replacement and recalculates statistic to approximate its sampling distribution. IID bootstrap assumes observations appropriately exchangeable/independent; dependent time series/groups need appropriate redesign. Coverage may be poor for small samples, complex statistics or biased sample data.

```python
import numpy as np

data=np.array([7.,8.,9.,10.,12.])
rng=np.random.default_rng(123)
means=rng.choice(data,size=(3000,len(data)),replace=True).mean(axis=1)
print("Observed mean:", data.mean())
print("Illustrative percentile bootstrap interval:", np.round(np.percentile(means,[2.5,97.5]),3))
```

This small illustrative bootstrap interval does not establish coverage for every population. Use statistically appropriate methods for real experiments.

### 21.5 ML sampling and leakage

Train, validation, test split from Day 1:
- Training data fits models and preprocessing.
- Validation helps select settings and compare alternatives.
- Held-out test estimates behavior after final selection.
- Stratified splits help preserve category proportions in suitable classification settings.
- Grouped data (multiple samples from same user) may need grouping to avoid leakage.
- Time series often need chronological splits, not random leakage of future information.
- Assumptions of simple IID sampling can be broken by duplicates, correlated observations, drift and selection bias.
- Random seed supports reproducibility, not proof of validity.

## 22. Correlation and covariance

### 22.1 Covariance — move together?

Covariance describes joint variation of two quantitative variables.

Population formula:

$$
\mathrm{Cov}(X,Y)=E[(X-\mu_X)(Y-\mu_Y)]
$$

Sample covariance:

$$
s_{xy}=\frac{1}{n-1}\sum_i(x_i-\bar x)(y_i-\bar y)
$$

Positive: deviations tend to share sign. Negative: deviations tend to opposite signs. Near zero: little linear co-variation; nonlinear relationships may still exist. Covariance magnitude depends on units/scales; cannot compare arbitrary magnitude across different feature units without considering scale.

### 22.2 Manual calculation

x=[1,2,3], y=[2,4,6]. Means 2 and 4.

| x−x̄ | y−ȳ | Product |
|---:|---:|---:|
| −1 | −2 | 2 |
| 0 | 0 | 0 |
| 1 | 2 | 2 |
| Total | | 4 |

Sample covariance=4/(3−1)=2. Population-form covariance=4/3≈1.3333.

Pearson correlation normalizes by standard deviations:

$$
r=\frac{s_{xy}}{s_x s_y}
$$

Here s_x=1 and s_y=2, r=2/(1×2)=1. Correlation is dimensionless, in [−1,1] for defined Pearson correlation. +1 perfect positive linear relationship; −1 perfect negative linear relationship; 0 no linear correlation, not necessarily independence.

```python
import numpy as np
import math

x=np.array([1.,2.,3.])
y=np.array([2.,4.,6.])
cov=sum((x-x.mean())*(y-y.mean()))/(len(x)-1)
sx=x.std(ddof=1); sy=y.std(ddof=1)
print("Sample covariance:",cov)
print("Correlation:",cov/(sx*sy))
print("Covariance matrix:",np.cov(x,y,ddof=1))
print("Correlation matrix:",np.corrcoef(x,y))
```

Expected covariance 2, correlation 1, covariance matrix [[1,2],[2,4]] and correlation matrix of ones. np.cov default commonly treats each row as variable; with data shaped (examples, features), use rowvar=False. Constant feature has SD=0, correlation undefined. Need paired observations with matching lengths and appropriate handling of missing values.

### 22.3 Visual examples and nonlinear counterexample

```python
import numpy as np
import matplotlib.pyplot as plt

rng=np.random.default_rng(42)
x=np.linspace(-3,3,61)
examples=[(x,x+rng.normal(0,.45,len(x)),"Positive linear"),(x,-x+rng.normal(0,.45,len(x)),"Negative linear"),(x,rng.normal(0,1,len(x)),"Weak linear"),(x,x**2,"Nonlinear dependence")]
fig,axes=plt.subplots(2,2,figsize=(9,7))
for ax,(a,b,title) in zip(axes.flat,examples):
    r=np.corrcoef(a,b)[0,1]
    ax.scatter(a,b,s=19,alpha=.8,color="#2563eb")
    ax.set(title=f"{title}: r={r:.2f}",xlabel="x",ylabel="y")
    ax.grid(alpha=.15)
fig.tight_layout()
plt.show()
```

For symmetric x and y=x², Pearson r≈0 despite perfectly determined y by x. Scatter plots can reveal structure that one number misses. Spearman rank correlation assesses monotonic association, not only linear association; it can capture monotonic nonlinear trends but won't necessarily capture U-shaped dependence either.

### 22.4 Correlation is not causation

Suppose ice cream purchases and outdoor activity are correlated because both depend on warm weather. Temperature is a potential confounder. Other reasons for correlation include causal effects, reverse causality, shared causes, selection bias, coincidence and measurement artifacts. A correlation alone does not establish causal direction.

For AI applications:
- Detect highly redundant features and explore their relationships.
- Inspect feature-target associations without treating them as causal explanations.
- Beware target leakage: features derived from future labels can show suspiciously high correlations.
- Correlated data points violate assumptions of some statistical tests; account for grouping/time.
- Covariance matrices feed PCA and probabilistic models.

## 23. Hypothesis testing fundamentals

### 23.1 Baby explanation

You have a coin claiming fairness. You flip it multiple times and ask: are observed results sufficiently unusual under the assumed fair-coin model to question it? Hypothesis testing is a procedure for evaluating evidence relative to a null model under stated assumptions.

- Null hypothesis H0: specified reference claim (e.g. p=.5).
- Alternative H1: competing claim (e.g. p≠.5).
- Test statistic: quantity calculated from observations.
- Sampling distribution under H0: expected variation of statistic when null and assumptions hold.
- Significance level α: prespecified Type I error control level, commonly .05 in examples, not universally mandated.
- p-value: under H0 and test assumptions, probability of a statistic at least as extreme as observed according to chosen test direction.
- Decision: reject H0 if p≤α (common convention), otherwise fail to reject. Failing to reject is not proving H0.

### 23.2 Type I error, Type II error and power

| Reality / Decision | Reject H0 | Fail to reject H0 |
|---|---|---|
| H0 true | Type I error (false positive) | Correct non-rejection |
| H0 false | Correct detection | Type II error (false negative) |

- α controls probability of Type I error under null for a valid test (at most nominal level for some discrete tests).
- β is probability of Type II error for a specified alternative/effect.
- Power=1−β, probability of detecting specified effect with given design.
- Power depends on effect size, sample size, variability, significance level, design and assumptions.

A small p-value does not prove alternative true; a large p-value may reflect low power, noisy data or null compatibility. It is not probability H0 is true, not effect size, not evidence of practical importance by itself.

### 23.3 Worked exact binomial test: fair coin

Hypothetical 20 independent flips, 16 heads. H0:p=.5, H1:p≠.5 (two-sided). Under H0, X∼Binomial(20,.5). Because fair-coin distribution symmetric, outcomes ≥16 and ≤4 are equally extreme in this setting.

$$
p=2\sum_{k=16}^{20}\binom{20}{k}(0.5)^{20}
=\frac{2(4845+1140+190+20+1)}{1048576}
\approx0.0118179
$$

At prespecified α=.05, reject H0 under independence/random-flip assumptions. This does not prove intentional bias, estimate a causal mechanism or guarantee future flips. For asymmetric binomial nulls, exact two-sided definitions require care; use suitable software rather than automatically doubling one tail.

```python
from math import comb
from scipy.stats import binomtest

manual=2*sum(comb(20,k)*.5**20 for k in range(16,21))
result=binomtest(16,20,p=.5,alternative="two-sided")
print("Manual p:",round(manual,7))
print("SciPy p:",round(float(result.pvalue),7))
print("Decision:","Reject H0" if result.pvalue<=.05 else "Fail to reject H0")
```

Expected 0.0118179, matching SciPy; reject H0 at .05. If α=.01 had been prespecified, fail to reject. Do not change α after observing results just to change conclusion.

### 23.4 One-sample t-test example

Suppose a fictional experiment measures compute time (arbitrary units) for 8 independent runs under comparable conditions; benchmark mean 50. Data [49,51,52,50,53,54,52,51].

H0:μ=50; H1:μ≠50. One-sample t statistic for observations treated as IID normal or suitable approximation with σ unknown:

$$
t=\frac{\bar x-\mu_0}{s/\sqrt n},\quad df=n-1
$$

Here x̄=51.5, SD is sample SD, n=8; compute with SciPy. Under exact normal assumptions null statistic has Student t distribution with 7 degrees of freedom. Small samples need extra caution; assess assumptions. Paired observations or dependent repeated measurements require appropriate analysis.

```python
import numpy as np
from scipy import stats

data=np.array([49,51,52,50,53,54,52,51],dtype=float)
n=len(data)
mean=data.mean()
s=data.std(ddof=1)
se=s/np.sqrt(n)
t=(mean-50)/se
result=stats.ttest_1samp(data,popmean=50,alternative="two-sided")
critical=stats.t.ppf(.975,df=n-1)
ci=(mean-critical*se,mean+critical*se)
print(f"Mean={mean:.4f}; s={s:.4f}; SE={se:.4f}")
print(f"t={t:.4f}; df={n-1}; p={result.pvalue:.6f}")
print(f"95% t interval: [{ci[0]:.4f}, {ci[1]:.4f}]")
print("Decision:","Reject H0" if result.pvalue<=.05 else "Fail to reject H0")
assert np.isclose(t,result.statistic)
```

The numerical calculation yields a mean 51.5 and estimates evidence against benchmark 50. Examine p-value and computed interval when executing the notebook, and report estimated difference 1.5 units with uncertainty. If 95% two-sided interval excludes 50 for this compatible t-test, the matching α=.05 two-sided test rejects. This is illustrative synthetic data, not a real benchmark experiment.

### 23.5 Choosing a test (overview, not mechanical rules)

| Question | Possible test | Important considerations |
|---|---|---|
| One binary rate vs target | Exact binomial test | Independent Bernoulli trials, specified probability |
| One numeric mean vs target | One-sample t-test | Independent observations; normality/large sample suitability |
| Two independent numeric means | Welch two-sample t-test | Independent groups, distribution/mean assumptions; unequal variances allowed |
| Two measurements on matched items | Paired t-test | Analyze paired differences; independent pairs and suitable difference distribution |
| Association of categorical counts | Chi-square independence test | Appropriate independent count observations and expected frequencies; sparse tables may need exact alternatives |
| Linear correlation vs zero | Pearson test | Appropriate paired independence and distributional assumptions for p-value |
| Nonparametric alternatives | Mann–Whitney U, Wilcoxon signed-rank, permutation tests | Hypotheses/assumptions differ; not automatic substitutes for tests of means |

Select one-sided vs two-sided based on question before seeing results. Directional alternative only if opposite direction is not part of decision question and has justified predefinition. For model comparisons, same test examples often imply paired analysis; accuracy differences may use paired categorical methods or bootstrap/permutation procedures suitable to design.

### 23.6 Multiple testing and responsible interpretation

If 20 independent true nulls are tested at α=.05, probability of at least one rejection is 1−.95^20≈64.15% (ideal independence). Control family-wise error or false discovery rate when appropriate, predefine outcomes, avoid p-hacking and report all relevant analyses.

```python
print(round(1-(1-.05)**20,6))
```

Output approximately 0.641514. Independence assumption matters for this calculation. Bonferroni uses α/m per comparison to control family-wise error under broad conditions, often conservative; other methods exist.

### 23.7 AI engineering evaluation checklist

- Identify estimand: what exactly are you estimating?
- Define metrics and practical success threshold ahead of time.
- Use suitable independent/evaluation split, or paired/grouped/temporal design.
- Report sample size, effect size, uncertainty intervals and test assumptions.
- Examine calibration, subgroup performance, errors and real-world implications, not merely p-values.
- Avoid tuning on held-out test, cherry-picking favorable samples or declaring "proven better" from one noisy test.
- Statistical significance differs from business/engineering importance. A tiny effect can be significant with huge n; large-looking uncertain effect may not be significant with small n.
- Reproducibility requires code, data provenance, seeds where appropriate, versions and transparent analysis.

---

# PART D — FOUR PRACTICAL ASSIGNMENTS AND ASSESSMENT

## 24. Four practical assignments

The earlier sections teach each concept independently. These labs combine them into a coherent Day 3 deliverable. Attempt each yourself before reading the reference implementations. The notebook contains a TODO cell for you to replace with your implementation, followed by a worked reference.

### 24.1 Lab 1 — NumPy vector and matrix operations

**Prerequisites:** np.array, shapes, indexing, dot product, transpose, matrix multiplication, identity, inverse, norms and eigenvectors.

**Your task:**

1. Create scalar, vector, matrix and 3-D tensor; report shape/dtype.
2. For a=[1,2,3], b=[4,5,6], calculate addition, subtraction, elementwise multiplication, dot product and vector lengths.
3. Multiply A=[[1,2,3],[4,5,6]] by B=[[7,8],[9,10],[11,12]]. Check shape.
4. Transpose A and explain resulting dimensions.
5. Invert C=[[4,7],[2,6]] and verify C@C_inv≈I.
6. Solve a simple system and verify Ax=b.
7. Compute eigendecomposition of symmetric D=[[2,1],[1,2]], verify Av≈λv.
8. Add assertions for shapes and expected numerical values.

#### Reference implementation

```python
import numpy as np

scalar=np.array(5)
a_tensor=np.zeros((2,3,4),dtype=float)
print("Scalar shape:",scalar.shape,"Tensor shape:",a_tensor.shape,"dtype:",a_tensor.dtype)
assert scalar.ndim==0 and a_tensor.ndim==3

a=np.array([1.,2.,3.])
b=np.array([4.,5.,6.])
print("a+b:",a+b)
print("a-b:",a-b)
print("Elementwise:",a*b)
print("Dot:",a@b)
print("Norms:",np.linalg.norm(a),np.linalg.norm(b))

A=np.array([[1.,2.,3.],[4.,5.,6.]])
B=np.array([[7.,8.],[9.,10.],[11.,12.]])
product=A@B
print("Product:\n",product)
print("Transpose:\n",A.T)

C=np.array([[4.,7.],[2.,6.]])
inverse=np.linalg.inv(C)
print("Inverse:\n",inverse)
rhs=np.array([5.,5.])
M=np.array([[2.,1.],[1.,3.]])
solution=np.linalg.solve(M,rhs)

D=np.array([[2.,1.],[1.,2.]])
values,vectors=np.linalg.eigh(D)
print("Eigenvalues:",values)
print("Solution:",solution)

assert np.allclose(a+b,[5,7,9])
assert np.isclose(a@b,32)
assert product.shape==(2,2)
assert np.allclose(product,[[58,64],[139,154]])
assert A.T.shape==(3,2)
assert np.allclose(C@inverse,np.eye(2))
assert np.allclose(M@solution,rhs)
assert np.allclose(D@vectors,vectors*values)
print("LAB 1: all numerical checks passed")
```

Note eigenvalues can broadcast across eigenvector columns: vectors*values multiplies each column by its corresponding eigenvalue. Matrix shape compatibility is necessary but not sufficient for correct semantics; identify which axis represents examples/features.

### 24.2 Lab 2 — Calculate cosine similarity manually

**Goal:** implement without NumPy for calculation, compare with NumPy result. Guard zero vectors and unequal dimensions.

Expected a=[1,2,3], b=[4,5,6] → approximately .9746318462. Also test:
- [1,0] vs [5,0] → 1.
- [1,0] vs [0,1] → 0.
- [1,0] vs [−1,0] → −1.
- [0,0] vs [1,1] → error.
- [1,2] vs [1] → error.

#### Reference implementation and tests

```python
import math
import numpy as np

def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a)!=len(b):
        raise ValueError("nonempty equal lengths required")
    if not all(math.isfinite(v) for v in [*a,*b]):
        raise ValueError("only finite components allowed")
    # Scale before norm calculation for typical floating-point robustness.
    scale_a=max(abs(x) for x in a)
    scale_b=max(abs(y) for y in b)
    if scale_a==0 or scale_b==0:
        raise ValueError("cosine undefined for zero vector")
    aa=[x/scale_a for x in a]
    bb=[y/scale_b for y in b]
    norm_a=math.sqrt(sum(x*x for x in aa))
    norm_b=math.sqrt(sum(y*y for y in bb))
    dot=sum(x*y for x,y in zip(aa,bb))
    return max(-1.,min(1.,dot/(norm_a*norm_b)))

cases=[
    ([1.,2.,3.],[4.,5.,6.],32/math.sqrt(14*77)),
    ([1.,0.],[5.,0.],1.),
    ([1.,0.],[0.,1.],0.),
    ([1.,0.],[-1.,0.],-1.),
]
for a,b,expected in cases:
    actual=cosine_similarity(a,b)
    np_result=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
    print(a,b,f"score={actual:.10f}")
    assert math.isclose(actual,expected,abs_tol=1e-12)
    assert math.isclose(actual,np_result,abs_tol=1e-12)

for a,b in [([0.,0.],[1.,1.]),([1.,2.],[1.]),([float("nan")],[1.]),([],[])]:
    try:
        cosine_similarity(a,b)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid vectors accepted")
print("LAB 2: all cosine checks passed")
```

This implementation rescales each nonzero vector by its largest absolute component to reduce avoided overflow/underflow in squared norms. Scaling by a positive factor does not change cosine. NumPy comparison is for ordinary-sized test vectors.

### 24.3 Lab 3 — Implement gradient descent without ML libraries

**Goal:** train linear regression y=2x+1 from scratch, calculate initial loss, manually verify first update, evaluate prediction and graph learning curve. Training logic must not use sklearn, PyTorch, TensorFlow, SciPy optimizer or NumPy. math is standard library; NumPy/Matplotlib may be used separately for visualization.

**Requirements:**
- Predict wx+b.
- MSE average squared error.
- Analytic gradients ∂J/∂w and ∂J/∂b.
- Update from same old parameters together.
- Return learned values and history.
- Check trained parameters within tolerance and loss decreased.

#### Reference implementation

```python
import math

def compute_loss(xs,ys,w,b):
    if len(xs)==0 or len(xs)!=len(ys):
        raise ValueError("nonempty matching examples required")
    return sum((w*x+b-y)**2 for x,y in zip(xs,ys))/len(xs)

def gradient_descent(xs,ys,eta=.05,epochs=500):
    if len(xs)==0 or len(xs)!=len(ys):
        raise ValueError("nonempty matching examples required")
    if not math.isfinite(eta) or eta<=0 or type(epochs) is not int or epochs<1:
        raise ValueError("positive finite learning rate and positive integer epochs required")
    if not all(math.isfinite(value) for value in [*xs,*ys]):
        raise ValueError("data must be finite")
    n=len(xs)
    w=b=0.
    history=[compute_loss(xs,ys,w,b)]
    for _ in range(epochs):
        residuals=[w*x+b-y for x,y in zip(xs,ys)]
        dw=2/n*sum(r*x for r,x in zip(residuals,xs))
        db=2/n*sum(residuals)
        # Both gradients computed before either update.
        w,b=w-eta*dw,b-eta*db
        history.append(compute_loss(xs,ys,w,b))
        if not math.isfinite(history[-1]):
            raise ArithmeticError("non-finite training loss")
    return w,b,history

xs=[0.,1.,2.,3.,4.]
ys=[1.,3.,5.,7.,9.]
first_w,first_b,_=gradient_descent(xs,ys,epochs=1)
assert math.isclose(first_w,1.4) and math.isclose(first_b,.5)
w,b,history=gradient_descent(xs,ys)
assert abs(w-2)<1e-5 and abs(b-1)<1e-5
assert history[-1]<history[0]
assert abs((w*5+b)-11)<1e-5
print(f"w={w:.8f}; b={b:.8f}; prediction at 5={w*5+b:.8f}")
print(f"Initial MSE={history[0]:.4f}; final MSE={history[-1]:.12f}")
print("LAB 3: pure Python training checks passed")
```

Initial MSE: (1²+3²+5²+7²+9²)/5 = 33. After 500 epochs with η=.05, w≈2 and b≈1. Change learning rate in your own experiment and inspect loss. In real ML, use held-out examples, standardized features when appropriate, appropriate losses and robust numerical algorithms.

### 24.4 Lab 4 — Visualize a probability distribution

**Goal:** compare a discrete binomial PMF with a continuous normal PDF/histogram. Generate 5000 synthetic normal observations using a fixed seed. Calculate sample mean, standard deviation and empirical fraction within one SD of theoretical mean. Compare to theoretical reference, without assuming exact match.

#### Reference implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng=np.random.default_rng(2027)
mu,sigma=50.,10.
samples=rng.normal(loc=mu,scale=sigma,size=5000)
empirical_mean=float(np.mean(samples))
empirical_sd=float(np.std(samples,ddof=1))
fraction=float(np.mean((samples>=mu-sigma)&(samples<=mu+sigma)))
theory=float(stats.norm.cdf(1)-stats.norm.cdf(-1))
print(f"Sample mean: {empirical_mean:.3f}")
print(f"Sample SD: {empirical_sd:.3f}")
print(f"Empirical within ±1σ: {fraction:.3%}")
print(f"Theoretical: {theory:.3%}")

k=np.arange(11)
discrete=stats.binom.pmf(k,10,.5)
x=np.linspace(10,90,500)
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
axes[0].bar(k,discrete,color="#2563eb",width=.65)
axes[0].set(title="Discrete: Binomial(10, 0.5)",xlabel="Success count",ylabel="Probability mass",xticks=k)
axes[1].hist(samples,bins=35,density=True,color="#93c5fd",edgecolor="white",label="Sample histogram")
axes[1].plot(x,stats.norm.pdf(x,mu,sigma),color="#1e3a8a",lw=2,label="Normal PDF")
within=(x>=mu-sigma)&(x<=mu+sigma)
axes[1].fill_between(x,stats.norm.pdf(x,mu,sigma),where=within,color="#f59e0b",alpha=.35,label="±1 SD region")
axes[1].set(title="Continuous: Normal(50, 100)",xlabel="Value",ylabel="Density")
axes[1].legend(fontsize=8)
for ax in axes: ax.grid(axis="y",alpha=.2)
fig.tight_layout()
plt.show()

assert np.isclose(discrete.sum(),1)
assert len(samples)==5000
# Wide tolerance for this seeded example, not a statistical test.
assert abs(empirical_mean-mu)<1
assert abs(empirical_sd-sigma)<1
assert abs(fraction-theory)<.04
print("LAB 4: distribution and reproducibility checks passed")
```

Note Normal(50,100) uses mean 50 and variance 100 (σ=10). NumPy's normal() and SciPy's scale use standard deviation 10, not variance 100.

### 24.5 Mandatory practical checklist

- [ ] NumPy vector, matrix, tensor creation and inspection.
- [ ] Tested dot products, matrix multiplication, inverse, norm and eigensystem.
- [ ] Manual cosine similarity with zero/mismatch handling.
- [ ] Gradient descent in pure Python; verified calculations and predictions.
- [ ] Generated loss curve and learning-rate comparison.
- [ ] Visualized probability mass and density; compared empirical summary to theory.
- [ ] Explained hypothesis-test result and limitations.
- [ ] Completed and saved mathematics_for_ai.ipynb.
- [ ] Uploaded reviewed Markdown notes and completed notebook to personal GitHub repository.

---

## 25. Independent practice and solutions

Try each without reference code. For numerical answers use exact or close approximations.

| No. | Exercise | Expected task |
|---:|---|---|
| 1 | Identify 7, [1,2,3], [[1,2],[3,4]], shape (5,8,16) | Scalar, vector, matrix, 3-axis tensor |
| 2 | Dot [2,−1,3] with [4,5,2] | Multiply components and sum |
| 3 | Multiply [[1,2],[3,4]] by [[2,1],[0,3]] | Compute four entries |
| 4 | Transpose [[1,2,3],[4,5,6]], state shape | Swap axes |
| 5 | Inverse of [[2,1],[1,2]], check identity | Determinant and inverse |
| 6 | L1, L2 and L∞ of [−6,8] | Compute lengths |
| 7 | Eigenvalues of diagonal [[4,0],[0,2]]; one vector each | Verify Av=λv |
| 8 | Cosine [1,1] and [1,0] | Dot/lengths |
| 9 | Differentiate f(x)=4x³−2x+5 at x=2 | Power/sum rules |
| 10 | Partial derivatives of f(x,y)=x²y+2y² at (3,2) | Hold other variable fixed |
| 11 | Differentiate (2x+1)³ at x=2 | Chain rule |
| 12 | Gradient of x²+4y² at (2,−1) | Vector of partials |
| 13 | MAE, MSE for y=[2,4,6], ŷ=[1,4,8] | Residuals |
| 14 | First GD update from w=4 for J(w)=(w−1)², η=.1 | Local derivative |
| 15 | For same quadratic, η=1.2 from w=4, calculate one step | Interpret overshoot |
| 16 | Mean, median and modes of [1,2,2,3,12] | Center |
| 17 | Population and sample variance of [1,3,5] | Deviations and divisors |
| 18 | Fair die: P(even given roll>3) | Intersection/condition |
| 19 | P(spam)=.1, P(word given spam)=.8, P(word given nonspam)=.2 | Bayes posterior |
| 20 | P(exactly 2 heads in 4 fair flips) | Binomial |
| 21 | x=85, μ=65, SD=10; find z | Standardization |
| 22 | If population SD=12 and n=36 IID, SE(mean) | Standard error |
| 23 | Covariance and Pearson r of x=[1,2,3], y=[3,2,1] | Sample definitions |
| 24 | Test p=.03 with α=.05; what may you conclude? | Correct interpretation |

### 25.1 Solutions and reasoning

1. Scalar shape (), vector (3,), matrix (2,2), tensor (5,8,16), 5×8×16=640 elements.
2. 2×4 + (−1)×5 + 3×2 = 9.
3. [[2,7],[6,15]], row-by-column products.
4. [[1,4],[2,5],[3,6]], shape (3,2).
5. det=4−1=3; inverse=(1/3)[[2,−1],[−1,2]], product identity.
6. L1=6+8=14; L2=√(36+64)=10; L∞=8.
7. λ=4 with vector [1,0]; λ=2 with [0,1].
8. numerator 1, denominator √2×1, cosine=1/√2≈.7071.
9. f'=12x²−2; at 2, 48−2=46.
10. ∂f/∂x=2xy=12; ∂f/∂y=x²+4y=17.
11. u=2x+1, f=u³, derivative 3u²×2=6(2x+1)²; at 2 →6×25=150.
12. Gradient (2x,8y)=(4,−8); negative gradient=(−4,8).
13. Residuals [−1,0,2]; MAE=3/3=1; MSE=5/3≈1.6667.
14. Gradient=2(4−1)=6; w_new=4−.1×6=3.4.
15. w_new=4−1.2×6=−3.2; loss changes from 9 to 17.64; overshoot increases loss.
16. Mean=20/5=4; median=2; mode=2.
17. Mean=3; squared deviations [4,0,4]; population=8/3; sample=8/2=4.
18. B={4,5,6}, even within B={4,6}; 2/3.
19. Evidence=.8×.1+.2×.9=.26. Posterior=.08/.26=4/13≈.307692.
20. choose(4,2)×(.5)^4=6/16=.375.
21. z=(85−65)/10=2.
22. SE=12/√36=2.
23. x deviations [−1,0,1]; y [1,0,−1]; covariance=(−1+0−1)/2=−1; each sample SD=1; r=−1.
24. Reject H0 at specified α under assumptions of valid preplanned test; do not claim null probability 3%, causation, or practical importance.

### 25.2 Code-based verification of selected answers

```python
import numpy as np
import math
from statistics import multimode

assert np.dot([2,-1,3],[4,5,2])==9
assert np.array_equal(np.array([[1,2],[3,4]])@np.array([[2,1],[0,3]]),[[2,7],[6,15]])
assert np.array_equal(np.array([[1,2,3],[4,5,6]]).T,[[1,4],[2,5],[3,6]])
A=np.array([[2.,1.],[1.,2.]])
assert np.allclose(A@np.linalg.inv(A),np.eye(2))
assert np.linalg.norm([-6,8])==10
assert math.isclose((np.array([1.,1.])@np.array([1.,0.]))/math.sqrt(2),1/math.sqrt(2))
assert 12*2**2-2==46
assert np.array_equal([2*3*2,3**2+4*2],[12,17])
assert 6*(2*2+1)**2==150
assert np.array_equal([2*2,8*(-1)],[4,-8])
assert np.isclose(np.mean(np.abs(np.array([1,4,8])-np.array([2,4,6]))),1)
assert math.isclose(4-.1*2*(4-1),3.4)
assert np.mean([1,2,2,3,12])==4 and multimode([1,2,2,3,12])==[2]
assert np.isclose(np.var([1,3,5]),8/3)
assert np.var([1,3,5],ddof=1)==4
assert math.isclose(.8*.1/(.8*.1+.2*.9),4/13)
assert math.comb(4,2)*.5**4==.375
assert (85-65)/10==2 and 12/math.sqrt(36)==2
assert np.isclose(np.cov([1,2,3],[3,2,1],ddof=1)[0,1],-1)
assert np.isclose(np.corrcoef([1,2,3],[3,2,1])[0,1],-1)
print("Selected practice answers verified")
```

---

## 26. Interview questions, revision and assessment

### 26.1 Formula cheat sheet

| Concept | Formula / interpretation |
|---|---|
| Dot product | Σ a_i b_i |
| Matrix product | C_ij=Σ A_ik B_kj |
| Transpose | (A^T)_ij=A_ji |
| Inverse | AA⁻¹=I for nonsingular square A |
| L1 norm | Σ absolute components |
| L2 norm | √Σ x_i² |
| Euclidean distance | L2 norm of a−b |
| Eigenpair | Av=λv, v nonzero |
| Cosine | dot divided by product of L2 norms |
| Derivative | Limit of difference quotient |
| Partial derivative | Change one variable holding others fixed |
| Chain rule | Product/sum of local rates along paths |
| Gradient | Vector of partial derivatives |
| MSE | Average squared residual |
| MAE | Average absolute residual |
| Gradient descent | θ updated by subtracting η times gradient |
| Mean | Σ x_i / n |
| Population variance | Σ(x_i−μ)²/N |
| Sample variance | Σ(x_i−x̄)²/(n−1) |
| SD | √variance |
| Conditional probability | P(A∩B)/P(B) |
| Bayes | likelihood × prior / evidence |
| Binomial | choose(n,k) p^k (1−p)^(n−k) |
| z-score | (x−μ)/σ |
| Standard error | σ/√n (appropriate IID mean model) |
| Sample covariance | Σ paired centered products / (n−1) |
| Pearson r | covariance / product of SDs (consistent denominators) |
| t statistic | (x̄−μ0)/(s/√n) |
| p-value | Extremeness under H0 and assumptions |

### 26.2 Interview-style questions and answers

1. **What is a scalar?** Single value with no array axes.
2. **What is a vector?** Ordered components, often representing features or direction.
3. **Matrix vs tensor?** Matrix has two axes; practical ML tensor is a multidimensional numeric array.
4. **What are shape and dtype?** Axis lengths and element data type.
5. **What does dot product return for two vectors?** Sum of elementwise matched products, a scalar.
6. **When is dot product zero?** For orthogonal nonzero real vectors, or when a vector is zero.
7. **Explain inner dimensions of matrix product.** Number of left columns must match right rows.
8. **Difference between * and @ in NumPy?** Elementwise multiplication vs matrix multiplication.
9. **Is AB=BA always true?** No.
10. **What does transpose do?** Swap matrix rows/columns; 1-D NumPy transpose doesn't create explicit column.
11. **When does inverse exist?** Nonsingular square matrix (full rank).
12. **Why solve rather than invert explicitly?** Direct solve usually more numerically appropriate and efficient.
13. **What is a norm?** Function measuring vector magnitude with norm properties.
14. **L1 vs L2?** Sum of absolute coordinates vs square root of squared sum.
15. **What is Euclidean distance?** L2 norm of difference.
16. **What is eigenvector?** Nonzero vector Av=λv for a scaling λ.
17. **Why PCA uses eigenvalues?** Covariance eigenvectors give variance directions; eigenvalues their variances.
18. **What is cosine similarity?** Normalized dot product measuring angular alignment.
19. **Why is zero vector problematic for cosine?** Zero denominator, direction undefined.
20. **What does derivative measure?** Local instantaneous rate of change.
21. **What is partial derivative?** Differentiate relative to one input, hold other independent inputs fixed.
22. **Why chain rule in neural networks?** Propagate derivatives through composed operations.
23. **What is gradient?** Vector of partial derivatives of a scalar-valued function.
24. **What direction is steepest decrease?** Negative gradient when nonzero in Euclidean geometry.
25. **Does zero gradient imply global minimum?** No; could be max, saddle, local min or flat.
26. **What is MSE?** Average squared errors.
27. **What is MAE?** Average absolute errors, less sensitive to large errors than squared loss.
28. **Why use cross-entropy?** Measure predicted distribution vs targets; useful classification objective.
29. **Backpropagation vs gradient descent?** Compute derivatives vs update parameters.
30. **What is learning rate?** Scale of optimization update.
31. **What happens with excessive learning rate?** Potential overshooting, oscillation or divergence.
32. **What is an epoch?** Typically a pass over training dataset.
33. **Mean vs median?** Arithmetic average vs middle value(s) of ordered data.
34. **What is mode?** Most frequent value(s).
35. **Variance vs SD?** Average squared spread (population form); SD is square root in original units.
36. **Why n−1?** Often used for unbiased population variance estimation from IID sample.
37. **Conditional probability?** Probability of A among outcomes satisfying B.
38. **Independent vs disjoint?** Independence product rule; disjoint events cannot co-occur.
39. **Bayesian prior and posterior?** Belief before and after evidence under a model.
40. **PMF vs PDF?** Discrete probability masses vs continuous density integrated over intervals.
41. **CDF?** Probability random variable ≤ given value.
42. **What parameters define normal distribution?** Mean and positive variance/SD.
43. **What is z-score?** Centered value divided by SD.
44. **What is sampling bias?** Systematic nonrepresentativeness due to sample design/collection.
45. **What is CLT?** Under conditions, centered and scaled sample mean tends toward normal.
46. **Standard error vs standard deviation?** Sampling variability of estimator vs spread of individual values.
47. **Covariance vs correlation?** Joint variation with units vs normalized dimensionless linear association.
48. **Why doesn't zero correlation imply independence?** Nonlinear dependencies can yield zero linear association.
49. **Why not infer causality from correlation?** Confounding, reverse causation and selection may produce association.
50. **What is a p-value?** Under null and assumptions, probability of equally or more extreme test statistic.
51. **What is Type I error?** Rejecting true null.
52. **What is Type II error?** Failing to reject false null for a specified alternative.
53. **What does failure to reject mean?** Not sufficient evidence under test; does not prove null.
54. **95% confidence interval interpretation?** Coverage rate of method over repeated samples under assumptions.
55. **Why report effect size?** Statistical significance need not imply meaningful practical difference.

### 26.3 Closed-notes assessment (30 marks)

Each question is worth 3 points. Write calculations, not only final numbers.

1. Distinguish scalar/vector/matrix/tensor; state output shape of (3,4)@(4,2).
2. Given a=[1,2], b=[3,4], calculate dot, L2 norms and cosine.
3. Find inverse of [[2,0],[0,4]]; explain eigenvalues and a corresponding eigenvector for each.
4. Derivative of f(x)=(2x+1)^2; evaluate at x=3.
5. Given g(x,y)=3x²+y², calculate gradient at (2,−1); update both with η=.1.
6. Compute MSE and MAE for true [2,4], predictions [3,6]; explain why optimizing MSE penalizes larger errors.
7. For [2,4,8], calculate mean, median, sample variance.
8. In binary example, prior=.25, likelihood=.8, alternative likelihood=.2. Calculate posterior.
9. Explain PMF/PDF, normal z-score and why standard error differs from individual standard deviation.
10. Interpret r=−.7 and p=.02 (assume Pearson test against zero, valid assumptions, α=.05 prespecified). State two things you cannot infer from those numbers alone.

**Answer key/marking:**
1. 0/1/2/many axes in ML array sense; output (3,2).
2. dot 11; lengths √5 and 5; cosine=11/(5√5)≈.98387.
3. Inverse [[.5,0],[0,.25]]; λ=2 along [1,0], λ=4 along [0,1].
4. f'=4(2x+1); at 3, 28.
5. ∇g=(6x,2y)=(12,−2); next point (2−1.2,−1+.2)=(.8,−.8).
6. Residuals [1,2]; MSE=(1+4)/2=2.5, MAE=(1+2)/2=1.5; squared errors emphasize larger deviations.
7. Mean 14/3≈4.6667; median 4; sample variance = ( (−8/3)^2+(−2/3)^2+(10/3)^2 )/2=28/3≈9.3333.
8. Evidence .8×.25+.2×.75=.35; posterior .20/.35=4/7≈.5714.
9. PMF discrete mass; PDF continuous density, area is probability; z=(x−μ)/σ; SE estimates spread of sample mean, often s/√n, not raw spread.
10. Negative linear correlation; reject zero-correlation H0 at .05 if assumptions/design valid. Cannot infer causation or probability null true; also not necessarily practical usefulness or external validity.

Target ≥24/30. Review mistakes and re-run relevant labs.

### 26.4 Common errors and fixes

| Problem | Why | Fix |
|---|---|---|
| Matrix dimension mismatch | Inner axes differ | Write shapes before multiplying |
| Unexpected vector transpose | 1-D array has no row/column axis | reshape explicitly |
| Wrong result A*B | Elementwise not matmul | Use @ where appropriate |
| np.linalg.LinAlgError singular | Rank deficient matrix | Check rank/conditioning; use least squares if suitable |
| Incorrect exact comparison | Floating-point rounding | np.isclose/allclose with suitable tolerances |
| Eigenvectors appear different | Sign/order conventions, degenerate eigenspaces | Verify equation Av≈λv |
| Undefined cosine | Zero length or bad input | Validate vectors |
| Wrong slope at x | Incorrect derivative, variable not held fixed | Derive then numerical check |
| Loss increases rapidly | Rate too high, incorrect gradient or scaling | Inspect and reduce step/check gradient |
| Training appears to stop prematurely | Tiny updates/flat gradient, bugs | Check loss curve, gradient magnitude and scales |
| Variance differs across tools | Different ddof divisors | Clarify population vs sample calculation |
| Conditional probability reversed | Different denominator/condition | Write table and condition event first |
| PDF treated as point probability | Continuous probabilities are areas | Use CDF differences/integration |
| Normal assumed automatically | Data shape unknown | Examine distribution and assumptions |
| Correlation missing (nan) | Constant feature, invalid values | Check SD, missingness and valid pairing |
| p-value misinterpreted | Confused with P(H0 given data) | Use exact conditional meaning |
| Notebook fails imports | Wrong kernel/missing package | Select intended environment, install libraries there |
| New random result each time | Seed state/algorithm differences | Use explicit default_rng(seed), record versions |

---

## 27. GitHub deliverable and references

### 27.1 Store Day 3 in repository

```text
AI-Engineering-Journey-2027/
|-- README.md
|-- .gitignore
|-- Day-01-AI-and-Python/
|-- Day-02-Advanced-Python/
|-- Day-03-Mathematics-for-AI/
|   |-- Day-03-Mathematics-and-Statistics-for-AI.md
|   |-- mathematics_for_ai.ipynb
```

Run all notebook cells in order in your intended Python environment. Fill blanks in exercise cells with your own code. Inspect figures, results and outputs, remove sensitive information if you ever use private data, save the notebook. Update root README tracking.

From repository root:

```bash
git status
git add Day-03-Mathematics-for-AI/ README.md
git diff --cached --stat
git commit -m "Complete Day 03 mathematics for AI"
git push
```

Use actual folder names/remote configured earlier. The supplied files are reference learning material; your GitHub creation/upload remains your practical action.

### 27.2 End-of-day reflection

```text
DAY 03 — MATHEMATICS AND STATISTICS FOR AI
Date:
Focused learning time:
Linear algebra concepts I can explain without notes:
Calculus concepts I can explain without notes:
Probability/statistics concepts I can explain without notes:
Lab 1 result:
Lab 2 result:
Lab 3 initial/final loss and learned parameters:
Lab 4 mean, SD and observed distribution:
Hypothesis test interpretation:
Most difficult 3 topics:
Errors encountered and corrections:
Independent practice completed:
Assessment score /30:
GitHub commit:
Questions for Day 4:
```

### 27.3 Official documentation and further reading

- NumPy beginner guide: <https://numpy.org/doc/stable/user/absolute_beginners.html>
- NumPy linear algebra: <https://numpy.org/doc/stable/reference/routines.linalg.html>
- NumPy random Generator: <https://numpy.org/doc/stable/reference/random/generator.html>
- Matplotlib histogram: <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.hist.html>
- SciPy statistical functions: <https://docs.scipy.org/doc/scipy/reference/stats.html>
- SciPy one-sample t-test: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html>
- MIT OpenCourseWare Linear Algebra (Gilbert Strang): <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>
- 3Blue1Brown Essence of Linear Algebra / Essence of Calculus: <https://www.3blue1brown.com/topics/linear-algebra> and <https://www.3blue1brown.com/topics/calculus>
- Google Machine Learning Crash Course: <https://developers.google.com/machine-learning/crash-course>
- NIST Engineering Statistics Handbook, p-values: <https://itl.nist.gov/div898/handbook/prc/section1/prc131.htm>
- NIST confidence intervals: <https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm>
- GitHub Mermaid diagram formatting: <https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams>

These references support continued study. All worked examples and synthetic data are prepared for this lesson, not results of real-world experiments.

**End of Day 03 — Project AI 2027**

Day 4: data science, NumPy, Pandas, EDA, visualization, preprocessing and feature engineering. The mathematics learned today will make data analysis, machine learning, neural networks, embeddings, retrieval and LLM evaluation far easier to understand.
