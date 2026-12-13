# Numpy
import numpy as np

# Standard Import Convention: import numpy as np


# Creating Arrays(The 6 Constructors to Memorize)

''' 
1. np. array()
Eg: np.array([1,2,3])
O/P: [1 2 3]
AI Use: Turning Existing Python lists into arrays

2. np.zeros()
Eg: np.zeros((2,3))
o/p: 2*3 grid 0.0
AI Use: Initializing empty feature tables or biases

3. np.ones()
Eg: np.ones((2,2))
o/p: 2*2 grid of 1.0
AI Use: Creating masks or default weights

4.np.arange()
Eg: np.arange((0,10,2))
o/p: [0 2 4 6 8]
AI use: Evenly spaced integers(stop is excluded)

5. np.linspace()
Eg: np.linspace(0,1,5)
o/p: [0 0.25 0.5 0.75 1]
AI Usage: Exact count of evenly spaced floats(stop is excluded)

6. default_rng()
Eg: rng=np.random.default_rng(42), rng.normal(size=(2,3))
o/p: 2*3 random floats
AI Usage: Reproducible weight init & sunthetic test data
'''
'''
3. The 4 Vital Signs(Inspect Every Array First)
a=np.arraa([[10,20,30],[40,50,60]])
print(a.shape)  # (2, 3)  -> 2 rows, 3 columns
print(a.ndim)   # 2       -> 2 dimensions (a matrix)
print(a.size)   # 6       -> total number of elements (2 * 3)
print(a.dtype)  # int64   -> data type stored in memory

'''
'''
4. Indexing, Slicing & Boolean Masking
a = np.array([
    [10, 20, 30],   # row 0
    [40, 50, 60]    # row 1
])

# 1. Single element [row, col]
a[0, 2]      # -> 30  (row 0, col 2)
a[1, -1]     # -> 60  (row 1, last col)

# 2. Slicing [row_start:row_stop, col_start:col_stop]
# ":" alone means "take everything along this dimension"
a[0, :]      # -> [10, 20, 30]  (entire row 0)
a[:, 1]      # -> [20, 50]      (entire col 1)
a[:, 0:2]    # -> [[10, 20],
             #     [40, 50]]    (all rows, cols 0 and 1; stop=2 is excluded)

# 3. Boolean Masking (filtering by a condition)
mask = a > 25
# mask is: [[False, False, True],
#           [True,  True,  True]]

a[mask]      # -> [30, 40, 50, 60]  (returns a 1D array of matching values)
'''
'''
5. ⚡ Vectorized (Element-Wise) Math
NumPy applies math operators to every element automatically—no for loops needed:

Python
x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([10.0, 20.0, 30.0, 40.0])

x + y        # -> [11., 22., 33., 44.]
x * 2        # -> [2., 4., 6., 8.]
x ** 2       # -> [1., 4., 9., 16.]
np.sqrt(x)   # -> [1., 1.414, 1.732, 2.]
'''
'''
6. 📊 Essential Aggregations (Summarizing Numbers)
Aggregations collapse an array down to summary statistics:

Python
scores = np.array([0.12, 0.78, 0.10])

scores.sum()      # -> 1.0
scores.mean()     # -> 0.3333...
scores.max()      # -> 0.78
scores.argmax()   # -> 1  (the INDEX of the largest value!)
'''

'''
📓 NumPy Notes — Part 2: Reshaping, axis, keepdims & Broadcasting

1. 🔄 Reshaping Arrays (Changing Layout Without Changing Data)


a = np.arange(1, 7)          # [1, 2, 3, 4, 5, 6]  shape: (6,)

b = a.reshape(2, 3)          # [[1, 2, 3],
                             #  [4, 5, 6]]         shape: (2, 3)

# The -1 wildcard: let NumPy compute one missing dimension automatically
c = a.reshape(3, -1)         # shape: (3, 2)  (NumPy solves 6 / 3 = 2)
col = a.reshape(-1, 1)       # shape: (6, 1)  (turns a 1D vector into a column vector)

Method             What It Does                                            Memory Behavior
arr.reshape(r, c)  -Changes dimensions (total .size must stay identical) - Returns a view when memory layout allows
arr.ravel()        -Flattens any N-D array down to 1D                    - Returns a view when possible (fast)
arr.flatten()      -Flattens any N-D array down to 1D                    - Returns an independent copy (safe)
'''
'''
2. 🧭 axis — The #1 Rule to Memorize
- Rule: axis specifies which dimension gets COLLAPSED (squished away).

Command	          Dimension Collapsed	   Direction	Output	      Shape	          Meaning in ML
scores.sum()	   All axes	               Whole grid	 210	      () (scalar)	   Total sum
scores.sum(axis=0) Axis 0 (rows)	       Top ↓ Bottom	 [50, 70, 90]  (3,)	One stat    per column/feature
scores.sum(axis=1)	Axis 1 (cols)	       Left → Right	 [60, 150]	   (2,)	            One stat per row/sample
'''
'''
3. 🧱 keepdims=True (Preventing Silent Shape Crashes)
Normally, summing along an axis removes that dimension: (2, 3) collapses to (2,). Setting keepdims=True replaces the collapsed dimension with 1 instead of deleting it:

Python
row_sums_1d = scores.sum(axis=1)                 # [60, 150]       -> shape (2,)
row_sums_2d = scores.sum(axis=1, keepdims=True)  # [[60], [150]]   -> shape
'''
'''
4. 📡 Broadcasting (Math Between Different Shapes)
Broadcasting lets NumPy perform math on arrays of different shapes by virtually stretching dimensions of size 1—with zero Python loops and without duplicating memory.

X = np.array([
    [10.0, 100.0],
    [20.0, 200.0],
    [30.0, 300.0]
])                           # shape: (3, 2)

col_means = X.mean(axis=0)   # [20., 200.] -> shape: (2,)
centered = X - col_means     # (3, 2) - (2,) -> broadcasts to (3, 2)!
'''
'''
5. 🧩 Stacking Arrays Together
When combining batches or adding new feature columns, these three functions handle most jobs:
a = np.array([[1, 2], [3, 4]])   # (2, 2)
b = np.array([[5, 6], [7, 8]])   # (2, 2)

np.vstack([a, b])                # Stacks vertically (adds rows)    -> shape (4, 2)
np.hstack([a, b])                # Stacks horizontally (adds cols)  -> shape (2, 4)
np.concatenate([a, b], axis=0)   # General form (axis=0 == vstack, axis=1 == hstack)

'''
'''
📓 NumPy Notes — Part 3: Linear Algebra in Code
1. ➕ Dot Product (np.dot / @)
For two 1D vectors of the same length, the dot product multiplies matching positions and sums them up:

Python
u = np.array([1.0, 2.0, 3.0])
v = np.array([4.0, 5.0, 6.0])

# (1*4) + (2*5) + (3*6) = 4 + 10 + 18 = 32.0
dot_val = u @ v
AI meaning: Measures alignment between two vectors (higher positive value = pointing in a similar direction).
'''
'''
2. 📏 Vector Norm / Length (np.linalg.norm)
The L2 norm (Euclidean length) of a vector $\mathbf{v} = (v_1, v_2, \dots, v_n)$ is $\sqrt{v_1^2 + v_2^2 + \dots + v_n^2}$
Python
norm_u = np.linalg.norm(u)          # sqrt(1^2 + 2^2 + 3^2) = sqrt(14) ≈ 3.7417
unit_u = u / np.linalg.norm(u)       # unit vector (length = 1.0, same direction)
AI meaning: Normalizing vectors to unit length makes comparing directions clean and consistent.
'''
'''
3. 🧱 Matrix Multiplication (@)
In NumPy and PyTorch, @ is matrix multiplication (not element-wise *):

Python
X = np.ones((4, 3))    # 4 samples × 3 features
W = np.ones((3, 2))    # 3 features × 2 outputs

out = X @ W            # (4, 3) @ (3, 2) -> shape (4, 2)
# Inner-dimension rule: For (A, B) @ (B, C), the inner numbers (B and B) must match, and the output has shape (A, C).
'''
'''
4. 🎯 Cosine Similarity (The Heart of Vector Search)Cosine similarity measures how similar two vectors are by angle (from -1 to 1), ignoring length:$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\Vert{}\mathbf{a}\Vert{}_2 \, \Vert{}\mathbf{b}\Vert{}_2}$$
Python
def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / max(denom, eps))
AI meaning: Core math behind semantic search, RAG document retrieval, and recommendation embeddings.
'''