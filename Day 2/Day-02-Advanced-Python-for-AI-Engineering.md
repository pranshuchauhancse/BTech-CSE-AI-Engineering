# Project AI 2027 — Day 02: Advanced Python for AI Engineering

**Planned lesson:** Saturday, 2 January 2027  
**Level:** Absolute beginner recap → practical Python engineer  
**Deliverable:** `python_ai_toolkit/` — a reusable Python utility package, sample data, CLI and automated tests.  
**Prerequisite:** Day 1 (AI and Python foundations).  
**Reference environment:** Python 3.12; the supplied toolkit supports Python 3.10 and newer. Examples using `TaskGroup` or newer asyncio timeout contexts require Python 3.11+.  
**Goal:** Graduate from writing isolated statements to organizing, reusing, validating, testing and integrating Python programs.

> **Learning method:** Read → explain aloud like a story → type each example → predict the output → run → change inputs → debug → write your own solution. Do not memorize code without understanding it. Advanced Python today means using foundational concepts in realistic engineering tasks; mastery will require repetition.

---

## Contents

- [0. Prerequisites, revision and setup](#0-prerequisites-revision-and-setup)
- [1. Functions and parameters](#1-functions-and-parameters)
- [2. Lambda functions](#2-lambda-functions)
- [3. Recursion](#3-recursion)
- [4. Modules and packages](#4-modules-and-packages)
- [5. Object-oriented programming](#5-object-oriented-programming)
- [6. Classes and objects](#6-classes-and-objects)
- [7. Inheritance and polymorphism](#7-inheritance-and-polymorphism)
- [8. Exception handling](#8-exception-handling)
- [9. File handling](#9-file-handling)
- [10. CSV and JSON processing](#10-csv-and-json-processing)
- [11. Iterators and generators](#11-iterators-and-generators)
- [12. Decorators](#12-decorators)
- [13. Context managers](#13-context-managers)
- [14. Type hints and dataclasses](#14-type-hints-and-dataclasses)
- [15. Environment variables and API keys](#15-environment-variables-and-api-keys)
- [16. HTTP requests and REST APIs](#16-http-requests-and-rest-apis)
- [17. Asynchronous programming fundamentals](#17-asynchronous-programming-fundamentals)
- [18. Unit testing and debugging](#18-unit-testing-and-debugging)
- [19. Practical work and toolkit walkthrough](#19-practical-work-and-toolkit-walkthrough)
- [20. Independent coding exercises](#20-independent-coding-exercises)
- [21. Interview questions, revision and assessment](#21-interview-questions-revision-and-assessment)
- [22. GitHub and references](#22-github-and-references)

### Suggested time allocation

| Activity | Focused time |
|---|---:|
| Setup and Day 1 knowledge revision | 30 min |
| Functions, lambda, recursion and modules | 1 h 15 min |
| OOP, classes, inheritance and polymorphism | 1 h |
| Exceptions, files, CSV and JSON | 1 h |
| Iterators, generators, decorators and context managers | 1 h 15 min |
| Types, dataclasses, environment and HTTP | 1 h |
| Async, testing and debugging | 1 h |
| Four practical assignments, review and GitHub | 1 h |
| **Total** | **8 h** |

Take regular breaks and use extra time for coding. These are 18 substantial topics; if you cannot explain a concept independently, repeat the lab rather than racing through the timetable.

## 0. Prerequisites, revision and setup

### 0.1 Software prerequisites — offline and online

| Tool | Purpose | Needed today |
|---|---|---|
| Python 3.12 or compatible Python 3 | Execute code | Yes |
| VS Code and Python extension | Organize modules, scripts and debugging | Recommended |
| Jupyter extension/JupyterLab | Experiments and revision notebooks | Optional |
| Git | Track changes locally | Recommended |
| GitHub account/browser | Store notes and toolkit | Yes for final upload |
| Terminal | Run modules, package and tests | Yes |
| Text/CSV editor | Inspect raw input files | Useful |
| Postman | Explore HTTP requests visually | Optional |
| Internet/browser | Public API exercise and package installation | Only for online labs |
| Colab | Alternate browser environment for Python | Optional |

The Python standard library includes `pathlib`, `csv`, `json`, `os`, `functools`, `itertools`, `contextlib`, `dataclasses`, `typing`, `urllib.request`, `asyncio`, `unittest`, `logging` and `pdb`. Do not try to install these modules with pip. The supplied toolkit uses only the standard library.

Optional third-party packages:

| Package | What it does |
|---|---|
| requests | Synchronous HTTP client with a convenient API |
| httpx | Synchronous and asynchronous HTTP client |
| python-dotenv | Load local .env configuration into environment variables |
| pytest | Alternative test runner and test framework |
| ruff | Optional static linting/formatting |
| mypy | Optional static type checker |

Install optional tools only if you will run their labeled examples. There is no GPU, CUDA, paid API, LLM model, Docker or database prerequisite.

### 0.2 Start from the Day 1 environment

In a terminal, navigate to your existing learning repository. If your Day 1 virtual environment already works, activate it. Otherwise make one in the repository root.

```bash
python --version
python -m pip --version
git --version
python -m venv .venv
```

The final command is only needed when creating a new environment. On Windows traditional `python` may instead be `py`; on macOS/Linux it may be `python3`. Use the command that launches your intended Python 3 interpreter.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

If activation is blocked, don't weaken your computer's security globally. Select the environment interpreter in VS Code or run `.\.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (macOS/Linux) directly.

Optional installations, requiring internet unless wheels are cached:

```bash
python -m pip install requests httpx python-dotenv pytest
python -m pip install ruff mypy
```

Check the selected interpreter:

```python
import sys
print(sys.executable)
print(sys.version.split()[0])
```

The executable path identifies which Python will run code. The exact path/version differs per laptop. In VS Code choose **Python: Select Interpreter** and select your intended environment. Terminal commands belong in the terminal, not in ordinary Python code cells.

### 0.3 Today's repository layout

```text
AI-Engineering-Journey-2027/
|-- .gitignore
|-- README.md
|-- Day-01-AI-and-Python/
|-- Day-02-Advanced-Python/
|   |-- Day-02-Advanced-Python-for-AI-Engineering.md
|   |-- python_ai_toolkit/
|   |   |-- README.md
|   |   |-- pyproject.toml
|   |   |-- python_ai_toolkit/
|   |   |-- data/
|   |   |-- tests/
|   |   |-- .gitignore
|   |   |-- .env.example
```

Extract the supplied ZIP into the Day 02 folder. The outer `python_ai_toolkit/` is the project root; the inner folder with the same name is the importable Python package. This is a common flat project layout. You should run commands from the **outer** folder unless instructed otherwise.

### 0.4 Knowledge prerequisites from Day 1

| Concept | Reminder |
|---|---|
| Variable | Name bound to an object, e.g. `score = 10` |
| Type | Determines supported operations, e.g. int, str, list |
| Operators | Arithmetic, comparison, logic, membership |
| Condition | Choose code using if/elif/else |
| Loop | Repeat work with for or while |
| Sequence | Ordered iterable such as list, tuple, string |
| Dictionary | Mapping of keys to values |
| Set | Distinct hashable items |
| Mutability | Lists/dicts can change in place; strings/ints cannot |
| Comprehension | Build collection from iteration + optional filter |
| Indentation | Defines blocks of Python code |
| Calling built-ins | e.g. `len([1,2])` passes an argument |
| Import | Make names from another module available |
| Exception | Runtime error or exceptional condition |
| Git | Record versions locally |

If you do not remember these, run this small revision:

```python
marks = [70, 85, 95]
passed = [m for m in marks if m >= 40]
summary = {"count": len(passed), "average": sum(passed) / len(passed)}
print(summary)
```

Output: `{'count': 3, 'average': 83.33333333333333}` (approximately 83.33).

Before continuing, explain what the comprehension, dictionary, len() and sum() do.

### 0.5 New vocabulary

- **Abstraction:** expose how to use something without requiring knowledge of every detail inside.
- **Reusable code:** code that can solve the same kind of task from many places.
- **Interface/contract:** expected inputs, outputs, errors and guarantees.
- **Dependency:** code or service on which your program relies.
- **Side effect:** externally observable change beyond returning a value, e.g. writing a file.
- **Scope:** region in which a name is accessible.
- **State:** current values held by a program or object.
- **Serialization:** convert values into a storable/transmittable representation.
- **Deserialization:** convert that representation into in-memory values.
- **I/O:** input/output such as files or network; often involves waiting.
- **API:** defined interface allowing software components to communicate.
- **Test:** repeatable check that behavior matches an expectation.
- **Concurrency:** multiple tasks make progress during overlapping time intervals.
- **Parallelism:** multiple computations execute simultaneously.

---

# PART A — REUSABLE FUNCTIONS AND PROGRAM ORGANIZATION

## 1. Functions and parameters

### 1.1 Baby explanation

A kitchen machine receives ingredients, follows a recipe and gives you a meal. A function is a named, reusable unit of behavior. Once defined, you can call it with different inputs instead of writing the same steps repeatedly.

```text
Input arguments -> named function -> computation -> returned result
```

### 1.2 Define and call a function

```python
def greet(name):
    message = f"Hello, {name}!"
    return message

result = greet("Pranshu")
print(result)
```

Output: Hello, Pranshu!

Line by line:

1. `def` begins a function definition.
2. `greet` is the function name.
3. `name` is a parameter, a placeholder for an argument.
4. Colon begins the indented function body.
5. Assignment creates a local name `message`.
6. `return` ends this call and gives a value back.
7. `greet("Pranshu")` calls the function; the literal is an argument.
8. `result` receives the returned string.
9. `print` displays that string.

The body does not execute merely because Python reads the definition. It executes when called. Function definitions themselves are executed to create function objects.

### 1.3 Parameter vs argument

| Term | Example | Meaning |
|---|---|---|
| Parameter | `name` in `def greet(name)` | Name declared by function |
| Argument | `"Pranshu"` in `greet("Pranshu")` | Value supplied to the call |
| Return value | `"Hello, Pranshu!"` | Result made available to caller |
| Function object | `greet` | Callable object without calling |
| Call | `greet(...)` | Execute function behavior |

### 1.4 print vs return

```python
def display_sum(a, b):
    print(a + b)

def add(a, b):
    return a + b

x = display_sum(2, 3)
y = add(2, 3)
print(x)
print(y * 2)
```

Output:

```text
5
None
10
```

A function with no explicit return returns None. Printing is a side effect; returning supports reuse in calculations. Avoid putting print statements everywhere in utility functions; return values and let the caller decide how to display them.

### 1.5 Parameter kinds

```python
def student(name, hours=8):
    return f"{name} studies {hours} hours"

print(student("Pranshu"))
print(student("Asha", 6))
print(student(hours=7, name="Neha"))
```

Outputs: Pranshu studies 8 hours; Asha studies 6 hours; Neha studies 7 hours.

- **Positional arguments:** matched by position.
- **Keyword arguments:** matched by parameter name.
- **Default parameter value:** used when argument omitted.
- A required non-keyword-only parameter cannot normally follow a defaulted one in the same positional parameter group.
- Supplying a parameter twice or omitting a required argument raises TypeError.

### 1.6 Variable-length arguments — *args and **kwargs

```python
def total(*numbers):
    return sum(numbers)

def profile(**details):
    return details

print(total(1, 2, 3, 4))
print(profile(name="Pranshu", topic="AI"))
```

Output: 10 and `{'name': 'Pranshu', 'topic': 'AI'}`.

`*numbers` collects extra positional arguments into a tuple. `**details` collects extra keyword arguments into a dictionary. The names args/kwargs are conventions; the stars define the behavior.

Argument unpacking does the reverse:

```python
def multiply(a, b):
    return a * b

values = [3, 4]
config = {"a": 5, "b": 6}
print(multiply(*values))
print(multiply(**config))
```

Outputs: 12, 30.

### 1.7 Positional-only and keyword-only parameters

```python
def request_config(url, /, method="GET", *, timeout=10):
    return {"url": url, "method": method, "timeout": timeout}

print(request_config("https://example.com", timeout=5))
```

The slash says parameters before it must be positional. A bare star says parameters after it must be passed by keyword. `method` may be positional or keyword. This can make APIs clearer and preserve implementation freedom.

General signature order:

```text
def f(positional_only, /, positional_or_keyword, *args,
      keyword_only, **kwargs):
    ...
```

Default values follow Python's parameter-ordering rules; keyword-only parameters can be required or optional.

### 1.8 Return more than one value

```python
def describe(numbers):
    if not numbers:
        raise ValueError("numbers cannot be empty")
    return min(numbers), max(numbers), sum(numbers) / len(numbers)

low, high, average = describe([70, 80, 90])
print(low, high, average)
```

Output: 70 90 80.0. Python returns one tuple object here; unpacking assigns its items to three names. Validate expectations at the function boundary.

### 1.9 Scope — LEGB

Python looks up names in relevant scopes: Local, Enclosing function, Global module, Builtins (simplified rule for function code; class-body scope has special rules).

```python
message = "global"

def outer():
    message = "enclosing"
    def inner():
        message = "local"
        return message
    return inner(), message

print(outer())
print(message)
```

Output: `('local', 'enclosing')`, then global.

Variables assigned inside a function are normally local. `global` explicitly rebinds a module-level name; `nonlocal` rebinds a name in an enclosing function scope.

```python
def make_counter():
    count = 0
    def increment():
        nonlocal count
        count += 1
        return count
    return increment

counter = make_counter()
print(counter(), counter(), counter())
```

Output: 1 2 3. A **closure** is a function that retains access to relevant enclosing variables after the enclosing function returns. Prefer returning values or using explicit object state rather than unnecessarily modifying global variables.

### 1.10 Python passes object references by assignment

```python
def change_list(items):
    items.append("AI")

def rebind_list(items):
    items = ["new"]
    return items

topics = ["Python"]
change_list(topics)
print(topics)
print(rebind_list(topics))
print(topics)
```

Output: ['Python', 'AI']; ['new']; ['Python', 'AI'].

Parameters become local bindings to supplied objects. Mutating a shared mutable object can affect the caller; rebinding the parameter itself does not replace the caller's binding. This is sometimes described as call by object sharing. It is not traditional pass-by-reference semantics in which a function can automatically rebind the caller's variable.

### 1.11 Mutable default trap

Defaults are evaluated when the function definition executes, not afresh for every call.

```python
def bad_append(item, items=[]):
    items.append(item)
    return items

print(bad_append("AI"))
print(bad_append("ML"))

def safe_append(item, items=None):
    if items is None:
        items = []
    items.append(item)
    return items

print(safe_append("AI"))
print(safe_append("ML"))
```

Output: ['AI']; ['AI', 'ML']; ['AI']; ['ML'].

Use None and create a new mutable value inside the function when you require fresh defaults. Be explicit about whether a caller-provided list is mutated or copied.

### 1.12 Docstrings, pure functions, and higher-order functions

```python
def normalize_text(text: str) -> str:
    """Collapse whitespace and normalize case."""
    return " ".join(text.casefold().split())

print(normalize_text("  HELLO   AI  "))
print(normalize_text.__doc__)

def apply(operation, value):
    return operation(value)

print(apply(len, "Python"))
```

Output: hello ai; the docstring; 6. Docstrings describe intended behavior. Type hints are studied in Section 14. A pure function has no side effects and returns the same result for the same input under its assumptions. `normalize_text` is a simple pure function. `apply` is a higher-order function because it receives another function. Functions are first-class objects: store, pass and return them.

**AI application:** extract reusable preprocessing, validation, prompt-building and evaluation functions. Keep complicated behavior decomposed into small, testable units.

**Practice:** Write average(numbers) with empty-list handling; a function that accepts both a name and configurable greeting; then change the greeting using a keyword argument.

## 2. Lambda functions

### 2.1 Baby explanation

A lambda is a compact anonymous function, useful when you need one small operation, often as an argument to another function.

```python
def square(x):
    return x * x

square_lambda = lambda x: x * x
print(square(5), square_lambda(5))
```

Output: 25 25. Syntax: `lambda parameters: expression`. The expression becomes the return value automatically. A lambda body cannot contain multiple statements; use def for complex logic, multiple steps, detailed docstrings or clearer names. Assigning a lambda to a name is legal, but a named def is often clearer.

### 2.2 Sorting records

```python
students = [
    {"name": "Pranshu", "marks": 88},
    {"name": "Asha", "marks": 95},
    {"name": "Neha", "marks": 80},
]
ranked = sorted(students, key=lambda student: student["marks"], reverse=True)
print([student["name"] for student in ranked])
```

Output: ['Asha', 'Pranshu', 'Neha']. The key function extracts a sortable value from each record; sorted returns a new list and doesn't modify the original.

### 2.3 map, filter and reduce

```python
from functools import reduce

numbers = [1, 2, 3, 4, 5]
print(list(map(lambda n: n * n, numbers)))
print(list(filter(lambda n: n % 2 == 0, numbers)))
print(reduce(lambda a, b: a + b, numbers, 0))
```

Output: [1, 4, 9, 16, 25]; [2, 4]; 15.

- map applies a function to each item and returns an iterator.
- filter keeps items whose predicate is truthy.
- reduce combines items into one result from left to right, starting at an optional initial value.
- List comprehensions and built-in sum are often more readable equivalents. `sum(numbers)` handles this reduction directly.

### 2.4 Lambdas capture names, not snapshots

```python
functions = [lambda: i for i in range(3)]
print([f() for f in functions])
fixed = [lambda i=i: i for i in range(3)]
print([f() for f in fixed])
```

Output: [2, 2, 2]; [0, 1, 2]. Closures refer to the variable; by call time the loop ended. Default-argument binding captures the current object at function creation. Be careful building functions inside loops, including callbacks.

**Practice:** sort a list of sentences by length, normalize strings using map or a comprehension, and compare code readability.

## 3. Recursion

### 3.1 Baby explanation

Imagine nested boxes. To find the toy, open one box, then apply the same task to the box inside. Recursion occurs when a function invokes itself directly or indirectly.

Every well-designed recursive task requires:
- **Base case:** stop with a known answer.
- **Recursive case:** solve a smaller/simpler subproblem.
- **Progress:** guarantee movement toward the base case for valid inputs.

### 3.2 Factorial

For nonnegative integer n, factorial n! equals n × (n-1) × ... × 1. By definition 0! = 1.

```python
def factorial(n):
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if n == 0:
        return 1
    return n * factorial(n - 1)

print(factorial(4))
```

Output: 24.

Call stack trace:

```text
factorial(4) waits for 4 * factorial(3)
factorial(3) waits for 3 * factorial(2)
factorial(2) waits for 2 * factorial(1)
factorial(1) waits for 1 * factorial(0)
factorial(0) returns 1
factorial(1) returns 1
factorial(2) returns 2
factorial(3) returns 6
factorial(4) returns 24
```

A stack frame holds local variables and execution state for each call. A recursive function with insufficient progress eventually hits Python's recursion limit (RecursionError) or other resource limits. Do not arbitrarily raise the recursion limit to solve bad termination.

### 3.3 Iteration vs recursion

```python
def factorial_loop(n):
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative integer")
    result = 1
    for number in range(1, n + 1):
        result *= number
    return result

print(factorial_loop(4))
```

Output: 24. Both use roughly n steps (counting high-level arithmetic operations), but recursive implementation also consumes O(n) call-stack space, while looping uses O(1) additional variables (integers themselves grow). CPython does not automatically eliminate tail-recursion stack frames.

### 3.4 Inefficient recursive Fibonacci and memoization

Fibonacci sequence starts 0, 1 and each following number is the sum of the previous two.

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def fibonacci(n):
    if type(n) is not int or n < 0:
        raise ValueError("nonnegative integer required")
    if n < 2:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

print(fibonacci(10))
```

Output: 55. Without caching, the naive recursion repeats many subproblems and grows roughly exponentially in time. Memoization caches answers for already-seen inputs. For modest n within the cache capacity, the number of distinct computations becomes linear. For very large n, use an iterative approach; memoization does not remove recursion depth. The @ syntax previews decorators in Section 12.

### 3.5 Tree and nested data traversal

```python
def count_leaves(node):
    if isinstance(node, list):
        return sum(count_leaves(child) for child in node)
    return 1

print(count_leaves(["AI", ["ML", ["DL", "NLP"]], "Python"]))
```

Output: 5. Recursive traversal is natural for trees, nested JSON and document structures. This example assumes finite acyclic lists. Cyclic structures need a visited strategy. Day 1's DFS can be implemented recursively; iterative stacks may be safer for very deep structures.

**Practice:** recursive sum from 1 to n, digit sum of a nonnegative integer, and flatten a nested list. Test zero and empty lists.

## 4. Modules and packages

### 4.1 Baby explanation

If functions are recipes, modules are recipe books. Packages are organized shelves containing multiple books. Instead of copying code, import it.

- **Module:** a unit of Python code, commonly one .py file; built-in and extension modules also exist.
- **Package:** a module with a path used to organize submodules/subpackages. A regular filesystem package usually has `__init__.py`; namespace packages may omit it.
- **Library:** a broad term for reusable code.
- **Distribution:** installable release, e.g. a wheel from a package index. Installation name and import name can differ (`python-dotenv` installs `dotenv`).
- **Framework:** provides application structure and often orchestrates how your code is invoked.

### 4.2 Standard-library imports

```python
import math
from statistics import mean
import json as js

print(math.sqrt(81))
print(mean([70, 80, 90]))
print(js.dumps({"topic": "AI"}))
```

Output: 9.0; 80; {"topic": "AI"}.

`import math` binds the module name; `from statistics import mean` binds one object; `as` supplies an alias. Avoid wildcard imports in normal project code, because they obscure where names come from and can collide.

### 4.3 Create your first module (multi-file lab)

Save this as `text_utils.py` in a new learning folder:

```python
def normalize_text(text):
    """Return case-normalized text with collapsed whitespace."""
    return " ".join(text.casefold().split())
```

Save as `run_demo.py` in the same folder:

```python
from text_utils import normalize_text

print(normalize_text(" Hello   AI "))
```

Run `python run_demo.py` from that folder. Expected: hello ai. These separate-file examples must be saved before executing the importing script.

### 4.4 Import execution and __name__

```python
def main():
    print("Program started")

if __name__ == "__main__":
    main()
```

When a file is executed directly as a script, `__name__` is "__main__". When imported normally, it is the module's qualified name. Put command-line execution under this guard, so importing a module exposes functions without starting interactive work or calling services.

Importing a module executes its top-level code once for ordinary cached imports in the process. Modules are tracked in `sys.modules`; imports can be reloaded explicitly, and separate processes have separate module state. Avoid surprising top-level side effects.

### 4.5 How imports find code

Simplified flow:

```text
import package.module
        |
        +-> check already-loaded modules
        +-> import machinery uses finders/loaders
        +-> find package on relevant search paths
        +-> load and initialize module
        +-> bind imported name
```

```python
import sys
import json

print(sys.path[0])
print(json.__file__)
```

Paths differ by environment. Search path commonly includes script/current context and installed standard/third-party locations. Do not give your own file a name like `json.py`, `csv.py`, `requests.py` or `asyncio.py`: it may shadow the library. Avoid patching sys.path as a first resort; use correct working directory, package structure and installation.

### 4.6 Package example

```text
my_app/
|-- run.py
|-- utilities/
|   |-- __init__.py
|   |-- text.py
|   |-- numbers.py
```

`utilities/text.py`:

```python
def clean(text):
    return text.strip().casefold()
```

`utilities/__init__.py`:

```python
from .text import clean
```

`run.py`:

```python
from utilities import clean
print(clean(" AI "))
```

The leading dot is a relative import within the package. Absolute imports specify the full package path. Run `python run.py` from `my_app/`. If an internal package module needs relative imports, run it as a module from its parent, e.g. `python -m package.module`, rather than executing a file directly from inside the package.

### 4.7 pip, venv, pyproject.toml and dependencies

- `venv` isolates installed packages for a project.
- `python -m pip` installs into that Python interpreter's environment.
- `requirements.txt` often lists dependencies for reproducible environments. Exact pins may be appropriate for application environments; library requirements usually define compatible ranges.
- `pyproject.toml` describes packaging/build metadata and tools.
- Editable installation `python -m pip install -e .` makes a local project importable while editing source (details depend on build backend).
- `python -m package` runs its `__main__.py` if provided.
- `pip freeze` lists installed distributions/versions; it may contain more than direct project requirements.
- A source distribution (sdist) contains source/build information; a wheel is a built installation artifact.

```toml
[build-system]
requires = ["setuptools>=65"]
build-backend = "setuptools.build_meta"

[project]
name = "python-ai-toolkit"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = []
```

The actual supplied pyproject also specifies README, package discovery and a command entry point. No third-party runtime dependency is necessary. You do not need to publish to PyPI for Day 2.

**Circular import:** module A imports B and B imports A before needed names are initialized. Avoid tightly coupled modules; extract shared functions into a third module, or restructure dependencies appropriately.

---

# PART B — OBJECT-ORIENTED PROGRAMMING

## 5. Object-oriented programming

### 5.1 Baby example

A student ID form defines what information students have (name and ID) and what actions are possible (show profile). Each actual student is a separate object. Object-oriented programming is a way of organizing related state and behavior together.

| Concept | Baby analogy | Python meaning |
|---|---|---|
| Class | Blueprint/design | Defines attributes and behavior for instances |
| Object/instance | Actual item from blueprint | Concrete object of a class |
| Attribute | Detail about the item | Named value associated with object/class |
| Method | Action the item supports | Callable behavior accessible through object/class |
| State | Current facts about item | Current attribute values |
| Encapsulation | Controls on how internals are accessed | Keep state and operations together; use clear public interfaces |
| Abstraction | Car pedal hides machinery | Expose essential operations, hide implementation details |
| Inheritance | Specialized blueprint builds on another | Subclass gains/overrides superclass behavior |
| Polymorphism | Same button works on different devices | Different objects support a common interface |

Python is multi-paradigm: procedural, functional and object-oriented approaches can coexist. Not every utility should be a class. A simple pure conversion function is often better than an unnecessary class.

### 5.2 Why OOP matters for AI engineering

- A model client can keep configuration and expose predict().
- A dataset object can bundle data-loading behavior.
- A retriever can expose search() while hiding vector-database details.
- A provider interface allows locally mocked and hosted model clients.
- A dataclass can represent a validated message or post.

Later frameworks use instances and class-based abstractions. Today's toolkit stays function-oriented for small transformations and uses a dataclass for API records.

## 6. Classes and objects

### 6.1 First class

```python
class Student:
    def __init__(self, name, hours=0):
        self.name = name
        self.hours = hours

    def study(self, hours):
        if hours < 0:
            raise ValueError("hours must be nonnegative")
        self.hours += hours

    def profile(self):
        return f"{self.name}: {self.hours} hours"

pranshu = Student("Pranshu")
asha = Student("Asha", 2)
pranshu.study(8)
print(pranshu.profile())
print(asha.profile())
```

Output: Pranshu: 8 hours; Asha: 2 hours.

- `class Student:` defines a class object.
- Calling Student(...) constructs an instance. `__new__` handles instance creation; `__init__` initializes the created instance. Beginners often call init the constructor, but this distinction matters.
- `self` is the conventional first parameter of instance methods, referring to the current instance. Python supplies it automatically when calling a bound method, e.g. `pranshu.study(8)`.
- `self.name` and `self.hours` are instance attributes.
- `study` mutates this object's state.
- `profile` returns formatted information.
- Two independently created instances have separate instance attributes unless they intentionally share objects.

### 6.2 Instance attributes vs class attributes

```python
class Learner:
    program = "Project AI 2027"

    def __init__(self, name):
        self.name = name
        self.topics = []

a = Learner("Pranshu")
b = Learner("Asha")
a.topics.append("Python")
print(a.program, b.program)
print(a.topics, b.topics)
```

Output: Project AI 2027 Project AI 2027; ['Python'] [].

Class attributes are looked up on the class if not shadowed by instance attributes. Instance attributes usually store per-object data. Avoid `topics = []` as a class attribute when each learner needs their own list; the mutable list would be shared.

### 6.3 Instance, class and static methods

```python
class Temperature:
    unit = "Celsius"

    def __init__(self, value):
        self.value = value

    def describe(self):
        return f"{self.value} {self.unit}"

    @classmethod
    def from_fahrenheit(cls, fahrenheit):
        return cls((fahrenheit - 32) * 5 / 9)

    @staticmethod
    def is_valid(value):
        return value >= -273.15

t = Temperature.from_fahrenheit(68)
print(t.describe())
print(Temperature.is_valid(20))
```

Outputs: 20.0 Celsius; True.

| Method type | Receives | Typical use |
|---|---|---|
| Instance method | self | Read/change instance state |
| classmethod | cls | Alternate constructor or class-level behavior |
| staticmethod | Neither automatically | Utility logically associated with a class |

The classmethod uses cls so subclasses can construct their own type. Decorator syntax is explained later.

### 6.4 Encapsulation and properties

Python relies on clear conventions, not hard access blocking for ordinary attributes.

```python
class StudySession:
    def __init__(self, minutes):
        self.minutes = minutes

    @property
    def minutes(self):
        return self._minutes

    @minutes.setter
    def minutes(self, value):
        if value < 0:
            raise ValueError("minutes cannot be negative")
        self._minutes = value

session = StudySession(60)
session.minutes = 90
print(session.minutes)
```

Output: 90. Property syntax allows attribute-style use with validation. The setter stores data in `_minutes` to avoid recursively assigning the property itself.

- Public: `name`.
- Single leading underscore: `_name` convention for internal/non-public implementation detail.
- Double leading underscore such as `__name`: triggers class name mangling, mainly to avoid accidental subclass collisions; it is not security/privacy enforcement.
- Special names such as `__init__` are defined by Python protocols, not private attributes.

### 6.5 Special (dunder) methods

```python
class TopicList:
    def __init__(self, topics):
        self.topics = list(topics)

    def __len__(self):
        return len(self.topics)

    def __repr__(self):
        return f"TopicList({self.topics!r})"

    def __str__(self):
        return ", ".join(self.topics)

topics = TopicList(["AI", "Python"])
print(len(topics))
print(topics)
print(repr(topics))
```

Output: 2; AI, Python; TopicList(['AI', 'Python']). Python calls protocol methods for operations like len(), repr(), iteration, addition and context management. `__repr__` aims to be useful for debugging; `__str__` for user-friendly display. Do not store secrets in representations.

### 6.6 Identity vs equality for objects

```python
class Label:
    def __init__(self, text):
        self.text = text

a = Label("AI")
b = Label("AI")
print(a is b, a == b)
```

Output: False False (default equality for this class). Defining value-based `__eq__` can change equality; dataclasses provide value-based equality by default. If you customize equality, consider the hashing contract for use in sets/dictionaries. Mutable value-based records generally should not be hashable.

## 7. Inheritance and polymorphism

### 7.1 Inheritance — "is-a"

```python
class ModelClient:
    def __init__(self, name):
        self.name = name

    def predict(self, text):
        raise NotImplementedError("Subclasses must implement predict")

class EchoClient(ModelClient):
    def __init__(self, name, prefix="Result"):
        super().__init__(name)
        self.prefix = prefix

    def predict(self, text):
        return f"{self.prefix}: {text}"

client = EchoClient("local-demo")
print(client.name)
print(client.predict("AI"))
print(isinstance(client, ModelClient))
```

Output: local-demo; Result: AI; True. This is a mock client, not a trained model.

Superclass (parent) defines shared contract/behavior. Subclass (child) inherits and may override behavior. `super()` delegates according to method resolution order, not merely "the immediate named parent" in multiple-inheritance cases.

### 7.2 Forms of inheritance

- Single: one direct parent.
- Multilevel: superclass → subclass → further subclass.
- Hierarchical: several subclasses of one superclass.
- Multiple: one class inherits from multiple bases.
- Hybrid: combinations of the above.

Python uses method resolution order (MRO), based on C3 linearization, to determine lookup order for multiple inheritance while maintaining consistency.

```python
class A:
    pass
class B(A):
    pass
class C(A):
    pass
class D(B, C):
    pass
print([cls.__name__ for cls in D.mro()])
```

Output: ['D', 'B', 'C', 'A', 'object']. Avoid complicated multiple inheritance until necessary. Use cooperative super() and compatible signatures in mixin hierarchies.

### 7.3 Overriding vs overloading

Overriding means a subclass replaces inherited method behavior. Python does not use Java-style multiple ordinary function definitions with the same name and different signatures: a later definition overwrites the earlier name. Use default parameters, `*args`, explicit distinct methods or dispatch tools. `typing.overload` describes signatures for static type checking, not runtime dispatch.

### 7.4 Polymorphism — one interface, different behavior

```python
class UpperClient:
    def predict(self, text):
        return text.upper()

class LowerClient:
    def predict(self, text):
        return text.lower()

def run_prediction(client, text):
    return client.predict(text)

for model in [UpperClient(), LowerClient()]:
    print(run_prediction(model, "AI Engineering"))
```

Outputs: AI ENGINEERING; ai engineering. These classes share no explicit custom parent. Duck typing focuses on supported behavior: if an object provides the expected operation, it can be used.

### 7.5 Abstract base classes and contract

```python
from abc import ABC, abstractmethod

class TextProcessor(ABC):
    @abstractmethod
    def process(self, text: str) -> str:
        """Process input text."""

class LowercaseProcessor(TextProcessor):
    def process(self, text: str) -> str:
        return text.casefold()

print(LowercaseProcessor().process("AI"))
```

Output: ai. Instantiating the incomplete abstract class raises TypeError. Abstraction establishes a contract; implementations still require behavior tests. Protocols later can describe structural interfaces without inheritance.

### 7.6 Composition — "has-a"

```python
class Cleaner:
    def clean(self, text):
        return " ".join(text.casefold().split())

class Pipeline:
    def __init__(self, cleaner):
        self.cleaner = cleaner

    def run(self, text):
        return self.cleaner.clean(text)

pipeline = Pipeline(Cleaner())
print(pipeline.run("  HELLO   AI "))
```

Output: hello ai. Pipeline has a Cleaner; it does not inherit from Cleaner. Composition is often a flexible alternative to tightly coupled inheritance. Dependency injection supplies collaborators from the outside, allowing tests to substitute fake implementations.

### 7.7 OOP checkpoint

- What happens during object initialization?
- Why does self refer to a particular instance?
- What is the danger of mutable class attributes?
- What is the difference between overriding and overloading?
- Why are properties useful?
- When is composition preferable to inheritance?
- How can a mock client help test an AI application without making a paid API call?

---

# PART C — ROBUST DATA PROCESSING

## 8. Exception handling

### 8.1 Baby explanation

A file may be missing, a student may type letters instead of marks, or the internet may fail. Exception handling allows code to react deliberately to failures rather than silently continuing or crashing without explanation.

| Error type | Example |
|---|---|
| SyntaxError | Invalid Python syntax |
| NameError | Referenced name not defined |
| TypeError | Unsupported operation/type or bad arguments |
| ValueError | Right type but invalid value or failed conversion |
| ZeroDivisionError | Division by zero |
| IndexError | Invalid index |
| KeyError | Missing dict key |
| FileNotFoundError | File not found |
| PermissionError | Access denied |
| OSError | Operating-system/I/O failure |
| JSONDecodeError | Invalid JSON syntax |
| TimeoutError | Operation exceeded a timeout |
| ImportError/ModuleNotFoundError | Import failed |
| AttributeError | Requested attribute absent |
| RecursionError | Recursion depth exceeded |

Syntax errors that prevent a file from parsing cannot be caught by a try block within that unparseable file. Runtime exceptions propagate up the call stack until handled.

### 8.2 try/except/else/finally

```python
raw = "80"

try:
    marks = int(raw)
except ValueError:
    print("Enter valid integer marks")
else:
    print("Converted:", marks)
finally:
    print("Conversion attempt finished")
```

Output: Converted: 80; Conversion attempt finished. Change raw to "hello": the except block runs, else is skipped, finally still executes under normal Python control flow.

| Clause | Role |
|---|---|
| try | Code that might raise an exception |
| except | Handler for matching exception type |
| else | Runs only when try finishes normally without exception |
| finally | Cleanup during normal execution and ordinary stack unwinding |

A return or exception in finally can override existing control flow; avoid returning from finally. Some process termination events cannot run Python cleanup.

### 8.3 Multiple exceptions and safe ordering

```python
def divide_text(a, b):
    try:
        left, right = float(a), float(b)
        return left / right
    except ValueError:
        return "Invalid numeric input"
    except ZeroDivisionError:
        return "Cannot divide by zero"

print(divide_text("10", "2"))
print(divide_text("ten", "2"))
print(divide_text("10", "0"))
```

Outputs: 5.0; Invalid numeric input; Cannot divide by zero. This is user-facing demonstration. In reusable libraries, prefer returning a consistent type and raising an appropriate specific exception; mixed result/error strings can be difficult for callers.

Catch specific types before their parent classes; an earlier broader handler can intercept subclasses. Use `except (ValueError, TypeError) as exc:` to handle either, when the same response is appropriate. Never catch every error just to ignore it.

### 8.4 Raising and custom exceptions

```python
class InvalidMarksError(ValueError):
    """Marks are outside permitted range."""

def validate_marks(value):
    if not 0 <= value <= 100:
        raise InvalidMarksError("marks must be within 0–100")
    return value

try:
    validate_marks(105)
except InvalidMarksError as exc:
    print("Validation failed:", exc)
```

Output: Validation failed: marks must be within 0–100.

A custom exception lets a caller distinguish a domain-specific failure. In the toolkit, CSVFormatError derives from ValueError; APIError derives from RuntimeError.

### 8.5 Exception chaining and propagation

```python
def parse_integer(raw):
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected integer input") from exc

try:
    parse_integer("x")
except ValueError as exc:
    print(str(exc))
    print(type(exc.__cause__).__name__)
```

Output: Expected integer input; ValueError. Explicit `raise ... from exc` preserves the underlying cause for debugging. A bare `raise` within an exception handler re-raises the current exception.

`Exception` covers common application exceptions. `BaseException` also includes KeyboardInterrupt, SystemExit and other special exceptions; avoid broad bare except clauses that suppress these. Log useful context without exposing private input, tokens or credentials.

### 8.6 EAFP vs LBYL

- EAFP: try an operation and handle its specific failure.
- LBYL: check before executing, e.g. check nonempty list before reading first item.

Filesystem/network conditions can change between checking and acting. Use exception handling for actual operations.

### 8.7 Assertions vs input validation

```python
def area(width, height):
    if width < 0 or height < 0:
        raise ValueError("dimensions must be nonnegative")
    result = width * height
    assert result >= 0, "internal invariant failed"
    return result

print(area(3, 4))
```

Output: 12. An assertion checks internal assumptions and can be disabled by optimized execution. Never rely on assert for security, permissions or user-input validation.

## 9. File handling

### 9.1 From RAM to storage

Python values normally live in memory while the process runs. Files persist after process exit. AI applications use files for datasets, prompts, configuration, logs, model artifacts and reports.

- **Text** files are bytes interpreted with an encoding, e.g. UTF-8.
- **Binary** files contain bytes without automatic text decoding.
- **Path** identifies location; absolute paths include a root, relative paths resolve from a current working directory or another explicitly chosen base.
- **File handle** is an object giving access to an open file.
- **Cursor** is the current reading/writing position.

### 9.2 pathlib and directories

```python
from pathlib import Path

path = Path("learning") / "notes.txt"
print(path.name)
print(path.suffix)
print(path.parent)
print(Path.cwd())
```

Output: notes.txt; .txt; learning; current directory. Path joins are portable. `Path.cwd()` returns working directory, not necessarily the script's directory. In a normal .py file, `Path(__file__).resolve().parent` identifies that script's folder; __file__ may be unavailable in notebooks/REPL.

Useful operations:
- `path.exists()`, `is_file()`, `is_dir()` inspect paths.
- `mkdir(parents=True, exist_ok=True)` creates a folder and parents.
- `glob("*.txt")` searches matching files.
- `read_text(encoding="utf-8")`, `write_text(...)` convenient small text operations.
- `read_bytes()`, `write_bytes(...)` operate on binary data.
- `resolve()` obtain an absolute resolved path.
- `unlink()` deletes a file: use deliberately only on intended files.

### 9.3 open modes

| Mode | Meaning |
|---|---|
| r | Read text; requires existing file |
| w | Write; creates or truncates file |
| a | Append at end; creates file if absent |
| x | Exclusive creation; fails if file exists |
| b | Binary modifier, e.g. rb, wb |
| t | Text modifier (default) |
| + | Read and write, e.g. r+, w+; beware truncation with w+ |

Use explicit UTF-8 for text, no encoding argument in binary mode. Use `with` to close the handle even when an exception occurs; Section 13 explains the protocol.

### 9.4 Write, read and append — safe temporary demo

The next examples use temporary folders so they do not change your real notes. The folder is automatically deleted when the demonstration ends.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "notes.txt"
    with path.open("w", encoding="utf-8") as file:
        file.write("AI\n")
    with path.open("a", encoding="utf-8") as file:
        file.write("Python\n")
    with path.open("r", encoding="utf-8") as file:
        print(file.read(), end="")
```

Output:
```text
AI
Python
```

Each open returns a file object; write returns a count of characters written for text. Newlines are explicit.

### 9.5 Reading methods and streaming

```python
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as folder:
    path = Path(folder) / "data.txt"
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")
    with path.open(encoding="utf-8") as file:
        print(file.readline().strip())
        print([line.strip() for line in file])
        file.seek(0)
        print(file.read(3))
```

Outputs: one; ['two', 'three']; one. `read()` reads remaining content, `read(n)` reads up to n characters in text mode, `readline()` reads a line, `readlines()` builds a list of remaining lines, and direct iteration reads line by line. The cursor moves. Binary offsets and text positions differ; in text mode use allowed seek operations such as seek(0) or a cookie from tell(). Iterating is preferable for very large files rather than loading all content.

```python
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as folder:
    path = Path(folder) / "bytes.bin"
    path.write_bytes(b"AI\x00")
    print(path.read_bytes())
```

Output: b'AI\x00'. This is a byte sequence including a zero byte, not ordinary text.

### 9.6 File handling pitfalls

- w overwrites/truncates; use x if accidental overwriting is unacceptable.
- Use explicit paths and validate uploaded filenames; do not let untrusted input traverse outside an approved directory.
- Handle missing paths, permission errors and decoding errors deliberately.
- For CSV use newline="" when opening files.
- Large files require streaming or chunking, not necessarily read() or a full list.
- Avoid loading untrusted executable formats such as pickle; pickle deserialization can execute code.
- Use temporary files and replacement for important outputs when appropriate; atomic replacement is not a full durability or concurrency guarantee.
- Keep user/sensitive data out of Git and debugging logs.

## 10. CSV and JSON processing

### 10.1 CSV (Comma-Separated Values)

CSV represents table-like records in text, commonly with a header row.

```csv
id,name,topic,hours
001,Pranshu,Python,8
002,Asha,"AI, ML",6
003,Neha,AI,7
```

The quoted value "AI, ML" contains an actual comma inside a field. Splitting lines using `line.split(",")` would misinterpret it. Quoted fields may also contain line breaks or escaped quote characters. CSV dialects vary (delimiter, quote settings, line endings).

### 10.2 csv.reader and csv.DictReader

```python
import csv
from io import StringIO

source = StringIO('id,name,topic\n001,Pranshu,"AI, ML"\n')
reader = csv.reader(source)
print(next(reader))
print(next(reader))

source.seek(0)
records = list(csv.DictReader(source))
print(records)
```

Output:
```text
['id', 'name', 'topic']
['001', 'Pranshu', 'AI, ML']
[{'id': '001', 'name': 'Pranshu', 'topic': 'AI, ML'}]
```

StringIO is an in-memory text stream, useful for examples/tests. DictReader treats the initial row as field names by default. By default CSV reader values are strings. Do not assume IDs/numeric strings should be automatically converted: "001" may be a meaningful identifier.

For real files:

```python
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "students.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "name", "hours"])
        writer.writeheader()
        writer.writerow({"id": "001", "name": "Pranshu", "hours": 8})
    with path.open("r", encoding="utf-8", newline="") as file:
        print(list(csv.DictReader(file)))
```

Output: [{'id': '001', 'name': 'Pranshu', 'hours': '8'}].

`csv.writer` writes lists/sequences; `DictWriter` writes mappings in specified field order. `newline=""` allows csv module to handle newline conventions and quoted newlines correctly. `delimiter=";"` is an example of dialect customization. `utf-8-sig` input encoding handles a UTF-8 byte-order mark sometimes produced by spreadsheet tools.

### 10.3 Data validation and CSV pitfalls

By default DictReader can silently accommodate malformed rows: surplus fields may appear under a special key and missing ones may map to None. Duplicate field names can overwrite values. Validate unique/nonempty headers and row length explicitly when correctness matters.

CSV is a representation, not a schema. You must decide which columns are strings, integers, floats, timestamps, booleans or missing values. Avoid automatically interpreting all numeric-looking strings. When exporting text from untrusted sources for spreadsheet viewing, formula injection can be a concern; treat spreadsheet-bound exports separately and sanitize according to a defined policy.

### 10.4 JSON (JavaScript Object Notation)

JSON is a text data interchange format used extensively in REST APIs, model tool arguments, task configs and metadata. It supports objects, arrays, strings, numbers, booleans and null.

```json
{
  "name": "Pranshu",
  "day": 2,
  "topics": ["Python", "AI"],
  "is_learning": true,
  "error": null
}
```

JSON differs from Python literal syntax: string/keys require double quotes, booleans are true/false, null maps to None, and trailing commas/comments are not valid standard JSON.

| Python | JSON |
|---|---|
| dict (string keys preferred) | object |
| list, tuple | array |
| str | string |
| int, float | number |
| True, False | true, false |
| None | null |
| set, datetime, arbitrary object | Not supported directly; convert explicitly |

Round-tripping can change types (tuple becomes list, non-string dictionary keys may become strings). Standard JSON does not define NaN or Infinity; set `allow_nan=False` for strict JSON serialization in Python.

### 10.5 dumps vs dump; loads vs load

```python
import json

record = {"name": "Pranshu", "day": 2, "active": True}
serialized = json.dumps(record, indent=2, ensure_ascii=False)
print(serialized)
restored = json.loads(serialized)
print(restored["day"], type(restored["active"]).__name__)
```

Output: formatted JSON with "active": true, followed by 2 bool.

| Function | Operation |
|---|---|
| json.dumps(obj) | Python object → JSON string |
| json.dump(obj, file) | Python object → JSON written into file |
| json.loads(text) | JSON string/bytes → Python values |
| json.load(file) | Read JSON from file → Python values |

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "student.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump({"name": "प्रांशु", "hours": 8}, handle,
                  ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("r", encoding="utf-8") as handle:
        record = json.load(handle)
    print(record["hours"])
```

Output: 8. ensure_ascii=False preserves non-ASCII characters visibly in UTF-8 text; indent=2 adds formatting. Parsing only checks JSON syntax; validate required fields/types afterwards. For untrusted inputs, enforce size and resource limits.

### 10.6 JSON arrays vs JSON Lines (JSONL)

A JSON array contains all records in one JSON document. JSONL stores one JSON value per line, often used for large datasets and training examples.

```jsonl
{"text":"AI is useful","label":"positive"}
{"text":"Python is fun","label":"positive"}
```

The two lines together are JSONL, not one valid JSON document. Read each nonempty line with json.loads; write each record followed by newline. For large data, streaming formats can be useful. Do not confuse standard JSON with JSONL.

### 10.7 CSV → JSON converter preview

```python
import csv
import json
from io import StringIO

csv_text = "id,name,hours\n001,Pranshu,8\n002,Asha,6\n"
records = list(csv.DictReader(StringIO(csv_text)))
print(json.dumps(records, indent=2))
```

Output: JSON array of two objects, IDs and hours as strings. This tiny example illustrates the main transformation, but does not validate CSV structure. Section 19 and the supplied toolkit implement validation, strict quoting, safe output replacement, error propagation and tests.

---

# PART D — ADVANCED PYTHON BUILDING BLOCKS

## 11. Iterators and generators

### 11.1 Iterable vs iterator — baby explanation

Imagine a playlist. The playlist is a collection you can visit; the music player has a current position. An **iterable** can provide an iterator. An **iterator** produces the next item and maintains iteration state.

- Iterable: list, tuple, string, dictionary, set, range, open file and many other objects.
- Iterator: object supporting `__iter__()` (returns itself) and `__next__()` (returns next value or raises StopIteration).
- `iter(obj)` requests an iterator; `next(it)` gets one item.
- Every iterator is iterable, but not every iterable is an iterator.

```python
topics = ["AI", "Python", "ML"]
it = iter(topics)
print(next(it))
print(next(it))
print(next(it))
print(next(it, "Finished"))
```

Output: AI; Python; ML; Finished. Without the default argument, next on an exhausted iterator raises StopIteration. A new iter(topics) can restart from the beginning; calling iter on an existing iterator generally returns the same exhausted/current iterator.

### 11.2 How for loops work under the hood

```python
items = ["AI", "Python"]
iterator = iter(items)
while True:
    try:
        item = next(iterator)
    except StopIteration:
        break
    print(item)
```

Output: AI; Python. This illustrates the iteration protocol; prefer a for-loop for usual iteration because it handles StopIteration automatically. enumerate, zip, map and filter provide iterator-based operations.

### 11.3 Build a custom iterator

```python
class Countdown:
    def __init__(self, start):
        if type(start) is not int or start < 0:
            raise ValueError("start must be a nonnegative integer")
        self.current = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.current == 0:
            raise StopIteration
        value = self.current
        self.current -= 1
        return value

print(list(Countdown(3)))
```

Output: [3, 2, 1]. The object remembers its count. Since it is its own iterator, it is one-pass. A container that can be iterated repeatedly would instead return a new iterator each time.

### 11.4 Generators and yield

A generator function contains yield. Calling it creates a generator object; its body generally begins when advanced. The function suspends execution at each yield and resumes later with local state preserved.

```python
def countdown(start):
    while start > 0:
        yield start
        start -= 1

gen = countdown(3)
print(next(gen))
print(next(gen))
print(list(gen))
```

Output: 3; 2; [1]. Calling next resumes the generator after the previous yield. Using return in a generator stops it (internally StopIteration); returning a value isn't the same as yielding it. Generators are one-pass iterators.

### 11.5 List vs generator

```python
squares_list = [n*n for n in range(5)]
squares_gen = (n*n for n in range(5))
print(squares_list)
print(next(squares_gen))
print(list(squares_gen))
print(list(squares_gen))
```

Output: [0, 1, 4, 9, 16]; 0; [1, 4, 9, 16]; [].

| List | Generator |
|---|---|
| Typically materializes all items | Produces items lazily |
| Can index/slice and iterate repeatedly | One-pass, no normal random indexing |
| Useful for small collections and repeated access | Useful for streams and large datasets |
| Immediate computation | Work happens as values are consumed |

Generators reduce unnecessary materialization, but still may use memory internally; a generator that accumulates all values defeats the benefit. Side effects may happen late, and conversion errors can be delayed until consumption.

### 11.6 yield from, itertools and batching

```python
def flatten_once(groups):
    for group in groups:
        yield from group

print(list(flatten_once([[1, 2], [3, 4]])))
```

Output: [1, 2, 3, 4]. yield from delegates iteration to a sub-iterable. itertools provides building blocks such as islice, chain, count, repeat and product. Some iterators are infinite; always bound consumption when appropriate.

```python
from itertools import islice

def batches(items, size):
    if type(size) is not int or size <= 0:
        raise ValueError("size must be positive")
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch

print(list(batches(range(7), 3)))
```

Output: [[0, 1, 2], [3, 4, 5], [6]]. The assignment expression `:=` binds the value while testing it. The toolkit's chunked() validates its size immediately and returns an inner generator, because raising inside a generator function normally occurs when it is first advanced.

### 11.7 Streaming file records

```python
import json
from tempfile import TemporaryDirectory
from pathlib import Path

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)

with TemporaryDirectory() as folder:
    path = Path(folder) / "records.jsonl"
    path.write_text('{"text":"AI"}\n{"text":"Python"}\n', encoding="utf-8")
    for record in read_jsonl(path):
        print(record["text"])
```

Output: AI; Python. The file is open while the generator is suspended. Fully consume generator or explicitly close it if stopping early and owning its resource. Use context-managed designs for resources whose release must be deterministic.

Generator advanced awareness: send() can resume a suspended generator with a value, throw() injects an exception, close() requests termination. Normal applications mostly use yield, for-loops and lazy processing. Use async generators for asynchronously arriving data (Section 17).

**AI application:** progressively read dataset records, batch model inputs and stream output tokens instead of loading everything into memory.

## 12. Decorators

### 12.1 Baby explanation

Imagine wrapping a gift. The gift remains inside, while wrapping adds presentation. A decorator wraps or transforms a callable (or class) to add behavior without changing every caller.

We need first-class functions and closures. Remember: passing `greet` passes the function; `greet()` calls it.

### 12.2 Function wrapper

```python
from functools import wraps

def announce(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("Starting", func.__name__)
        result = func(*args, **kwargs)
        print("Finished", func.__name__)
        return result
    return wrapper

def greet(name):
    return f"Hello, {name}"

greet = announce(greet)
print(greet("Pranshu"))
```

Output:
```text
Starting greet
Finished greet
Hello, Pranshu
```

A decorator receives original function; wrapper can run work before/after, call original, return result, then decorator returns wrapper. `functools.wraps` copies useful metadata, setting a `__wrapped__` reference, so debugging and introspection are clearer. It does not automatically enforce signature compatibility at runtime.

### 12.3 @ syntax

```python
from functools import wraps

def traced(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("Calling", func.__name__)
        return func(*args, **kwargs)
    return wrapper

@traced
def add(a, b):
    return a + b

print(add(2, 3))
print(add.__name__)
```

Output: Calling add; 5; add. This is approximately equivalent to defining add normally then rebinding it to traced(add). Decorator expressions execute during definition, wrapper runs during calls.

### 12.4 Decorators with arguments

```python
from functools import wraps

def repeat(times):
    if type(times) is not int or times < 1:
        raise ValueError("times must be a positive integer")
    def decorate(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = None
            for _ in range(times):
                result = func(*args, **kwargs)
            return result
        return wrapper
    return decorate

@repeat(2)
def hello():
    print("Hello")
    return "done"

print(hello())
```

Output: Hello; Hello; done. The outer function receives configuration, the middle function receives the original function, the inner wrapper executes per call. Repeating arbitrary side-effecting operations can be unsafe; this wrapper is for a harmless demonstration.

### 12.5 Stacking decorators

```python
from functools import wraps

def tag(label):
    def decorate(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            print(label, "before")
            value = func(*args, **kwargs)
            print(label, "after")
            return value
        return wrapper
    return decorate

@tag("outer")
@tag("inner")
def work():
    print("work")

work()
```

Output: outer before; inner before; work; inner after; outer after. The lower decorator applies first at definition; wrapper calls flow from outer to inner.

### 12.6 Practical timing decorator

```python
from functools import wraps
from time import perf_counter

def timed(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            print(f"{func.__name__}: {elapsed:.6f} seconds")
    return wrapper

@timed
def sum_squares(n):
    return sum(x*x for x in range(n))

print(sum_squares(5))
```

Output: timing line (varies) then 30. perf_counter is a monotonic performance clock suitable for elapsed-time measurements. finally reports elapsed time even if the wrapped function raises. Avoid logging all inputs/outputs; they may contain secrets.

### 12.7 Common built-in/library decorators

- `@property`: computed or validated attribute.
- `@classmethod`: method bound to class.
- `@staticmethod`: method not automatically passed instance/class.
- `@dataclass`: generates class methods based on fields.
- `@functools.lru_cache`: cache repeated calls with hashable arguments.
- `@contextlib.contextmanager`: convert a qualifying generator function into context-manager factory.

Caching impure functions, API calls or user-sensitive data without a correct key/lifetime may yield stale or privacy-sensitive results. Bound cache size and consider invalidation. An async function requires an async-aware decorator; a synchronous wrapper that only returns a coroutine does not measure the awaited computation.

**AI example:** add tracing, timing and input validation around a model call; do not hide retries, costs or errors from callers. Retry only bounded, appropriate requests and handle rate-limit policy.

## 13. Context managers

### 13.1 Baby explanation

Enter a library, borrow a book, return it when leaving. A context manager establishes a context and guarantees a cleanup attempt when normal control flow leaves the block, including exceptions.

```text
with resource as handle:
    work
# cleanup after leaving block
```

It helps manage file handles, locks, network clients, temporary directories, transactions and resource scopes.

```python
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as directory:
    path = Path(directory) / "example.txt"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("AI")
    print(handle.closed)
print(path.exists())
```

Output: True; False. The file handle closes at the inner block's end. TemporaryDirectory removes the temporary directory on exit.

### 13.2 __enter__ and __exit__

```python
class DemoContext:
    def __enter__(self):
        print("Acquire")
        return "resource"

    def __exit__(self, exc_type, exc_value, traceback):
        print("Release")
        return False

with DemoContext() as resource:
    print("Use", resource)
```

Output: Acquire; Use resource; Release. Python calls enter and binds the return value to resource. On exit it passes exception type, value and traceback (None for normal exit). Returning False/None propagates any exception; returning truthy suppresses it. Suppress exceptions only deliberately when safe. If enter itself fails, exit is not generally invoked by with; enter must arrange cleanup of partially acquired resources.

### 13.3 contextlib.contextmanager

```python
from contextlib import contextmanager
from time import perf_counter

@contextmanager
def measure(label):
    start = perf_counter()
    try:
        yield
    finally:
        print(f"{label}: {perf_counter() - start:.6f}s")

with measure("Calculation"):
    print(sum(range(10)))
```

Output: 45, then a variable timing line. Generator-based context managers yield exactly once; code before yield is setup and finally handles cleanup. Exceptions inside the block are sent into the generator at the yield.

### 13.4 Contextlib tools

- `closing(resource)`: closes resource through close() on exit.
- `suppress(SpecificError)`: suppress a deliberately expected exception, e.g. optional cleanup FileNotFoundError.
- `ExitStack`: manage a dynamic number of resources and cleanup callbacks in reverse order.
- `asynccontextmanager`: async resource management using async generator.

```python
from contextlib import suppress
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as folder:
    absent = Path(folder) / "not-created.txt"
    with suppress(FileNotFoundError):
        absent.unlink()
    print("Optional cleanup complete")
```

Output: Optional cleanup complete. This suppression is narrowly scoped to deletion of a known temporary absent file; do not use broad suppression around application logic.

## 14. Type hints and dataclasses

### 14.1 Type hints

Baby analogy: a box label says "contains books", but unless someone checks the label it does not physically prevent other items entering. Type hints annotate intended types; ordinary Python does not automatically enforce them.

```python
def add(a: int, b: int) -> int:
    return a + b

name: str = "Pranshu"
topics: list[str] = ["AI", "Python"]
hours: dict[str, int] = {"Day 2": 8}

print(add(2, 3))
print(add("AI", " ML"))  # Runs, but violates the annotated contract.
```

Outputs: 5; AI ML. A checker should flag the second call; Python still performs string concatenation. Type hints do not substitute for input validation.

### 14.2 Useful annotation forms

| Annotation | Meaning |
|---|---|
| int, str, bool, float | Basic types |
| list[str] | List of strings |
| dict[str, int] | String keys to integer values |
| tuple[int, str] | Two fields of specified types |
| tuple[int, ...] | Arbitrary-length integer tuple |
| set[str] | Set of strings |
| `str \| None` | String or absent value (Python 3.10+) |
| Optional[str] | Equivalent union with None |
| Any | Opt out of many static checks at that position |
| Callable[[str], int] | Callable accepting str and returning int |
| Iterable[str] | Can iterate over strings |
| Iterator[str] | Iterator producing strings |
| Literal["GET", "POST"] | One of those literal values |
| TypeVar | Type parameter for generic relationships |

```python
from collections.abc import Iterable, Callable
from typing import TypeVar

T = TypeVar("T")

def first(items: list[T]) -> T | None:
    return items[0] if items else None

def total(numbers: Iterable[int]) -> int:
    return sum(numbers)

def run(fn: Callable[[str], int], value: str) -> int:
    return fn(value)

print(first(["AI", "ML"]))
print(first([]))
print(total(range(5)))
print(run(len, "Python"))
```

Outputs: AI, None, 10, 6. Type variables relate input/output types. Type checkers can infer that first(list[str]) returns str or None. Prefer narrow useful types over unneeded Any. Type hints can be inspected via annotations, but not all are directly valid in isinstance checks (e.g. isinstance(value, list[str]) raises TypeError).

### 14.3 TypedDict and Protocol awareness

```python
from typing import TypedDict, Protocol

class StudentRecord(TypedDict):
    name: str
    hours: int

class Processor(Protocol):
    def process(self, text: str) -> str: ...

class Cleaner:
    def process(self, text: str) -> str:
        return text.strip().lower()

def use_processor(processor: Processor, text: str) -> str:
    return processor.process(text)

record: StudentRecord = {"name": "Pranshu", "hours": 8}
print(record["name"])
print(use_processor(Cleaner(), " AI "))
```

Outputs: Pranshu; ai. TypedDict describes expected dictionary shape for static analysis but creates ordinary dicts at runtime. Protocol describes structural behavior, supporting duck typing in statically checked code. Runtime validation still matters for JSON, network and user input.

### 14.4 Dataclasses: less boilerplate for records

```python
from dataclasses import dataclass

@dataclass
class Student:
    name: str
    hours: int = 0

student = Student("Pranshu", 8)
print(student)
print(student == Student("Pranshu", 8))
```

Output: Student(name='Pranshu', hours=8); True. @dataclass can generate __init__, __repr__, __eq__, and optionally ordering/hash-related behavior according to options. It is still an ordinary Python class.

### 14.5 field(default_factory=...), post-init and asdict

```python
from dataclasses import dataclass, field, asdict

@dataclass
class StudyPlan:
    name: str
    hours: int
    topics: list[str] = field(default_factory=list)

    def __post_init__(self):
        if type(self.hours) is not int or self.hours < 0:
            raise ValueError("hours must be a nonnegative integer")

plan = StudyPlan("Pranshu", 8)
other = StudyPlan("Asha", 6)
plan.topics.append("Python")
print(asdict(plan))
print(other.topics)
```

Outputs: {'name': 'Pranshu', 'hours': 8, 'topics': ['Python']}; []. default_factory creates a new list per instance. __post_init__ runs from the generated initializer and can enforce application-level validation. asdict recursively converts dataclasses and nested structures (and can deep-copy other values). For JSON, resulting fields must still be serializable. A dataclass does not automatically validate annotations.

### 14.6 frozen and slots

```python
from dataclasses import dataclass, replace

@dataclass(frozen=True, slots=True)
class Post:
    id: int
    user_id: int
    title: str

post = Post(1, 2, "Study AI")
new_post = replace(post, title="Study Python")
print(post.title, new_post.title)
```

Output: Study AI Study Python. frozen=True prevents normal assignment to fields; it is not a guarantee of deep immutability if a field contains a mutable object. slots=True restricts normal per-instance attributes and can save memory, with trade-offs. The toolkit uses a frozen record Post with scalar fields. `field(repr=False)` can hide an attribute from dataclass repr, but is not secret protection in serialization/logging or object access.

### 14.7 Dataclasses vs dict vs models

| Representation | Advantages | Caveat |
|---|---|---|
| dict | Flexible and JSON-friendly | Typos/missing fields can be discovered late |
| TypedDict | Static key/type contract for dicts | No automatic runtime validation |
| dataclass | Named attributes and generated methods | Must validate input explicitly |
| Pydantic model (future Day 12/14) | Runtime parsing/validation and schemas | Separate external package |

Use static analysis (`python -m mypy ...` if installed), tests and explicit validation together. Python annotations syntax has evolved; use the reference version consistently. Never mistake type hints for security controls.

---

# PART E — CONFIGURATION, NETWORKING AND ASYNC

## 15. Environment variables and API keys

### 15.1 Baby explanation

Imagine a locked cabinet containing keys. You want the program to obtain a credential when needed, but you do not want to write it in the shared recipe (source code).

An environment variable is a named string value available in a process environment. Programs can read configuration without hardcoding it. Child processes may inherit environment variables; they are not inherently encrypted or a substitute for a proper secret manager.

An API key is a sensitive credential used by some services to identify/authorize API access and possibly bill usage. A public API can also require no key.

### 15.2 Read environment variables

```python
import os

# A harmless temporary setting for this Python process.
os.environ["AI_STUDY_MODE"] = "local"
mode = os.getenv("AI_STUDY_MODE", "cloud")
print(mode)
del os.environ["AI_STUDY_MODE"]
```

Output: local. `os.getenv("NAME")` returns None if missing unless a default is supplied; `os.environ["NAME"]` raises KeyError if missing. Values are strings, so explicitly parse booleans/numbers.

```python
import os

def get_timeout():
    raw = os.getenv("AI_TIMEOUT_SECONDS", "10")
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise ValueError("AI_TIMEOUT_SECONDS must be numeric") from exc
    if not 0 < timeout <= 120:
        raise ValueError("timeout must be between 0 and 120 seconds")
    return timeout

# Example with a known configuration value.
os.environ["AI_TIMEOUT_SECONDS"] = "5"
print(get_timeout())
del os.environ["AI_TIMEOUT_SECONDS"]
```

Output: 5.0. Validate configuration early. A setting of nan also fails the chained range check.

### 15.3 Set a harmless setting in a terminal

Windows PowerShell (current terminal):

```powershell
$env:AI_STUDY_MODE = "local"
```

macOS/Linux Bash (current shell):

```bash
export AI_STUDY_MODE=local
```

Launch Python from that terminal. Do not put real keys directly in terminal commands that might be stored in shell history. Use provider-supported secure configuration/secrets storage. For a cloud notebook, use its secret manager rather than visible cell literals.

### 15.4 .env and python-dotenv (optional online installation)

.env file is local configuration text; Python does not automatically load it. A dotenv loader can read it.

```dotenv
# .env.example (safe template, no secret)
AI_API_KEY=
AI_TIMEOUT_SECONDS=10
```

Create a local .env from the example, populate a key only when needed. Do not upload it. .gitignore should contain:

```gitignore
.env
.env.*
!.env.example
.venv/
__pycache__/
```

Optional code (requires installed python-dotenv; no service call):

```python
# OPTIONAL: Python-dotenv example. Use a local .env if actually needed.
import os
from dotenv import load_dotenv

load_dotenv(".env", override=False)
key = os.getenv("AI_API_KEY")
print("Key configured" if key else "No API key configured")
```

This displays status without revealing the key. override=False preserves already-set process environment values. The .env path depends on working directory when specified relative.

### 15.5 API key security checklist

- Get a key only from the service's official developer portal.
- Store keys server-side or in approved secret manager, not browser/public frontend code.
- Do not paste keys into GitHub, notebooks, screenshots, logs, URLs or prompts.
- Scope credentials to the least necessary permissions and set appropriate usage limits.
- Use HTTPS, provider-recommended authentication scheme and timeouts.
- Check billing/quota before paid calls.
- If a key is accidentally exposed, revoke/rotate it immediately; removing a file/commit alone is not enough.
- Ignore secret files before committing; already-tracked files remain tracked until removed, and Git history may still contain previous content.
- Logs/error messages should not contain raw authorization headers or secret-bearing data. Environment variables do not grant permission to share a key with unrelated services.
- The Day 2 public API assignment needs **no** credentials.

## 16. HTTP requests and REST APIs

### 16.1 Internet analogy

A restaurant guest orders a dish; a waiter carries the request to the kitchen; the kitchen sends a response. An HTTP client sends a request to a server, which returns a response. An API defines allowed operations, inputs, outputs and errors.

```text
Python client
   -> HTTP request (method, URL, headers, optional body)
Server / API
   -> HTTP response (status, headers, body)
Python validates and processes the response
```

### 16.2 URLs and request anatomy

Example: `https://jsonplaceholder.typicode.com/posts?userId=1`.

- `https` scheme (HTTP secured with TLS).
- `jsonplaceholder.typicode.com` host.
- `/posts` resource path/endpoint.
- `?userId=1` query string.
- URL fragments (#...) generally identify a client-side location and are not sent as part of ordinary HTTP requests.
- DNS resolves host names; transport connection and TLS protect communication in transit.
- A header carries metadata, e.g. Accept: application/json, Content-Type: application/json or Authorization when required.
- Request body carries submitted data for applicable methods.
- Response body contains data, often JSON, sometimes HTML or binary.

Never put secret tokens in URLs unless a service specifically requires a safe mechanism; URLs may be recorded in logs/history.

### 16.3 HTTP methods

| Method | Typical role | Safety/idempotency semantics |
|---|---|---|
| GET | Retrieve resource | Intended read-only; safe and idempotent |
| HEAD | Retrieve response headers without body | Safe/idempotent |
| POST | Submit/create/trigger action | Not generally idempotent |
| PUT | Replace resource representation at target | Idempotent by intended semantics |
| PATCH | Partial update | Not necessarily idempotent |
| DELETE | Request removal | Idempotent by intended semantics, not safe |
| OPTIONS | Query communication options | Safe/idempotent |

Idempotent means repeating the same request has the same intended effect on server state, not necessarily identical responses. E.g. a second DELETE may return 404. Real implementations can violate intended semantics. Do not issue write/delete requests to real services without authorization; JSONPlaceholder documents simulated writes and is for practice.

### 16.4 HTTP status codes

| Code | Meaning and what to do |
|---|---|
| 200 OK | Successful request; validate body |
| 201 Created | Resource created |
| 204 No Content | Success without body; don't parse JSON blindly |
| 301/302 | Redirect; understand target |
| 400 Bad Request | Fix request syntax/data |
| 401 Unauthorized | Missing/invalid authentication |
| 403 Forbidden | Not permitted |
| 404 Not Found | Check endpoint/resource |
| 408 Request Timeout | Request timed out |
| 429 Too Many Requests | Respect rate limit / Retry-After |
| 500 Internal Server Error | Server-side failure |
| 502 Bad Gateway | Upstream communication failure |
| 503 Service Unavailable | Server temporarily unable to serve |

Status categories 2xx success, 3xx redirection, 4xx request/client-related failure, 5xx server-related failure. A 200 status does not guarantee application-level correctness: JSON can have error fields or wrong schema.

### 16.5 REST concepts

REST (Representational State Transfer) is an architectural style using principles such as client-server separation, stateless interactions, cacheability, uniform resource interface and layered systems. Many practical JSON-over-HTTP APIs are called REST APIs even if they do not implement all formal REST constraints.

- Resource identified by URI, e.g. /posts/1.
- Representation (JSON) describes resource state.
- Stateless request contains necessary information to interpret it; server may still store resource state.
- Endpoint: path/operation exposed by API.
- Query parameters filter, sort or paginate; conventions differ by service.
- Pagination: limit/offset, page numbers or cursor tokens. Never assume a single response contains all data.
- Authentication establishes identity; authorization grants permissions.
- API versioning and schemas document expected behavior.
- Rate limiting restricts call frequency, often with a retry hint.
- TLS protects data in transit but doesn't make untrusted server content automatically safe.

REST is not the only API style. Alternatives include RPC, GraphQL, WebSocket streams and protocol standards. Later we use FastAPI and MCP.

### 16.6 Standard-library GET — online lab

JSONPlaceholder is a demonstration API with synthetic posts and other resources. Official docs: <https://jsonplaceholder.typicode.com/>. No sign-up or key is required for this practice GET.

```python
# ONLINE: requires internet and an available public demo endpoint.
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

url = "https://jsonplaceholder.typicode.com/posts/1"
request = Request(url, headers={"Accept": "application/json"}, method="GET")
try:
    with urlopen(request, timeout=10) as response:
        if response.headers.get_content_type() != "application/json":
            raise ValueError("Expected JSON response")
        data = response.read(100_001)
        if len(data) > 100_000:
            raise ValueError("Response too large")
        post = json.loads(data)
        if isinstance(post, dict) and isinstance(post.get("title"), str):
            print("Title:", post["title"])
        else:
            print("Unexpected response structure")
except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
    print("Could not fetch a valid post:", type(exc).__name__)
```

Expected: a post title if the live endpoint is reachable, otherwise safe failure feedback. The precise live content is not guaranteed by this lesson. urllib is built in. Request metadata is explicit, context manager closes response, read is bounded, JSON parsed then structure checked. Socket timeout is not necessarily a total operation deadline.

### 16.7 requests library — online optional

Install using `python -m pip install requests`. `requests.get()` returns a Response. `raise_for_status()` raises for HTTP error statuses; `.json()` parses body but doesn't validate schema.

```python
# ONLINE / OPTIONAL: requires requests installed and internet.
import requests

try:
    with requests.get(
        "https://jsonplaceholder.typicode.com/posts",
        params={"userId": 1},
        timeout=(3, 10),
        headers={"Accept": "application/json"}
    ) as response:
        response.raise_for_status()
        posts = response.json()
    if not isinstance(posts, list):
        raise ValueError("Expected a list")
    titles = [post["title"] for post in posts
              if isinstance(post, dict) and isinstance(post.get("title"), str)]
    print("Titles received:", len(titles))
    print(titles[:3])
except (requests.RequestException, ValueError) as exc:
    print("Request/response failed:", type(exc).__name__)
```

`params` safely builds query parameters. timeout tuple sets connect/read timeout values, not a complete wall-clock deadline. Here the response is expected to be a small known public dataset; for untrusted/larger responses, stream and enforce byte limits as in the toolkit. Use a Session for connection pooling when making repeated requests.

### 16.8 JSON POST shape (read-only demonstration of construction)

We will not issue any external write request during this offline example. This is the conceptual shape of an API POST.

```python
import json

payload = {"title": "Practice", "body": "Learning APIs", "userId": 1}
request_body = json.dumps(payload).encode("utf-8")
print(request_body)
```

Output: bytes representing a JSON object. A requests call to a permitted demo create endpoint would use `requests.post(url, json=payload, timeout=10)`; json= serializes the data and sets an appropriate Content-Type. JSONPlaceholder's demo creation is simulated; do not assume persistent writes. On real systems POST may have consequences or cost. Read docs and get authorization before calling mutating endpoints.

### 16.9 Reliable API engineering guidelines

- Always choose a suitable timeout.
- Validate status, content type and payload structure.
- Bound response size, iterations, pagination and total request budget.
- Handle expected network errors; report failures, never invent successful responses.
- Retry only transient problems with bounded exponential backoff and jitter, respecting Retry-After; consider idempotency.
- Do not retry permanent authentication/validation errors blindly or automatically repeat non-idempotent actions.
- Keep TLS verification enabled.
- Protect credentials and use approved hosts; do not accept arbitrary untrusted URLs in server-side fetchers (SSRF risk).
- Use connection pooling where appropriate; avoid unnecessary requests.
- Record safe diagnostics (status, time, count), not secrets/personally sensitive payloads.
- Test with mocks/fixtures so unit tests do not depend on public APIs.
- Use explicit offline mode. If live requests fail, report failure; a fixture is not a real downloaded response.

### 16.10 Offline records and processing

```python
from collections import Counter

posts = [
    {"userId": 1, "id": 1, "title": "Learning Python"},
    {"userId": 1, "id": 2, "title": "Learning AI"},
    {"userId": 2, "id": 3, "title": "Testing code"},
]
titles = [post["title"] for post in posts]
counts = Counter(post["userId"] for post in posts)
print(titles)
print(dict(counts))
```

Output: ['Learning Python', 'Learning AI', 'Testing code']; {1: 2, 2: 1}. These are original fictional sample records, not live fetched data. The supplied project expands this example by validating ids, user ids, title and body then converting to Post dataclasses.

## 17. Asynchronous programming fundamentals

### 17.1 Baby explanation

A cook sends rice to cook and uses waiting time to prepare vegetables. Async programming allows other work to progress while one task waits for I/O. It is not magic parallel CPU execution.

| Term | Meaning |
|---|---|
| Synchronous | Code follows sequential control flow; may wait for operations |
| Blocking | Operation prevents current thread from progressing while it waits |
| Asynchronous | Work can suspend and resume, often to overlap I/O waits |
| Coroutine | Suspendable computation, typically created by calling async def |
| Awaitable | Object that can be used with await |
| Task | Schedules a coroutine on an event loop |
| Future | Represents eventual result (lower-level awaitable) |
| Event loop | Coordinates runnable tasks and I/O events |
| Concurrency | Tasks progress over overlapping time |
| Parallelism | Computations actually execute at the same time |

asyncio usually runs an event loop within a thread with cooperative multitasking. Code yields control at suspension points. CPU-heavy blocking work on that thread still blocks the loop. Threads or processes may be appropriate for specific workloads; Python's common GIL-enabled CPython builds limit simultaneous Python bytecode execution by threads, but native extensions and other Python builds can behave differently. For AI training, use appropriate optimized hardware/library APIs.

### 17.2 Synchronous waiting

```python
import time

def task(name):
    time.sleep(0.02)
    return name

start = time.perf_counter()
print(task("A"), task("B"))
print(f"Elapsed: {time.perf_counter() - start:.3f}s")
```

Output: A B; elapsed approximately 0.04 seconds or longer. Sleeps occur sequentially.

### 17.3 async def, await and asyncio.run

```python
import asyncio

async def say_hello():
    await asyncio.sleep(0.01)
    return "Hello, async AI"

async def main():
    result = await say_hello()
    print(result)

if __name__ == "__main__":
    asyncio.run(main())
```

Output: Hello, async AI.

- async def defines a coroutine function.
- Calling main() returns a coroutine object, which needs to be awaited or scheduled.
- await suspends the coroutine if needed and resumes after the awaitable completes.
- asyncio.sleep is non-blocking to the event loop; time.sleep blocks its thread.
- asyncio.run manages a top-level event loop and runs the coroutine to completion.

Save examples with asyncio.run in a .py file and run from terminal. In a notebook that already has an event loop, execute `await main()` instead of asyncio.run(main()). Avoid nesting event loops as a first workaround. Calling a coroutine without awaiting/scheduling can cause a "coroutine was never awaited" warning.

### 17.4 Concurrency with gather

```python
import asyncio
from time import perf_counter

async def fetch_demo(name, delay):
    await asyncio.sleep(delay)  # Simulated network wait, no HTTP.
    return f"{name} finished"

async def main():
    start = perf_counter()
    results = await asyncio.gather(
        fetch_demo("A", 0.04),
        fetch_demo("B", 0.02),
    )
    print(results)
    print(f"Elapsed: {perf_counter() - start:.3f}s")

if __name__ == "__main__":
    asyncio.run(main())
```

Expected: ['A finished', 'B finished'], approximately 0.04 seconds or longer, not fixed. gather schedules awaitables concurrently and returns results in input order, not completion order. With default return_exceptions=False it propagates the first raised exception to the awaiting caller; it does not automatically cancel every remaining awaitable on that error. Decide explicitly how to handle related tasks. Sequential await would wait for A then B.

### 17.5 create_task and structured concurrency (Python 3.11+)

```python
import asyncio

async def worker(name):
    await asyncio.sleep(0.01)
    return name.upper()

async def main():
    task = asyncio.create_task(worker("ai"))
    print(await task)

    async with asyncio.TaskGroup() as group:
        a = group.create_task(worker("python"))
        b = group.create_task(worker("ml"))
    print(a.result(), b.result())

if __name__ == "__main__":
    asyncio.run(main())
```

Output: AI; PYTHON ML. create_task schedules a coroutine; keep a reference and await/handle it. TaskGroup waits for its tasks on exit. If a task fails with a non-cancellation exception, it cancels related tasks and later raises an exception group as appropriate. Prefer structured task lifetimes when supported.

### 17.6 Timeout and cancellation

```python
import asyncio

async def slow_task():
    try:
        await asyncio.sleep(1)
        return "finished"
    finally:
        print("Cleanup ran")

async def main():
    try:
        await asyncio.wait_for(slow_task(), timeout=0.01)
    except asyncio.TimeoutError:
        print("Task timed out")

if __name__ == "__main__":
    asyncio.run(main())
```

Output: Cleanup ran; Task timed out. wait_for cancels its awaitable on timeout and waits for cancellation to finish, so actual elapsed time can exceed the nominal timeout. Python 3.11+ also offers asyncio.timeout() contexts. Cancellation is cooperative, not a guarantee that remote side effects never occurred. Use finally for resource release; avoid swallowing CancelledError unless intentionally implementing correct cancellation semantics.

### 17.7 Limit concurrency with semaphore

```python
import asyncio

async def main():
    limit = asyncio.Semaphore(2)

    async def work(n):
        async with limit:
            await asyncio.sleep(0.01)
            return n*n

    values = await asyncio.gather(*(work(i) for i in range(5)))
    print(values)

if __name__ == "__main__":
    asyncio.run(main())
```

Output: [0, 1, 4, 9, 16]. Only two work blocks hold the semaphore at once. Concurrency cap is not necessarily a requests-per-second rate limit; implement appropriate rate control separately. For millions of input items, don't create millions of tasks at once; use bounded queues or batch processing.

### 17.8 Integrating blocking operations

```python
import asyncio
import time

def blocking_work():
    time.sleep(0.02)
    return "done"

async def main():
    print(await asyncio.to_thread(blocking_work))

if __name__ == "__main__":
    asyncio.run(main())
```

Output: done. asyncio.to_thread moves a blocking function to a thread so the event-loop thread can continue. Cancelling the awaiting task does not necessarily stop the already-running thread. It is mainly useful for blocking I/O; CPU-heavy work may need processes or optimized native code.

### 17.9 Async HTTP with httpx (online optional)

```python
# ONLINE / OPTIONAL: install httpx and run as a script.
import asyncio
import httpx

async def get_post(client, post_id):
    response = await client.get(f"https://jsonplaceholder.typicode.com/posts/{post_id}")
    response.raise_for_status()
    post = response.json()
    if not isinstance(post, dict) or not isinstance(post.get("title"), str):
        raise ValueError("Unexpected post")
    return post["title"]

async def main():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            titles = await asyncio.gather(*(get_post(client, i) for i in [1, 2, 3]))
        print(titles)
    except (httpx.HTTPError, ValueError) as exc:
        print("Could not complete every request:", type(exc).__name__)

if __name__ == "__main__":
    asyncio.run(main())
```

Three small read-only demonstration requests. Use one client to reuse connections and ensure cleanup. Timeout settings are per relevant operation, not necessarily a single end-to-end deadline. An async client provides genuine asynchronous network I/O; calling requests.get directly inside async functions instead would block the event loop. For related calls where one failure should cancel others, consider TaskGroup with appropriate error handling.

### 17.10 Async generators

```python
import asyncio

async def chunks():
    for token in ["Hello", " AI", "!"]:
        await asyncio.sleep(0.01)
        yield token

async def main():
    pieces = []
    async for token in chunks():
        pieces.append(token)
    print("".join(pieces))

if __name__ == "__main__":
    asyncio.run(main())
```

Output: Hello AI! This simulates streaming fragments, not actual language-model token generation. Async iteration allows each next value to arrive asynchronously. Async with manages asynchronous context managers. These concepts become important during LLM streaming, concurrent retrieval and backend requests.

---

# PART F — QUALITY AND DEBUGGING

## 18. Unit testing and debugging

### 18.1 Baby explanation

Before delivering a calculator, try 2+3=5 and unusual inputs. A test describes the expected result and automatically checks behavior.

| Kind | Scope | Example |
|---|---|---|
| Unit test | Small independent piece | normalize_text(" AI ") returns "ai" |
| Integration test | Components working together | CSV parsing and JSON file output |
| End-to-end test | Complete user workflow | CLI converts a sample file successfully |
| Regression test | Prevent recurrence of known bug | CSV leading zeros remain preserved |
| Smoke test | Basic application starts/works | Run CLI --help |
| Manual testing | Human checks behavior | Inspect JSON and explain dataset schema |

Tests provide evidence, not proof of absence of bugs. Cover common behavior, boundaries, invalid input and realistic failure conditions.

### 18.2 Arrange–Act–Assert

- Arrange: prepare inputs and expected values.
- Act: call code under test.
- Assert: compare actual result with expectation.

```python
def normalize_text(text):
    return " ".join(text.casefold().split())

# Arrange
raw = "  HELLO   AI "
expected = "hello ai"

# Act
actual = normalize_text(raw)

# Assert
assert actual == expected
print("Check passed")
```

Output: Check passed. This is a simple check; a testing framework finds and reports many test cases automatically.

### 18.3 unittest standard-library framework

Save as `test_example.py`:

```python
import unittest

def add(a, b):
    return a + b

class AdditionTests(unittest.TestCase):
    def test_two_positive_numbers(self):
        self.assertEqual(add(2, 3), 5)

    def test_negative_number(self):
        self.assertEqual(add(-2, 3), 1)

    def test_zero(self):
        self.assertEqual(add(0, 0), 0)

if __name__ == "__main__":
    unittest.main()
```

Run from its folder:

```bash
python -m unittest test_example -v
```

Expected: Ran 3 tests ... OK. Test methods start with test_. TestCase supplies assertion helpers. unittest.main may call SystemExit, so run as a file/terminal test, not in a notebook cell unless configured appropriately.

Useful asserts: assertEqual, assertNotEqual, assertTrue, assertFalse, assertIsNone, assertIn, assertAlmostEqual, assertRaises, assertRegex. Prefer precise assertions with helpful failure messages.

### 18.4 Testing errors and boundary cases

```python
import unittest

def divide(a, b):
    if b == 0:
        raise ValueError("zero divisor")
    return a / b

class DivisionTests(unittest.TestCase):
    def test_regular(self):
        self.assertEqual(divide(10, 2), 5.0)

    def test_zero_divisor(self):
        with self.assertRaisesRegex(ValueError, "zero divisor"):
            divide(10, 0)

suite = unittest.defaultTestLoader.loadTestsFromTestCase(DivisionTests)
result = unittest.TextTestRunner(verbosity=1).run(suite)
print("Successful:", result.wasSuccessful())
```

Expected: Ran 2 tests; OK; Successful: True. This runner does not exit a notebook process. For automated command-line use, prefer unittest discovery and check its exit status.

### 18.5 Test isolation, setUp/tearDown, fixtures

Each test should not depend on another test's ordering or files. Use temporary directories for file tests, not your real project data. setUp runs before each test; tearDown runs after when setup succeeded. addCleanup registers cleanup callbacks.

```python
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

class FileTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "example.txt"

    def test_round_trip(self):
        self.path.write_text("AI", encoding="utf-8")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "AI")

result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(FileTest))
print(result.wasSuccessful())
```

Expected: one passing test, True. A fixture is known test setup/data. The toolkit includes authored local API fixture and tests create temporary CSV files.

### 18.6 Mocking an external dependency

A mock substitutes a controllable object for a real dependency. Test network handling without internet, paid calls or unpredictable server failures.

```python
from unittest.mock import Mock

fake_client = Mock()
fake_client.get_title.return_value = "AI"

def read_title(client):
    return client.get_title(1)

print(read_title(fake_client))
fake_client.get_title.assert_called_once_with(1)
```

Output: AI. Mock records calls and can return values or raise configured side_effect exceptions.

`patch("python_ai_toolkit.api_tools.urlopen")` in the toolkit changes the name **where it is looked up**, not necessarily the originating module (urllib.request.urlopen). Tests supply synthetic HTTP success, network error, HTTP errors, wrong media type, invalid JSON and oversize responses. A mock cannot prove that a real endpoint currently works; live integration testing is separate.

### 18.7 pytest alternative (optional)

Install `python -m pip install pytest`. pytest can discover ordinary test functions and unittest-based tests.

```python
# OPTIONAL: save as test_pytest_example.py after installing pytest.
import pytest

def classify(value):
    if value < 0:
        raise ValueError("negative")
    return "even" if value % 2 == 0 else "odd"

@pytest.mark.parametrize("number, expected", [(0, "even"), (3, "odd"), (4, "even")])
def test_classify(number, expected):
    assert classify(number) == expected

def test_invalid():
    with pytest.raises(ValueError, match="negative"):
        classify(-1)
```

Run `python -m pytest -v`. Expected 4 test cases for this sample in isolation. pytest fixtures provide reusable setup, including tmp_path for a temporary folder. A fixture can depend on other fixtures; choose scopes carefully. Configuration and plugin installation may affect test discovery. Today the supplied toolkit uses unittest so it needs no third-party package.

### 18.8 Async testing

```python
import unittest
import asyncio

async def async_double(n):
    await asyncio.sleep(0)
    return n*2

class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_double(self):
        self.assertEqual(await async_double(3), 6)

suite = unittest.defaultTestLoader.loadTestsFromTestCase(AsyncTests)
result = unittest.TextTestRunner().run(suite)
print(result.wasSuccessful())
```

Expected one passing test, True. Run as a script. IsolatedAsyncioTestCase creates an event-loop environment for each async test, avoiding many loop lifetime problems. In notebooks, run the test file via terminal rather than nested event loops.

### 18.9 Debugging workflow

1. Reproduce problem with a small input.
2. Read traceback from relevant final error message upward to your source line.
3. Identify expected vs actual behavior.
4. Inspect values, types, shapes, file paths and parameters.
5. Form a hypothesis, change one thing and re-run.
6. Add a regression test.
7. Remove temporary diagnostic code and re-run all tests.

Example of logic bug:

```python
def bad_average(numbers):
    return sum(numbers) / (len(numbers) + 1)

print(bad_average([2, 4, 6]))
```

Actual output: 3.0. Expected: 4.0. Bug: denominator wrongly adds one.

```python
def average(numbers):
    if not numbers:
        raise ValueError("numbers must not be empty")
    return sum(numbers) / len(numbers)

assert average([2, 4, 6]) == 4.0
print("Regression check passed")
```

### 18.10 Debugger and logging

`breakpoint()` typically enters Python's configured debugger. Put it just before a suspected problem and run the script from terminal. It is interactive; do not leave it in unattended production code.

Common pdb commands:

| Command | Action |
|---|---|
| n | next line in current function |
| s | step into called function |
| c | continue |
| p expression | print expression value |
| pp expression | pretty print |
| l | list source lines |
| where | show stack |
| q | quit debugger |

VS Code: open .py file → click left gutter for breakpoint → Run and Debug → start Python debugger → inspect variables, call stack and step controls. Select correct interpreter and working directory. Details may vary with installed extension/config.

Logging records structured diagnostic information. Use levels DEBUG, INFO, WARNING, ERROR, CRITICAL; default threshold/handlers depend on configuration.

```python
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("day2")
logger.info("Processed %d records", 3)
logger.warning("Example batch was empty")
```

Output (normally stderr): INFO: Processed 3 records; WARNING: Example batch was empty. In notebooks logging may be configured already; basicConfig may leave existing handlers unchanged. Do not log passwords, tokens, authorization headers or sensitive records. logger.exception can record traceback within an exception handler, but review whether messages/tracebacks contain sensitive content.

### 18.11 Linting, formatting and static typing

Optional commands (install tools first):

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy python_ai_toolkit
```

Linting spots potential mistakes/style issues; formatting standardizes code; static type checking catches some inconsistent annotations/uses; tests check actual behaviors. Each tool has its own configuration and scope. Passing one is not equivalent to passing all. The deliverable verification below uses Python execution and unittest; optional static-check tools are not required.

---

# PART G — PRACTICAL ASSIGNMENTS

## 19. Practical work and toolkit walkthrough

You have four mandatory tasks. The provided toolkit is a complete reference implementation, **not** a substitute for solving the exercises yourself. Try each first with a small program, then compare your behavior against the reference, inspect the tests and improve it.

### 19.1 Assignment 1 — Build a CSV-to-JSON converter

**Problem:** Convert a table of fictional learner records into a JSON array while preserving cell text and validating malformed files.

**Requirements:**

- Accept source CSV and destination JSON paths.
- Read UTF-8 data with optional BOM.
- Require unique, nonempty column names.
- Properly support quoted commas, multiline fields and blank lines.
- Reject rows with missing/extra cells.
- Preserve values as strings so ID "001" is not converted to 1.
- Store JSON in UTF-8, pretty-printed.
- Do not overwrite the source.
- For this small-file implementation, validate all rows before replacing the output.
- Report useful errors rather than hiding them.
- Return number of converted data records and test edge cases.

#### Step A: Build the sample CSV

Create `data/students.csv` (already provided):

```csv
id,name,topic,hours
001,Pranshu,Python,8
002,Asha,"AI, ML",6
003,Neha,AI,7
```

#### Step B: Build a minimal training converter

This standalone version demonstrates the central logic with temporary example files, no package required. It does not attempt atomic writes or comprehensive schema validation; the supplied full implementation does.

```python
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

def simple_convert(source, destination):
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("source and destination must differ")
    with source_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        reader = csv.reader(source_file, strict=True)
        header = next(reader, None)
        if header is None:
            raise ValueError("missing header")
        header = [name.strip() for name in header]
        if not header or any(not name for name in header) or len(set(header)) != len(header):
            raise ValueError("invalid CSV header")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Invalid row near line {reader.line_num}")
            rows.append(dict(zip(header, row)))
    with destination_path.open("w", encoding="utf-8") as output_file:
        json.dump(rows, output_file, indent=2, ensure_ascii=False, allow_nan=False)
    return len(rows)

with TemporaryDirectory() as folder:
    source = Path(folder) / "students.csv"
    destination = Path(folder) / "students.json"
    source.write_text('id,name,topic\n001,Pranshu,"AI, ML"\n', encoding="utf-8")
    print("Converted:", simple_convert(source, destination))
    print(destination.read_text(encoding="utf-8"))
```

Expected:

```json
[
  {
    "id": "001",
    "name": "Pranshu",
    "topic": "AI, ML"
  }
]
```

The printed line before JSON is Converted: 1.

Walkthrough:

1. Path objects normalize handling of file paths across platforms.
2. resolve comparison avoids the simple mistake of passing the identical source/destination path.
3. open(..., encoding="utf-8-sig", newline="") reads CSV with correct newline handling.
4. strict=True makes parser reject certain malformed quoting.
5. next(reader, None) obtains header; empty input fails.
6. strip cleans header names; ensure each is nonempty and unique.
7. Each iteration reads a single record, possibly spanning multiple physical lines.
8. Check row width; zip associates each header with corresponding cell.
9. Append dictionaries; all values remain text.
10. Only after successful validation open destination for writing and serialize list.
11. Return row count.

#### Step C: Compare the robust package implementation

Open `python_ai_toolkit/python_ai_toolkit/csv_tools.py`. It separates concerns:

- read_csv(source): parses and validates.
- write_json(destination, value): serializes into a temporary sibling file and replaces destination after successful writing; finally cleans up temporary path.
- convert_csv_to_json(source, destination): protects source path, composes utilities and returns count.
- CSVFormatError: communicates malformed CSV explicitly.

This separation makes each part reusable and testable. The implementation is intended for small files and does not promise all filesystem/concurrent-write guarantees. Use streaming approaches for larger datasets and transactional/durability controls when appropriate.

From **outer** toolkit directory:

```bash
python -m python_ai_toolkit convert data/students.csv output/students.json
```

Expected: Converted 3 records to output/students.json. The output destination is replaced on success, so choose it carefully.

Inspect output:

```json
[
  {"id":"001","name":"Pranshu","topic":"Python","hours":"8"},
  {"id":"002","name":"Asha","topic":"AI, ML","hours":"6"},
  {"id":"003","name":"Neha","topic":"AI","hours":"7"}
]
```

The actual output uses indentation and line breaks. Validate with `python -m json.tool output/students.json`. IDs and hours intentionally remain strings; type conversion is a separate, schema-aware operation.

**Acceptance tests:** empty CSV rejected; header-only gives []; duplicate headers rejected; bad row sizes rejected; quoted comma and multiline supported; UTF-8/BOM works; invalid source does not replace previous output. These cases have automated tests in the toolkit.

### 19.2 Assignment 2 — Fetch and process data from a public API

**Goal:** Call a documented public read-only endpoint, validate the response, transform records into typed objects, and summarize counts and titles. Handle network and data failures.

**Public endpoint:** `https://jsonplaceholder.typicode.com/posts`. JSONPlaceholder is a fake REST API for learning. It does not require a key for this request. No real student information is fetched or sent.

#### API processing pipeline

```text
GET public posts
      |
   validate HTTP status, content type, byte limit, JSON syntax
      |
   validate array + each record's required fields
      |
   convert to Post dataclass instances
      |
   optionally limit processed posts
      |
   aggregate post counts per user and title lists
      |
   display summary
```

A valid record includes id (positive int, not bool), userId (positive int), title (str), body (str). Duplicate post IDs are rejected. JSON field userId maps to Python attribute user_id for naming consistency.

#### Step A: Create local fixture for offline learning

`data/posts_sample.json` contains three **authored synthetic teaching records**, not purported live results.

```json
[
  {"userId":1,"id":1,"title":"Learning Python","body":"Practice functions and files."},
  {"userId":1,"id":2,"title":"Learning AI","body":"Build a reusable toolkit."},
  {"userId":2,"id":3,"title":"Testing code","body":"Use small independent tests."}
]
```

Run from outer toolkit directory:

```bash
python -m python_ai_toolkit posts --fixture data/posts_sample.json
```

Expected exact summary:

```json
{
  "post_count": 3,
  "posts_per_user": {"1": 2, "2": 1},
  "titles": ["Learning Python", "Learning AI", "Testing code"]
}
```

Counts per user use string keys for JSON object consistency.

#### Step B: Make real GET on your laptop, when connected

```bash
python -m python_ai_toolkit posts --limit 5 --timeout 10
```

No fixture argument triggers the actual HTTP call. The program fetches the posts collection once, checks content type, caps body at 2,000,000 bytes, parses/validates all records then selects up to 5. The --limit controls processed results, not server pagination. The timeout is a socket timeout configuration, not a complete end-to-end deadline.

The reference toolkit was verified with a real GET in the authoring environment on 24 December 2026: limiting to three posts yielded post_count 3 and posts_per_user {"1": 3}. Repeat this experiment yourself on Day 2; service contents and availability can change. Record your own outcome in your reflection. If service/network unavailable, CLI reports a failure and returns nonzero exit status; do not mark live API work successful without actually completing it. Use the fixture command to continue the processing lesson offline. No automatic substitution of fake data for a failed live response occurs.

#### Step C: Understand the code

Open api_tools.py:
- Post dataclass holds normalized typed fields; frozen prevents normal reassignment.
- parse_posts checks runtime shape and individual values. Type hints alone do not enforce data.
- fetch_posts uses Request and urlopen, catches network errors, limits read size, validates MIME type, then uses json.loads.
- APIError preserves a meaningful failure, with cause from the original exception where appropriate.
- load_fixture reads an explicitly supplied local JSON file.
- summarize_posts uses Counter and list comprehensions to return a plain dictionary.

**Student extension:** add average title length; define what to return for empty input. Write tests verifying a valid list, malformed response, HTTP error, timeout, duplicate ID and empty input. For the actual client, network/HTTP errors are mocked in unit tests; test real network separately with authorization.

### 19.3 Assignment 3 — Build a reusable Python utility package

The project separates behavior into cohesive modules. Each module has one principal responsibility.

```text
python_ai_toolkit/
|-- README.md
|-- .gitignore
|-- .env.example
|-- pyproject.toml
|-- python_ai_toolkit/
|   |-- __init__.py    public imports and version
|   |-- __main__.py    enables python -m python_ai_toolkit
|   |-- csv_tools.py   CSV validation and JSON conversion
|   |-- api_tools.py   public GET, parsing, typed records and summaries
|   |-- text_tools.py  text cleanup, word counts and batching
|   |-- cli.py         argument parsing and user-facing errors
|-- data/
|   |-- students.csv
|   |-- posts_sample.json
|-- tests/
|   |-- test_toolkit.py
```

The outer project has packaging metadata. The inner package has __init__.py. `__all__` lists the intended public names for wildcard export (ordinary explicit imports are still preferable). Version metadata is descriptive; keep project metadata and __version__ consistent if updating version.

#### Build your own text utilities

```python
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import TypeVar

T = TypeVar("T")

def normalize_text(text: str) -> str:
    """Collapse whitespace and normalize case."""
    return " ".join(text.casefold().split())

def word_counts(text: str) -> dict[str, int]:
    """Count normalized whitespace-separated words."""
    return dict(Counter(normalize_text(text).split()))

def chunked(items: Iterable[T], size: int) -> Iterator[list[T]]:
    """Return an iterator producing batches of at most size items."""
    if type(size) is not int or size <= 0:
        raise ValueError("size must be a positive integer")
    iterator = iter(items)

    def generate() -> Iterator[list[T]]:
        while batch := list(islice(iterator, size)):
            yield batch

    return generate()

print(normalize_text("  HELLO    AI "))
print(word_counts("AI ai Python"))
print(list(chunked(range(5), 2)))
```

Outputs: hello ai; {'ai': 2, 'python': 1}; [[0, 1], [2, 3], [4]]. normalize_text is pure, Counter counts words, chunked validates immediately and defines an inner generator for bounded batches.

#### Reuse actual package from project root

```python
# PACKAGE: run from the extracted outer python_ai_toolkit directory.
from python_ai_toolkit import normalize_text, word_counts, chunked

print(normalize_text("   AI    Engineering  "))
print(word_counts("AI AI Python"))
print(list(chunked(range(5), 2)))
```

Expected: ai engineering; {'ai': 2, 'python': 1}; [[0, 1], [2, 3], [4]].

#### Command line interface (CLI)

`argparse` is a standard-library argument parser.

```bash
python -m python_ai_toolkit --help
python -m python_ai_toolkit convert --help
python -m python_ai_toolkit posts --help
python -m python_ai_toolkit clean-text "  AI   Engineering  "
```

CLI separates user communication from core functions. main(argv) receives argument list or defaults to system arguments; argparse creates named subcommands and converts option types; core functions raise specific errors; CLI prints user-facing messages to stderr on failure and returns a nonzero exit code. __main__ raises SystemExit(main()) to translate result into process exit status. Shells and CI tools use exit codes.

Optional editable install from the outer directory:

```bash
python -m pip install -e .
ai-toolkit --help
```

This may need internet/build tooling. Not needed for the local `python -m` workflow. The project has not been published to PyPI.

**Extensions:** append an optional text transformation, add CSV delimiter support carefully, write an alternative output summary, make a module for configuration and add unit tests. Don't add a complex class if a single function is enough.

### 19.4 Assignment 4 — Write unit tests for important functions

Run all supplied tests from outer project folder:

```bash
python -m unittest discover -s tests -v
```

Expected reference run: 37 tests pass. If you modify the code, your own results may differ. Test discovery searches test_*.py files by default.

The test file covers:

| Group | Number | Essential checks |
|---|---:|---|
| Text helpers | 8 | Normalization, Unicode, empty text, counts, batches, invalid sizes, generator input |
| CSV/JSON | 12 | String preservation, quoting, BOM, malformed rows/headers, empty records, validation, missing input, atomic write failure |
| API | 13 | Shape validation, frozen typed data, summaries, mock success/errors, content type, JSON decoding, response-size limit, fixture errors |
| CLI | 4 | Text normalization, failed option, conversion and fixture processing |
| **Total** | **37** | **No external network or paid service required** |

A small standalone exercise (run from outer project):

```python
# PACKAGE: run from the extracted outer python_ai_toolkit directory.
import unittest
from python_ai_toolkit import normalize_text, word_counts

class MyTextTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("  AI   ML "), "ai ml")
    def test_empty(self):
        self.assertEqual(word_counts(" "), {})

suite = unittest.defaultTestLoader.loadTestsFromTestCase(MyTextTests)
result = unittest.TextTestRunner().run(suite)
print(result.wasSuccessful())
```

Read the supplied test_toolkit.py. Tests use TemporaryDirectory for file I/O, subTest for multiple inputs, patch to replace the urlopen lookup, and assertRaises to exercise invalid data. Unit tests intentionally mock the public endpoint; running only them is not evidence of real connectivity. The project also has CLI and file integration tests in the same suite.

**Your tasks:**

1. Independently write one normal test and one error test per important function.
2. Temporarily introduce a controlled logic bug in your own working copy (e.g. remove lowercase normalization), run test suite, confirm relevant test fails.
3. Restore correct code and rerun. Never intentionally damage your only copy or commit a broken secret-handling change.
4. Extend one feature and write tests proving it.
5. Capture a test output summary in your own reflection.

### 19.5 Toolkit completion criteria

- [ ] CSV conversion succeeds and preserves leading-zero IDs.
- [ ] Malformed CSV triggers meaningful error; previous destination is not destroyed on validation failure.
- [ ] Offline API fixture loads and summarizes correctly.
- [ ] Real public GET successfully completed on my connected laptop (or I recorded the blocker).
- [ ] I can import and reuse three utilities from the package.
- [ ] CLI handles supported options and errors.
- [ ] All provided tests pass on my machine.
- [ ] I wrote at least four additional tests or cases.
- [ ] No credentials or private files are committed.
- [ ] README explains steps, outputs and limitations.

---

## 20. Independent coding exercises

Attempt without looking at answers. Use only built-in Python/standard library except optionally requests/httpx. Write solutions in separate small files or notebook cells and test sample plus a boundary.

| # | Task | Expected example |
|---:|---|---|
| 1 | Function average(values); raise on empty | [2,4,6] → 4.0 |
| 2 | Function greet with keyword-only greeting | greet("AI", greeting="Hello") → Hello AI |
| 3 | Flexible *args total with optional multiplier | total(1,2,3,multiplier=2) → 12 |
| 4 | Sort records by marks using lambda | A:80, B:90 → B first |
| 5 | Recursive sum n down to zero | n=5 → 15, n=0 → 0 |
| 6 | Create reusable text module and import clean | " AI " → ai |
| 7 | Student class with study() and summary() | 2 then study(3) → 5 hours |
| 8 | Two processors sharing process(text) | "Ai" → AI and ai |
| 9 | Parse positive integer from string; raise descriptive error | "3" → 3; "-2" invalid |
| 10 | Save and load dictionary in JSON with temporary folder | {"day":2} round-trips |
| 11 | Generator for even numbers less than n | n=7 → [0,2,4,6] |
| 12 | Decorator that counts calls without altering return | call twice → counter 2 |
| 13 | Context manager with cleanup in finally | setup, body, cleanup order |
| 14 | Frozen dataclass Task with title/done; validate title | blank title rejected |
| 15 | Typed function using a harmless env timeout setting and validation | "5" → 5.0; "-1" invalid |
| 16 | Aggregate local post records by user | 3 sample posts → user1:2, user2:1 |
| 17 | Simulated async tasks running with gather | results input order |
| 18 | Unit tests for normalization and invalid batch size | success + expected error |

### 20.1 Reference solutions (read only after trying)

All snippets are independent except the explicit module/package exercises.

```python
# 1
def average(values):
    if not values:
        raise ValueError("empty values")
    return sum(values) / len(values)

assert average([2, 4, 6]) == 4.0

# 2
def greet(name, *, greeting="Hi"):
    return f"{greeting} {name}"

assert greet("AI", greeting="Hello") == "Hello AI"

# 3
def total(*numbers, multiplier=1):
    return sum(numbers) * multiplier

assert total(1, 2, 3, multiplier=2) == 12

# 4
records = [("A", 80), ("B", 90)]
assert sorted(records, key=lambda item: item[1], reverse=True)[0][0] == "B"

# 5
def recursive_sum(n):
    if type(n) is not int or n < 0:
        raise ValueError("nonnegative integer required")
    return 0 if n == 0 else n + recursive_sum(n-1)

assert recursive_sum(5) == 15
assert recursive_sum(0) == 0
print("Exercises 1–5 passed")
```

For 6, create cleanup.py containing a clean(text) function returning text.strip().casefold(), then use `from cleanup import clean` in a separate script in the same folder. Verify `clean(" AI ") == "ai"`.

```python
# 7
class Student:
    def __init__(self, hours=0):
        if hours < 0:
            raise ValueError("hours must be nonnegative")
        self.hours = hours
    def study(self, extra):
        if extra < 0:
            raise ValueError("extra must be nonnegative")
        self.hours += extra
    def summary(self):
        return f"{self.hours} hours"

student = Student(2)
student.study(3)
assert student.summary() == "5 hours"

# 8
class Upper:
    def process(self, text):
        return text.upper()
class Lower:
    def process(self, text):
        return text.lower()
assert [p.process("Ai") for p in [Upper(), Lower()]] == ["AI", "ai"]

# 9
def positive_integer(text):
    try:
        number = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected a whole number") from exc
    if number <= 0:
        raise ValueError("Expected a positive number")
    return number
assert positive_integer("3") == 3
try:
    positive_integer("-2")
except ValueError as exc:
    print(exc)

# 10
import json
from tempfile import TemporaryDirectory
from pathlib import Path

with TemporaryDirectory() as folder:
    path = Path(folder) / "record.json"
    path.write_text(json.dumps({"day": 2}), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == {"day": 2}

# 11
def evens(n):
    for value in range(0, n, 2):
        yield value

assert list(evens(7)) == [0, 2, 4, 6]
print("Exercises 7–11 passed")
```

```python
# 12
from functools import wraps

def count_calls(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)
    wrapper.calls = 0
    return wrapper

@count_calls
def double(x):
    return x * 2

assert double(3) == 6
assert double(4) == 8
assert double.calls == 2

# 13
from contextlib import contextmanager

events = []
@contextmanager
def managed():
    events.append("setup")
    try:
        yield
    finally:
        events.append("cleanup")

with managed():
    events.append("body")
assert events == ["setup", "body", "cleanup"]

# 14
from dataclasses import dataclass

@dataclass(frozen=True)
class Task:
    title: str
    done: bool = False
    def __post_init__(self):
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title required")
        if type(self.done) is not bool:
            raise ValueError("done must be boolean")

assert Task("Python").done is False
try:
    Task(" ")
except ValueError as exc:
    print(exc)

# 15
import os
from unittest.mock import patch

def timeout_setting() -> float:
    value = float(os.getenv("STUDY_TIMEOUT", "10"))
    if not 0 < value <= 120:
        raise ValueError("invalid timeout")
    return value

with patch.dict(os.environ, {"STUDY_TIMEOUT": "5"}):
    assert timeout_setting() == 5.0
with patch.dict(os.environ, {"STUDY_TIMEOUT": "-1"}):
    try:
        timeout_setting()
    except ValueError:
        print("Invalid timeout rejected")
print("Exercises 12–15 passed")
```

```python
# 16: offline sample from this lesson
from collections import Counter
posts = [{"userId": 1}, {"userId": 1}, {"userId": 2}]
assert dict(Counter(p["userId"] for p in posts)) == {1: 2, 2: 1}

# 17: simulated I/O
import asyncio
async def worker(value):
    await asyncio.sleep(0.01)
    return value * 2
async def main():
    result = await asyncio.gather(worker(2), worker(3))
    assert result == [4, 6]
if __name__ == "__main__":
    asyncio.run(main())
print("Exercises 16–17 passed")
```

```python
# PACKAGE: exercise 18. Run from the extracted outer toolkit folder.
import unittest
from python_ai_toolkit import normalize_text, chunked

class ExerciseTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize_text("  AI  "), "ai")
    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            chunked([1, 2], 0)

result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(ExerciseTests))
print(result.wasSuccessful())
```

---

## 21. Interview questions, revision and assessment

### 21.1 Rapid revision cheat sheet

| Concept | One-line memory trick |
|---|---|
| Function | Named reusable behavior; return gives data back |
| Parameter/argument | Placeholder/actual supplied value |
| *args / **kwargs | Collect positional tuple / keyword dict |
| Scope | LEGB lookup for ordinary function names |
| Closure | Function preserves access to enclosing variables |
| Lambda | Single-expression function |
| Recursion | Base case + smaller subproblem |
| Module | Importable code unit |
| Package | Organizes modules/subpackages |
| Class / object | Definition / instance |
| self | Current instance |
| Inheritance | Specializes another class |
| Polymorphism | Common operation, different implementation |
| Composition | Object uses another object |
| Exception handling | Control response to failure, preserve useful causes |
| File handling | Open with proper mode/encoding; close reliably |
| CSV | Table text with proper quoting |
| JSON | Structured text interchange |
| Iterator | next item plus state |
| Generator | Lazy iterator from yield |
| Decorator | Transform/wrap callable behavior |
| Context manager | Setup and cleanup around scoped work |
| Type hint | Declared expectation, not automatic validation |
| Dataclass | Record class with generated methods |
| Env var | External configuration string |
| API key | Sensitive service credential |
| GET | Read-oriented HTTP method |
| REST | Resource-oriented HTTP architectural style in typical usage |
| asyncio | Cooperative concurrency for waiting-heavy tasks |
| Unit test | Automated small behavior check |
| Mock | Controlled substitute for dependency |
| Debugger | Pause and inspect execution |

### 21.2 Interview Q&A

1. **What is the difference between print and return?** Print displays data; return makes a value available to the caller and exits the current call (subject to cleanup).
2. **What does `*args` collect?** Extra positional arguments into a tuple.
3. **What does `**kwargs` collect?** Extra keyword arguments into a dictionary.
4. **When is a default argument evaluated?** At definition time; shared mutable defaults can retain state.
5. **What is local variable scope?** Names inside a function normally accessible in that function's body; outer scopes may supply names when not local.
6. **What is a closure?** A callable retaining access to its enclosing function's relevant variables.
7. **When should you use lambda?** Small single-expression logic, often as a sort key; use def for clearer complex behavior.
8. **What prevents infinite recursion?** Valid base case and progress to it.
9. **Does Python optimize tail calls automatically?** CPython does not automatically eliminate tail-recursive stack frames.
10. **Module vs package?** Module is a code unit; package organizes submodules.
11. **What does __name__ == "__main__" check?** Direct/main-module execution; prevent unnecessary actions on import.
12. **Class vs object?** Class defines structure/behavior; instance is a concrete object.
13. **What does __init__ do?** Initializes the instance created by __new__.
14. **What is self?** Conventional reference to current instance passed to bound instance methods.
15. **What is a class attribute?** Name on the class, commonly shared/looked up by its instances.
16. **What is a property?** Descriptor exposing controlled/computed attribute-style access.
17. **Inheritance vs composition?** Is-a specialization vs has-a collaborator.
18. **How can polymorphism work without inheritance?** Duck typing: distinct objects provide required behavior.
19. **What does super() do?** Delegates lookup through the method resolution order.
20. **Why catch specific exceptions?** Handle only expected failures and avoid hiding defects.
21. **Difference between else and finally in try?** else runs after a successful try; finally runs for cleanup during ordinary unwinding.
22. **What does raise ... from exc do?** Explicitly links an exception with its cause.
23. **Why use with open?** Handle closes during normal/exception exit.
24. **Why newline="" for csv?** Lets parser/writer handle newlines correctly, including quoted line breaks.
25. **Difference between dump and dumps?** dump writes to file; dumps returns serialized string.
26. **Why not automatically convert all CSV numbers?** Numeric-looking identifiers/formatting may be meaningful; conversion needs schema.
27. **Iterator vs iterable?** Iterable provides iterator; iterator produces next values and tracks progress.
28. **What does yield do?** Produces a value and suspends generator until resumed.
29. **How does a generator improve memory usage?** Avoids materializing whole streams when consumption is incremental.
30. **Why use wraps in decorators?** Preserve useful metadata and wrapped reference.
31. **What is __exit__ return value used for?** Truthy suppresses exceptions; falsy propagates them.
32. **Do type hints validate user inputs?** No; use explicit runtime validation and static checking.
33. **Why use field(default_factory=list)?** New mutable value per instance.
34. **Does frozen dataclass guarantee deep immutability?** No; fields may reference mutable objects.
35. **Why not hardcode API keys?** They may be leaked via source control, logs or sharing.
36. **Authentication vs authorization?** Identity verification vs access permission.
37. **What does HTTP 429 mean?** Rate-limited; respect server guidance and limits.
38. **Why have an HTTP timeout?** Avoid indefinitely waiting; distinguish timeout from a total request deadline.
39. **Concurrency vs parallelism?** Overlapping progress vs simultaneous execution.
40. **Why shouldn't async functions call time.sleep for waiting?** It blocks the event-loop thread; use asyncio.sleep for asynchronous waiting.
41. **What does gather return?** Results in input order; errors require deliberate handling.
42. **What is TaskGroup?** Structured async task lifetime management (3.11+).
43. **What is a mock?** A controllable substitute for a real dependency.
44. **Why test boundary conditions?** Many bugs occur at empty, zero, missing and invalid cases.
45. **What is a regression test?** A test protecting previously fixed behavior.
46. **Unit vs integration tests?** Small component vs components working together.
47. **How can you debug a function?** Reproduce input, inspect stack/values, isolate error, add test.
48. **What is the toolkit's main limitation?** Small-data teaching implementation, no guarantee of production-grade networking, scalability or live service availability.

### 21.3 Closed-notes assessment (30 marks)

Each question is worth 3 points.

1. Write a reusable normalize_text function, then explain parameter, return and the difference from print.
2. Write factorial(n) recursively with input validation and base case; trace n=3.
3. Define a class with an instance field, an instance method and a method shared at class level. Explain self/cls.
4. Explain inheritance, overriding, polymorphism and composition using an example.
5. Write try/except/else/finally for converting a string to an integer. Explain when each branch runs.
6. Given CSV text with a quoted comma, explain why csv.reader is safer than split(","). Explain dump vs dumps.
7. Create a generator returning numbers 0 through 2; explain what happens after exhaustion.
8. Explain decorator wrapping and context management; name one use of each.
9. Explain why a type hint is not validation, why API keys need secure storage and how HTTP errors should be handled.
10. Explain async gather vs sequential await and write a unit test for a function's error case.

**Answer key / marking guidance**

1. Function using strip/casefold or whitespace collapse; argument supplied, return result, print side effect.
2. Valid integer n ≥0; n=0 →1; n*factorial(n-1); 3 × 2 × 1 × 1 →6.
3. Class initialization; self refers to instance; @classmethod receives cls. Correct call example.
4. Inheritance is-a; overriding behavior; multiple compatible implementations; composition has-a. E.g. model clients and pipeline.
5. try int conversion; except ValueError; else successful conversion; finally cleanup/logging.
6. csv understands field quoting; dump writes file, dumps returns JSON string.
7. yield in for range(3); next produces 0,1,2; next raises StopIteration or default if supplied.
8. Decorator returns transformed callable (e.g. timer); context manager setup/cleanup (e.g. file handles).
9. Python doesn't enforce normal annotations; validate external input; store credentials securely, avoid logs; status/format validation + specific errors/timeouts.
10. gather overlaps independent waits, returns input order; sequential await waits in sequence; assertRaises for expected exception.

Score target: 24/30 or better. Revisit concepts where you cannot justify behavior.

### 21.4 Troubleshooting guide

| Symptom | Likely cause | Fix |
|---|---|---|
| ModuleNotFoundError | Wrong working folder/interpreter or missing optional package | Use outer toolkit folder; select interpreter; install only named optional dependency |
| ImportError from partially initialized module | Circular import or name shadowing | Rename colliding file; restructure dependencies |
| UnboundLocalError | Local binding referenced before assignment | Initialize or restructure scope; don't blindly add global |
| RecursionError | Too many calls/invalid progress | Check base case or switch to iteration |
| TypeError from call | Incorrect number/kinds of arguments | Inspect signature and values |
| Mutable defaults accumulate | Shared default object | Use None sentinel and create inside |
| ValueError | Invalid value/conversion | Validate and report clearly |
| FileNotFoundError | Wrong path or cwd | Inspect Path.cwd()/actual file location |
| UnicodeDecodeError | Wrong or malformed encoding | Check file encoding; don't silently ignore corruption |
| CSV rows malformed | Invalid widths/quoting | Use parser and validate headers/rows |
| JSONDecodeError | Invalid JSON syntax or HTML body | Inspect response content type and format |
| HTTP 401/403 | Authentication/permission | Review credentials and authorized scope; don't bypass |
| HTTP 429 | Rate limit | Stop/observe documented retry policy and limits |
| Network timeout | Connectivity, remote slowness | Report, use bounded retry only if appropriate; fixture for offline learning |
| Coroutine never awaited | Called async def without awaiting/scheduling | Await or schedule properly |
| asyncio.run cannot run from running event loop | Notebook already owns loop | Use await main() in notebook or terminal script |
| Tests discover zero cases | File/method naming or wrong folder | Use discover -s tests -v, test_*.py and test_ methods |
| Mock seems ignored | Patched wrong lookup location | Patch the name in module being tested |
| Key exposed in Git | Secret accidentally committed | Revoke/rotate, stop sharing and follow safe cleanup process |

---

## 22. GitHub and references

### 22.1 Save your learning output

From repository root, ensure folder names match your files, update README progress and stage only reviewed content:

```bash
git status
git add Day-02-Advanced-Python/ README.md
git diff --cached --stat
git status
git commit -m "Complete Day 02 advanced Python toolkit"
git push
```

If repository has not been created or remote not configured, follow the Day 1 GitHub walkthrough. Review files and actual staged diff (including notebook outputs if used). Never commit .venv, __pycache__, .env or private data. The toolkit's own .gitignore excludes generated output, caches and secrets. Keep .env.example placeholder-only.

### 22.2 Daily reflection

```text
DAY 02 — ADVANCED PYTHON
Date:
Hours studied:
Functions / OOP / errors concepts I can explain:
Most difficult three topics:
CSV converter: expected rows / actual rows:
Public API live GET: completed or blocked (reason):
Offline fixture processing result:
Toolkit commands and modifications:
Provided test result:
Additional tests written:
Debugging mistakes and fixes:
Assessment score /30:
GitHub commit:
Topics to revisit before Day 3:
```

### 22.3 Master checklist

- [ ] Functions, parameter kinds, return, scope, closures and mutable defaults
- [ ] Lambda, sorting, map/filter/reduce
- [ ] Recursion, base cases, stack, iteration and memoization
- [ ] Modules, imports, packages and environment
- [ ] OOP, classes, objects, self, class and static methods
- [ ] Inheritance, overriding, polymorphism and composition
- [ ] Exception handling, chaining and validation
- [ ] Text/binary files, modes, paths and cleanup
- [ ] CSV, JSON, validation and serialization
- [ ] Iterators, generators and batches
- [ ] Decorators, wraps and timing
- [ ] Context manager protocol and resource cleanup
- [ ] Type hints, TypedDict, Protocol and dataclasses
- [ ] Environment configuration and key security
- [ ] HTTP, REST, public API and response validation
- [ ] asyncio, coroutines, tasks, timeouts and concurrency
- [ ] unittest, mocks, debugging and regression checks
- [ ] Four practical assignments attempted independently
- [ ] Toolkit stored in personal GitHub repository

### 22.4 Official references and further reading

The examples and explanations in this guide are original teaching material. Use official documentation when checking arguments, behavior and version compatibility.

- Python 3.12 tutorial: <https://docs.python.org/3.12/tutorial/>
- Defining functions: <https://docs.python.org/3.12/tutorial/controlflow.html#defining-functions>
- Modules and packages: <https://docs.python.org/3.12/tutorial/modules.html>
- Classes: <https://docs.python.org/3.12/tutorial/classes.html>
- Exceptions: <https://docs.python.org/3.12/tutorial/errors.html>
- Input/output: <https://docs.python.org/3.12/tutorial/inputoutput.html>
- Python packaging: <https://packaging.python.org/en/latest/tutorials/packaging-projects/>
- pathlib: <https://docs.python.org/3.12/library/pathlib.html>
- csv: <https://docs.python.org/3.12/library/csv.html>
- json: <https://docs.python.org/3.12/library/json.html>
- itertools: <https://docs.python.org/3.12/library/itertools.html>
- functools: <https://docs.python.org/3.12/library/functools.html>
- contextlib: <https://docs.python.org/3.12/library/contextlib.html>
- typing: <https://docs.python.org/3.12/library/typing.html>
- dataclasses: <https://docs.python.org/3.12/library/dataclasses.html>
- os: <https://docs.python.org/3.12/library/os.html>
- python-dotenv: <https://pypi.org/project/python-dotenv/>
- HTTP methods/status reference: <https://developer.mozilla.org/en-US/docs/Web/HTTP>
- urllib.request: <https://docs.python.org/3.12/library/urllib.request.html>
- JSONPlaceholder: <https://jsonplaceholder.typicode.com/>
- Requests quickstart: <https://requests.readthedocs.io/en/latest/user/quickstart/>
- HTTPX async support: <https://www.python-httpx.org/async/>
- asyncio tasks: <https://docs.python.org/3.12/library/asyncio-task.html>
- unittest: <https://docs.python.org/3.12/library/unittest.html>
- unittest.mock: <https://docs.python.org/3.12/library/unittest.mock.html>
- pytest: <https://docs.pytest.org/>
- pdb: <https://docs.python.org/3.12/library/pdb.html>
- logging: <https://docs.python.org/3.12/library/logging.html>

---

**End of Day 02 — Project AI 2027**

Day 3 will start linear algebra, calculus, probability and statistics for AI. Before proceeding, you should be able to write a reusable function, organize a simple package, catch errors, read and write structured data, inspect a JSON API response and test your code. All of those will be useful throughout the remaining bootcamp.
