<!--
======================================================================
-->
# PROJECT AI 2027 | DAY 01: AI AND PYTHON FUNDAMENTALS

<!--
======================================================================
-->
Planned date: 01 January 2027 (you may start earlier)  
Level: Absolute beginner  
Core study time: 8 hours; optional extra practice: up to 2 hours  
Prerequisites: Basic computer usage and arithmetic, nothing about AI.  
Goal: Explain fundamental AI concepts, write small Python programs,  
      and build a rule-based conversational assistant independently.

## HOW TO USE THIS NOTEBOOK
<!--
-----------------------
-->
This is a plain UTF-8 text lesson for GitHub and offline revision.
Work through the sections in sequence. Read, predict what the examples
will do, type them yourself, run them, change a value, and explain the
result. Do not simply copy the code. Complete the exercises before
reading their solutions.

## TABLE OF CONTENTS
<!--
-----------------
-->
- [00. Setup and prerequisite checklist](#section-00)
- [01. Intelligence and AI: simple and technical definitions](#section-01)
- [02. Evolution, types and capabilities of AI](#section-02)
- [03. AI vs ML vs DL vs Data Science](#section-03)
- [04. Rules, search, knowledge and learning](#section-04)
- [05. Generative, discriminative and agentic AI](#section-05)
- [06. Applications, lifecycle, limits and ethics](#section-06)
- [07. Python setup, interpreter and first program](#section-07)
- [08. Variables, types and conversion](#section-08)
- [09. Operators and expressions](#section-09)
- [10. Input, output and strings](#section-10)
- [11. Conditions and Boolean logic](#section-11)
- [12. Loops and range](#section-12)
- [13. Lists, tuples, sets, dictionaries](#section-13)
- [14. Comprehensions and beginner debugging](#section-14)
- [15. Practice lab: 15 exercises](#section-15)
- [16. Mini-project: Rule-based assistant](#section-16)
- [17. Exercise solutions](#section-17)
- [18. Interview questions and self-assessment](#section-18)
- [19. Revision, repository and references](#section-19)

<!--
======================================================================
-->

<a name="section-00"></a>

## 00. PREREQUISITES AND DAILY SCHEDULE

<!--
======================================================================
-->

### KNOWLEDGE CHECK

- [ ] I can create a folder and save a file.
- [ ] I know basic arithmetic (+, -, multiplication and division).
- [ ] I can follow instructions in a terminal.
No calculus, ML, API, GPU or advanced programming knowledge needed.

### SOFTWARE CHECK

- [ ] Python (a compatible, supported version; 3.12 is a reasonable
    starting choice for this course).
- [ ] VS Code and Microsoft Python extension.
- [ ] Optional: VS Code Jupyter extension and JupyterLab for notebooks.
- [ ] Git; a GitHub account if you want to publish your notes.
- [ ] A web browser for documentation.
Do not install CUDA, Docker, Ollama, PyTorch or paid API services for Day 1.

**Official download pages:**  
Python: https://www.python.org/downloads/  
VS Code: https://code.visualstudio.com/download  
Git: https://git-scm.com/downloads  
GitHub: https://github.com/  
Optional online notebook: https://colab.research.google.com/  

**Windows setup:**  
1. Install Python from its official website using the appropriate
   installer or manager for your operating system. Open a new terminal.
2. Install VS Code. Open Extensions. Search for "Python" by Microsoft.
3. Open the terminal in VS Code (Terminal > New Terminal).
4. Enter these commands one at a time:  
   `   python --version`  
   `   python -m pip --version`  
   `   git --version`  
   If python is not recognized, try py --version on Windows, or
   python3 --version on macOS/Linux. Use the working interpreter command
   in the examples below if it differs from python.
5. Create a learning folder:  
   `   mkdir AI-Engineering-Journey-2027`  
   `   cd AI-Engineering-Journey-2027`  
   `   mkdir Day-01-AI-and-Python`  
   `   cd Day-01-AI-and-Python`  
6. Optional but good practice: create a separate Python environment.
   `   python -m venv .venv`  

**   Activate on Windows PowerShell:**  
   `   .\.venv\Scripts\Activate.ps1`  
   On Windows Command Prompt:  
   `   .venv\Scripts\activate.bat`  
   On macOS/Linux:  
   `   source .venv/bin/activate`  

   If PowerShell blocks activation, do not weaken system-wide security
   settings. You can use the Command Prompt method or select the
   .venv interpreter in VS Code and run its Python directly:  
   `   .\.venv\Scripts\python.exe --version`  
7. In VS Code, open your folder. Select Python: Select Interpreter
   from the Command Palette if needed. Choose your .venv interpreter.
8. Create hello.py, type print("Hello, AI!"), save, and run:  
   `   python hello.py`  
   Expected: Hello, AI!

Day 1 uses Python's standard built-in features, so third-party packages
are not required. If you choose a local notebook, install only:  
   python -m pip install jupyterlab ipykernel
   jupyter lab
A browser opens; create a Python notebook and execute a cell:  
   print("Hello, AI!")

If local installation is not ready, use Google Colab and make a
notebook. Colab requires internet access. Save/download it before
ending a session. Do not put private data or credentials in notebooks.

### CORE SESSIONS

Setup: 30 min | AI fundamentals: 2 h | Python: 2.5 h  
Exercises: 1.5 h | Mini-project: 1 h | Revision: 30 min  
Take breaks outside these hours. If a prerequisite is unclear, slow
down and revise instead of treating a timetable as a deadline.

<!--
======================================================================
-->

<a name="section-01"></a>

## 01. WHAT IS INTELLIGENCE? WHAT IS AI?

<!--
======================================================================
-->

**Baby explanation:**  
Imagine a child who sees several cats and dogs and eventually starts
recognizing new ones. The child has picked up useful patterns from
experience. An image classifier can also learn patterns from labeled
examples. The comparison is only an analogy: a model does not learn
or understand in exactly the same way as a human child.

![Cat and dog example for learning from labeled examples](../Assests/cat-dog-classification.png)

Intelligence is a broad idea involving abilities such as learning,
reasoning, adapting, solving problems and making decisions.
Artificial Intelligence (AI) is a field of computer science that
develops systems capable of tasks associated with intelligence,
including perception, language, planning, reasoning and learning.

**Examples of tasks:**  
- Recognize objects in photographs (perception).
- Predict whether an email may be spam (classification).
- Find a route through a map (search/planning).
- Generate a response to a question (language generation).
- Choose or recommend items based on context (recommendation).
- Use tools to accomplish a bounded task (agent workflow).

Important: AI is not one software package, not necessarily a robot,
and not necessarily a conscious mind. A software system can exhibit
useful behavior without having human-like understanding.

**Traditional programming:**  
A developer writes rules. Data flows through a program to produce
an output. Example: if marks >= 40, return "Pass".

**Supervised machine learning:**  
During training, data and target labels are used by an algorithm
to estimate a model's parameters. During inference, the trained
model processes new data and predicts an output.


```text
    TRADITIONAL: data + rules -> program -> result
    ML TRAINING: examples + labels -> algorithm -> fitted model
    ML INFERENCE: new example -> fitted model -> prediction
```


![Traditional programming and machine-learning training and prediction](../Assests/traditional-programming-vs-machine-learning.png)

A fixed rule can be the better solution when a reliable rule already
exists. You do not need a model for everything.

Tiny example: classify in Python using a fixed rule.

<sub>PYTHON_EXAMPLE</sub>

```python
marks = 65
if marks >= 40:
    print("Pass")
else:
    print("Fail")
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: Pass`  
This is ordinary programmed logic, not trained machine learning.

Checkpoint: Could you explain the difference between writing a rule
and learning a model from data?

<!--
======================================================================
-->

<a name="section-02"></a>

## 02. EVOLUTION AND TYPES OF AI

<!--
======================================================================
-->

**A short historical overview (a simplified timeline, not every event):**  
- 1950s: foundational work on computation and machine intelligence;
  Alan Turing's imitation game and early symbolic AI.
- Mid-to-late 20th century: search, logic, game-playing programs and
  expert systems with explicitly represented rules.
- Later decades: statistical approaches and machine learning become
  increasingly important; periods of enthusiasm and reduced funding
  are often called AI winters.
- 2010s: larger datasets, improved GPU computing and deep learning
  drive advances in speech, vision and language.
- 2017 onward: Transformer architecture becomes an important
  foundation for many language models.
- 2020s: wider adoption of generative models, multimodal systems
  and tool-enabled AI applications.

**Categories by capability:**  
1. Narrow or task-focused AI (ANI): systems intended for a specific
   task or family of tasks. Examples: a spam classifier, recommender,
   language model or vision model. Broad general-purpose models can
   handle many tasks but that alone does not establish human-level
   general intelligence.
2. Artificial General Intelligence (AGI): a proposed category for
   systems that could generalize across a wide range of cognitive
   tasks, often with human-comparable capability. Definitions and
   benchmarks differ; do not treat this as a settled milestone.
3. Artificial Superintelligence (ASI): a hypothetical category for
   AI substantially exceeding human abilities across broad domains.
   It is not a confirmed technology we will install in this course.

**Educational categories sometimes used for AI behavior:**  
- Reactive systems: respond to current state.
- Limited-memory systems: use previous observations or stored context.
- Theory-of-mind and self-aware AI: research or speculative concepts;
  these are not evidence that ordinary chatbots are conscious.
These are not a universal engineering taxonomy.

CHECKPOINT: Modern generative AI, AGI and ASI are not synonyms.

<!--
======================================================================
-->

<a name="section-03"></a>

## 03. AI VS ML VS DL VS DATA SCIENCE

<!--
======================================================================
-->

AI = the larger field of building systems that perform intelligent
     tasks, including both rule-based and learning-based approaches.
ML (Machine Learning) = a family of AI methods that fit patterns
     or decision rules using data rather than specifying every rule.
DL (Deep Learning) = a subset of ML based on neural networks with
     multiple layers of computation.
Data Science = an overlapping field concerned with collecting,
     cleaning, analyzing, visualizing and interpreting data; it
     often uses statistics and ML but is not simply a subset of AI.


```text
    +------------------------- AI --------------------------+
    |   symbolic logic, search, rule-based systems          |
    |   +-------------------- ML ------------------------+ |
    |   |  regression, trees, clustering                 | |
    |   |  +---------------- DL ----------------------+  | |
    |   |  |  neural networks, Transformer models    |  | |
    |   |  +------------------------------------------+  | |
    |   +------------------------------------------------+ |
    +------------------------------------------------------+
```


![Artificial intelligence, machine learning and deep learning hierarchy](../Assests/ai-ml-deep-learning-hierarchy.png)

    Data science overlaps with ML and includes non-AI analysis.

**Core vocabulary:**  
Data: recorded observations (numbers, text, images, audio).
Dataset: collection of observations.
Feature: an input attribute used by a model; e.g., house size.
Label/target: expected answer for a supervised training example;
             e.g., the observed selling price of a house.
Algorithm: a procedure for solving a problem.
Model: a learned function or computational representation.
Parameter: an internal value adjusted during training.
Training: fit the model to training examples.
Inference: use the trained model for an output on input data.
Prediction: model estimate, not a guaranteed fact.
Loss: a measure of prediction error used during training.
Evaluation: measure performance on appropriate unseen examples.

**Three important learning paradigms:**  
- Supervised learning: training examples have targets. Predict a
  category (classification) or numeric quantity (regression).
- Unsupervised learning: examples lack the specific target labels
  used for supervised training. Find structure such as clusters.
- Reinforcement learning: an agent learns behavior from rewards
  and interactions with an environment.
Self-supervised learning creates training targets from the data
itself, e.g., predicting missing or next tokens. We revisit this.

**Scenario:**  
Predicting house price -> regression.
Predicting spam or not spam -> classification.
Grouping customers by patterns -> clustering.
Learning game decisions from rewards -> reinforcement learning.

<!--
======================================================================
-->

<a name="section-04"></a>

## 04. SYMBOLIC AI, SEARCH, KNOWLEDGE AND LEARNING

<!--
======================================================================
-->

Symbolic AI: represent concepts and rules explicitly.
Example knowledge:  
  A triangle is a polygon.
  If an object is a triangle, infer that it is a polygon.
Advantages: rules can be inspected and explained.
Limitations: human-written rules are difficult to scale to messy,
ambiguous situations.

**A rule-based system has:**  
- A knowledge base (facts and rules).
- A mechanism to match/apply rules.
- Inputs and outputs.
Example:  

<sub>PYTHON_EXAMPLE</sub>

```python
shape = "triangle"
if shape == "triangle":
    print("A triangle is a polygon.")
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: A triangle is a polygon.`  

Learning-based AI: estimate useful representations or behavior
from data. Often more flexible than fixed rules on complex data,
but quality depends on data, training and evaluation. A hybrid
system may combine a learned model with fixed business rules.

**Search:**  
You stand at A and want to reach E through a small network:  

```text
       A
      / \
     B   C
     |   |
     D   E
```

A search algorithm explores candidate states to find a goal.
- State: current situation (e.g., A).
- Action: change state (e.g., travel from A to B).
- Goal: desired state (E).
- Path cost: measure such as distance, time or number of steps.

Breadth-first search (BFS): explore level by level. In an unweighted
graph, it finds a path with the fewest edges, if a path exists.
Depth-first search (DFS): follow one branch deeply, then backtrack.
It need not find the shortest path.
A* uses a cost-so-far and an estimate of remaining cost; with
appropriate conditions on the heuristic and implementation it can
find an optimal path. We are not implementing A* today.
A heuristic is a useful estimate that guides a search, not a guarantee.

**Knowledge representation:**  
- Rules: IF condition THEN conclusion.
- Graphs: entities connected by relationships.
- Facts: a statement about an entity.
- Ontologies: organized concepts and relations in a domain.
Later, vectors and embeddings represent information numerically
for tasks such as semantic search; they are different from explicit
logical facts.

Optional trace exercise: using left-before-right expansion, what
order would BFS visit A, B, C, D, E? Answer: A, B, C, D, E.

<!--
======================================================================
-->

<a name="section-05"></a>

## 05. GENERATIVE AI, DISCRIMINATIVE AI AND AGENTIC AI

<!--
======================================================================
-->

Discriminative models generally learn to predict labels or outcomes
from inputs, often directly modeling a conditional distribution or
decision boundary. Example: spam vs not spam.
Generative models learn a distribution or process that can produce
new samples or content. Example: a language model generating a reply.
These categories describe modeling approaches; generative models
can also be used for classification.

**Examples:**  
- Binary classification: email -> spam label.
- Regression: house features -> estimated price.
- Text generation: prompt -> generated response.
- Image generation: text description -> image.

LLM = Large Language Model. A type of model trained on large
collections of token sequences. It can generate text token by token
and can power many language tasks. We study training and architecture
in Days 8-10.

Prompt: instruction/input to a generative model.
Token: chunk of text as represented by a tokenizer. It may be part
of a word, a whole word or other symbols; not necessarily a word.

AI agent: a system that uses a model or decision procedure, available
tools and state to work towards an assigned goal.
    goal -> plan/choose action -> execute tool -> observe result
        -> evaluate -> repeat within limits or stop
Agents vary in autonomy. A chatbot answering directly is not
automatically an agent. An agent does not need consciousness.
Example: a research assistant searches an approved document store,
reads results, drafts a summary and checks citations. A system that
changes external data should require appropriate authorization.

**Terminology:**  
AI assistant = helps a person with tasks, broad label.
AI agent = can make bounded decisions or execute steps toward goals.
Workflow = sequence of coordinated operations; it may be deterministic.
Do not grant agents unlimited tool access or indefinite execution.

<!--
======================================================================
-->

<a name="section-06"></a>

## 06. AI APPLICATIONS, LIFECYCLE, LIMITS AND ETHICS

<!--
======================================================================
-->

**Applications and examples:**  
Education: practice and tutoring support; verify explanations.
Business: document processing, search, customer support.
Software: code assistance; review and test all output.
Healthcare: clinical decision-support tools with expert validation.
Finance: detecting anomalies; validate fairness and reliability.
Transport: route planning and perception assistance.
Accessibility: captions, transcription and assistive interfaces.

**Typical AI development lifecycle:**  
1. Define the real problem and measurable success criteria.
2. Obtain lawful, relevant data with appropriate permission.
3. Explore and clean the data; document limitations.
4. Create train/validation/test splits where appropriate.
5. Build a simple baseline.
6. Train or select a model.
7. Evaluate it on suitable unseen examples.
8. Build and test the application and human controls.
9. Deploy, monitor performance and maintain the system.
10. Update or roll back safely if quality degrades.

**Limitations:**  
- Hallucinations: generated claims can be plausible but wrong.
- Bias: data or design choices can lead to unfair outputs.
- Distribution shift: new data differs from the training data.
- Overfitting: learning training examples too closely and doing
  poorly on new examples.
- Data leakage: training or selection has access to information that
  would not be available at real prediction time.
- Privacy and security risks: confidential information, injected
  instructions, unapproved tool access.
- Compute, latency, memory, and cost constraints.
- Model results are not proof of understanding or correctness.

**Responsible AI principles:**  
Accuracy, fairness, transparency about limitations, privacy,
security, accountability and human oversight appropriate to risk.
Protect API keys and private files. Test with representative data.
Use licensed or approved datasets. Evaluate important outputs.
A human must retain appropriate control over consequential actions.

CHECKPOINT: You create a chatbot that gives a confident false answer.
Is confidence evidence of truth? No. Check against trustworthy evidence.

<!--
======================================================================
-->

<a name="section-07"></a>

## 07. PYTHON: YOUR FIRST PROGRAM

<!--
======================================================================
-->

Why Python?
Its readable syntax and ecosystem make it popular for AI and data
science. Python is a general-purpose programming language, not
itself an AI system.

What happens internally?
A common Python implementation, CPython, parses source code,
compiles it to bytecode and runs it using an interpreter. Other
implementations may work differently. We focus on writing and
running source files, not interpreter implementation today.

A .py file holds source code. An .ipynb file holds notebook cells
and associated metadata; it can also contain outputs.
In a terminal use python file.py. In a notebook run a cell.
In notebooks execution order matters; restart/run all to check.


<sub>PYTHON_EXAMPLE</sub>

```python
print("Hello, world!")
print("Welcome to Project AI 2027")
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
Hello, world!
Welcome to Project AI 2027
```


**Explanation:**  
print is a built-in function (a named reusable operation).
Parentheses contain what we want to display.
Quotes mark a string (text).
Each print above writes a line, by default ending in a newline.

**Comments:**  

<sub>PYTHON_EXAMPLE</sub>

```python
# This is a comment. Python ignores it as an instruction.
print("I am learning Python")  # This comment is on the same line.
```

<sub>END_PYTHON_EXAMPLE</sub>


Indentation groups statements in Python. Use four spaces per
indentation level and avoid mixing tabs and spaces.

<!--
======================================================================
-->

<a name="section-08"></a>

## 08. VARIABLES, DATA TYPES AND CONVERSIONS

<!--
======================================================================
-->

A variable is a name referring to an object/value, like a labeled
container in a simplified analogy. Assignment uses =, not ==.


<sub>PYTHON_EXAMPLE</sub>

```python
name = "Pranshu"
age = 21
learning_hours = 8.0
is_learning = True
unknown_result = None
print(name)
print(age)
print(type(name))
print(type(learning_hours))
print(type(is_learning))
```

<sub>END_PYTHON_EXAMPLE</sub>

`Expected: Pranshu, 21, <class 'str'>, <class 'float'>, <class 'bool'>`  
on separate lines. Example age is illustrative, not a claim about you.

**Types:**  
int   whole numbers: 42, -5
float decimal/floating-point values: 3.14; not all decimals are exact
str   text: "AI"
bool  True or False
NoneType: None, representing absence of a value
list  ordered mutable collection
tuple ordered immutable collection
set   unique hashable items, no guaranteed iteration order
dict  mapping of unique hashable keys to values

Python is dynamically typed: names can refer to different object
types at different times. Operations still obey type rules.
Python is case-sensitive: age and Age are different names.

Variable naming: use meaningful snake_case names, letters,
digits and underscores, do not start with a digit, avoid keywords.
Good: total_marks, model_name.
Bad: 1name, total marks, class (keyword).

**Assignment vs equality:**  

<sub>PYTHON_EXAMPLE</sub>

```python
x = 5
print(x == 5)
x = x + 2
print(x)
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: True, then 7.`  
x = x + 2 reads the old value, adds 2 and reassigns x.

**Conversions:**  

<sub>PYTHON_EXAMPLE</sub>

```python
text_number = "25"
number = int(text_number)
temperature = float("36.5")
label = str(100)
print(number + 5)
print(temperature)
print(label + " points")
print(bool(0), bool(1), bool("False"))
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
30
36.5
100 points
False True True
```

A non-empty string is truthy even if its text says "False".
int("hello") raises ValueError; it is not a valid integer string.
Use .strip() before checking an input string if whitespace matters.
Advanced input validation and exceptions are taught on Day 2.

<!--
======================================================================
-->

<a name="section-09"></a>

## 09. OPERATORS AND EXPRESSIONS

<!--
======================================================================
-->

**Arithmetic:**  

<sub>PYTHON_EXAMPLE</sub>

```python
a = 10
b = 3
print(a + b)  # addition: 13
print(a - b)  # subtraction: 7
print(a * b)  # multiplication: 30
print(a / b)  # true division: 3.3333333333333335
print(a // b) # floor division: 3
print(a % b)  # remainder: 1
print(a ** b) # exponentiation: 1000
```

<sub>END_PYTHON_EXAMPLE</sub>


// rounds toward negative infinity, not just toward zero.
Division by zero raises ZeroDivisionError.
Precedence: parentheses help explicitly structure computations.
`2 + 3 * 4 = 14; (2 + 3) * 4 = 20.`  
Use = for assignment, += -= *= to update an existing value.

Comparison operators: ==, !=, <, >, <=, >=.
Logical operators: and, or, not.
Membership: in, not in.
Identity: is tests object identity, not equality; use is None
to check for the special None object.
Bitwise operators (&, |, ^, ~, <<, >>) operate on integer bits;
they are not required today and not interchangeable with and/or.


<sub>PYTHON_EXAMPLE</sub>

```python
age = 20
has_id = True
print(age >= 18)
print(age >= 18 and has_id)
print(age < 18 or has_id)
print(not has_id)
print("AI" in "I learn AI")
```

<sub>END_PYTHON_EXAMPLE</sub>

`Expected: True, True, True, False, True (one per line).`  

<!--
======================================================================
-->

<a name="section-10"></a>

## 10. INPUT, OUTPUT AND STRINGS

<!--
======================================================================
-->

input() reads a line of text and returns a string.
Run this interactive example in a terminal or notebook:  

<sub>PYTHON_INTERACTIVE</sub>

```python
name = input("Enter your name: ").strip()
hours = int(input("How many hours will you study? "))
print(f"Hello, {name}! You planned {hours} hours.")
```

<sub>END_PYTHON_INTERACTIVE</sub>

Sample input: Pranshu, then 8.
`Expected: Hello, Pranshu! You planned 8 hours.`  
If the numeric input is not a valid integer, conversion fails.
We will handle such errors systematically on Day 2.

**f-strings:**  
f"Hello {name}" evaluates expressions in braces.
print can accept multiple values; sep controls the separator
and end controls the text inserted at the end.

Strings are ordered sequences of Unicode characters (code points).
Python string indices start at zero.

<sub>PYTHON_EXAMPLE</sub>

```python
word = "Python"
print(word[0])      # P
print(word[-1])     # n
print(word[0:3])    # Pyt
print(word[2:])     # thon
print(word[:4])     # Pyth
print(word[::-1])   # nohtyP
print(len(word))    # 6
```

<sub>END_PYTHON_EXAMPLE</sub>

Slice [start:stop:step] includes start, excludes stop.
Indexing outside the string raises IndexError.
Strings are immutable (you cannot set word[0] = "J").
Methods usually return a new string.


<sub>PYTHON_EXAMPLE</sub>

```python
message = "  Hello, AI!  "
clean = message.strip()
print(clean)
print(clean.lower())
print(clean.upper())
print(clean.replace("AI", "Python"))
print("one two three".split())
print("-".join(["AI", "ML", "DL"]))
print(clean.startswith("Hello"))
print(clean.find("AI"))
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
Hello, AI!
hello, ai!
HELLO, AI!
Hello, Python!
['one', 'two', 'three']
AI-ML-DL
True
7
```

find returns -1 if the substring is absent.
Escapes: \n = newline; \t = tab; \\ represents a backslash.
For text input from the assistant, .strip().lower() is useful.
It removes outer whitespace and normalizes case, but does not
understand meaning, punctuation variations or synonyms.

<!--
======================================================================
-->

<a name="section-11"></a>

## 11. CONDITIONS (IF, ELIF, ELSE)

<!--
======================================================================
-->

A condition allows a program to choose an action.
Baby analogy: if it is raining, take an umbrella; otherwise don't.


<sub>PYTHON_EXAMPLE</sub>

```python
marks = 78
if marks >= 90:
    print("Excellent")
elif marks >= 75:
    print("Very good")
elif marks >= 40:
    print("Pass")
else:
    print("Needs practice")
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: Very good`  
Python tests branches in order and runs the first true branch.
Indentation identifies the code belonging to each branch.


<sub>PYTHON_EXAMPLE</sub>

```python
number = 8
if number > 0:
    if number % 2 == 0:
        print("Positive even number")
    else:
        print("Positive odd number")
else:
    print("Not positive")
```

<sub>END_PYTHON_EXAMPLE</sub>


Nested conditions are possible but keep logic simple.
Truthy: most nonzero numbers and non-empty containers/strings.
Falsy: False, None, zero, empty string, empty collections.
and/or short-circuit. Do not assume they always return bool objects;
conditions use the truthiness of the result.

Checkpoint: what changes if an elif branch is tested before a more
specific condition? It may capture inputs before the specific branch.

<!--
======================================================================
-->

<a name="section-12"></a>

## 12. LOOPS AND RANGE

<!--
======================================================================
-->

A loop repeats instructions. AI applications often process many
records, batches or user requests; loops are fundamental.

**For loop (iterate over items):**  

<sub>PYTHON_EXAMPLE</sub>

```python
for i in range(1, 6):
    print(i)
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: 1, 2, 3, 4, 5 on separate lines.`  
range(start, stop, step): stop is excluded.
range(5) gives 0, 1, 2, 3, 4; range(5, 0, -1) counts down.


<sub>PYTHON_EXAMPLE</sub>

```python
total = 0
for n in range(1, 6):
    total += n
print(total)
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: 15`  
Trace: total = 0 -> 1 -> 3 -> 6 -> 10 -> 15.
This is an accumulator variable.

**While loop (repeat while a condition is true):**  

<sub>PYTHON_EXAMPLE</sub>

```python
count = 1
while count <= 3:
    print(count)
    count += 1
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: 1, 2, 3`  
If you forget the update, the condition can remain true forever.
Use Ctrl+C in a terminal to interrupt an accidental infinite loop.

break stops the nearest loop. continue skips the current iteration.

<sub>PYTHON_EXAMPLE</sub>

```python
for n in range(1, 8):
    if n == 3:
        continue
    if n == 6:
        break
    print(n)
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: 1, 2, 4, 5 on separate lines.`  

**Nested loops:**  

<sub>PYTHON_EXAMPLE</sub>

```python
for row in range(1, 3):
    for column in range(1, 4):
        print(row, column)
```

<sub>END_PYTHON_EXAMPLE</sub>

There are 2 * 3 = 6 prints. This matters for thinking about efficiency.

<!--
======================================================================
-->

<a name="section-13"></a>

## 13. COLLECTIONS: LISTS, TUPLES, SETS AND DICTIONARIES

<!--
======================================================================
-->

Choose a list for a sequence you want to change.
Choose a tuple for a fixed sequence.
Choose a set for uniqueness or membership operations.
Choose a dictionary for looking up values by keys.

### LIST


<sub>PYTHON_EXAMPLE</sub>

```python
scores = [80, 65, 90]
print(scores[0])
scores.append(75)
scores[1] = 70
print(scores)
print(len(scores))
print(sum(scores))
print(min(scores), max(scores))
print(sorted(scores))
print(scores)
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
80
[80, 70, 90, 75]
4
315
70 90
[70, 75, 80, 90]
[80, 70, 90, 75]
```


Other useful methods: extend, insert, remove, pop, sort, reverse.
remove(value) removes first matching item; pop(index) removes and
returns an item. sort modifies the list; sorted returns a new list.
Mutability matters: assignment can create an alias rather than copy.

<sub>PYTHON_EXAMPLE</sub>

```python
a = [1, 2]
b = a
b.append(3)
print(a)
c = a.copy()
c.append(4)
print(a, c)
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
[1, 2, 3]
[1, 2, 3] [1, 2, 3, 4]
```

copy is shallow; nested objects may still be shared.

### TUPLE


<sub>PYTHON_EXAMPLE</sub>

```python
point = (3, 4)
x, y = point
print(x, y)
print(point[0])
single = (10,)
print(type(single))
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: 3 4, 3, <class 'tuple'> (separate lines).`  
A tuple does not allow replacing an element. A tuple may contain
mutable objects, whose own contents can still be changed.

### SET


<sub>PYTHON_EXAMPLE</sub>

```python
topics = {"AI", "ML", "AI", "Python"}
print(len(topics))
topics.add("DL")
print("AI" in topics)
a = {1, 2, 3}
b = {3, 4}
print(sorted(a | b))
print(sorted(a & b))
print(sorted(a - b))
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output: 3, True, [1, 2, 3, 4], [3], [1, 2] (separate lines).`  
A set removes duplicates and supports union, intersection and
difference. Sets have no indexing. Empty set: set(); {} is a dict.
Set elements must be hashable (ordinary numbers, strings, etc.).

### DICTIONARY


<sub>PYTHON_EXAMPLE</sub>

```python
student = {"name": "Pranshu", "day": 1, "completed": False}
print(student["name"])
student["completed"] = True
student["topic"] = "AI"
print(student.get("score", "Not graded"))
for key, value in student.items():
    print(key, ":", value)
```

<sub>END_PYTHON_EXAMPLE</sub>

`Output begins: Pranshu, then Not graded, then each key/value.`  
Dictionary keys are unique; assigning an existing key replaces
its value. A missing key with square brackets raises KeyError;
.get() can use a default. Modern Python dictionaries preserve
insertion order, but use keys for lookups (not numeric positions).

### REAL AI DATA EXAMPLE


<sub>PYTHON_EXAMPLE</sub>

```python
examples = [
    {"text": "claim a prize", "label": "spam"},
    {"text": "meeting at noon", "label": "not_spam"},
    {"text": "limited offer", "label": "spam"}
]
for example in examples:
    print(example["label"], "->", example["text"])
```

<sub>END_PYTHON_EXAMPLE</sub>

Each dictionary is one record; the list stores the dataset.
This is a toy example and not enough data to train a reliable model.

**Useful iteration helpers:**  

<sub>PYTHON_EXAMPLE</sub>

```python
names = ["AI", "ML", "DL"]
for number, item in enumerate(names, start=1):
    print(number, item)
values = [10, 20, 30]
for name, value in zip(names, values):
    print(name, value)
```

<sub>END_PYTHON_EXAMPLE</sub>

enumerate provides an index and item; zip pairs items and stops
at the shortest iterable by default.

<!--
======================================================================
-->

<a name="section-14"></a>

## 14. COMPREHENSIONS AND DEBUGGING

<!--
======================================================================
-->

A comprehension is a compact way to construct a collection.
Start with a normal loop, then shorten if readability improves.


<sub>PYTHON_EXAMPLE</sub>

```python
squares = []
for n in range(1, 6):
    squares.append(n * n)
print(squares)
print([n * n for n in range(1, 6)])
print([n for n in range(1, 11) if n % 2 == 0])
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
[1, 4, 9, 16, 25]
[1, 4, 9, 16, 25]
[2, 4, 6, 8, 10]
```



<sub>PYTHON_EXAMPLE</sub>

```python
words = ["AI", "ML", "Python", "AI"]
print({word for word in words} == {"AI", "ML", "Python"})
lengths = {word: len(word) for word in words}
print(lengths)
```

<sub>END_PYTHON_EXAMPLE</sub>

Output:  

```text
True
{'AI': 2, 'ML': 2, 'Python': 6}
```

Repeated dictionary keys receive the final assigned value.

**Common beginner errors:**  
- SyntaxError: missing quote, colon or invalid grammar.
- IndentationError: inconsistent block indentation.
- NameError: variable not defined or wrong capitalization.
- TypeError: incompatible operation/types, e.g. "age: " + 20.
- ValueError: right kind of operation but invalid value,
  e.g. int("cat").
- IndexError: invalid list/string index.
- KeyError: dictionary key does not exist.
- ZeroDivisionError: attempt to divide by zero.

**Debugging method:**  
1. Read the last line of the traceback for the error type/message.
2. Find the indicated source line.
3. Inspect variable values using print(value, type(value)).
4. Reproduce using a minimal input.
5. Fix one issue at a time and rerun.
6. Check expected output and boundary cases.
Errors are feedback, not failure.

<!--
======================================================================
-->

<a name="section-15"></a>

## 15. PRACTICE LAB: 15 INDEPENDENT EXERCISES

<!--
======================================================================
-->

Create a folder exercises/ and one .py file per exercise. Each
should run independently. Try before opening section 17.

- E01. Print your name, learning goal and favorite technology.
- E02. Store a topic, day number, study hours and completion status;
     print each value along with its type.
- E03. Convert "120" to int and add 30. Convert 4.5 to str. Why is
     "120" + "30" not 150?
- E04. For a=17, b=5 print sum, difference, product, quotient,
     floor quotient, remainder and power.
- E05. Read a first name and last name, trim whitespace, print a
     greeting using an f-string. Try a name containing spaces.
- E06. Given "  Artificial Intelligence  ", strip whitespace, make
     lowercase, print length and first 10 characters of cleaned text.
- E07. Read an integer and classify it as positive, negative or zero.
- E08. Read an integer and print even or odd, including negative inputs.
- E09. Given a score (0-100), print the grade using ordered conditions:
     >=90 A, >=75 B, >=60 C, >=40 D, otherwise F. Reject values
     outside 0-100. Assume numeric input for today's assignment.
- E10. Print a multiplication table 1 through 10 for a given integer.
- E11. Sum 1 through 100 using a loop, not sum(); expected 5050.
- E12. Using [75, 80, 60, 90, 85], find average and highest score;
     add 88; print number of scores >= 75 using a loop.
- E13. Given ["AI", "ML", "AI", "DL", "ML"], remove duplicates and
     print the unique topics in alphabetical order.
- E14. Create a dictionary for a student with name and marks list;
     calculate the average, add an "average" key, print all entries.
- E15. Use comprehensions to build even squares between 1 and 20
     inclusive, and a dictionary mapping each of ["AI","ML","Python"]
     to its text length.

Optional stretch: write a loop to reverse text without slicing;
count occurrences of words using a dictionary; explain the
difference between a set and a list when detecting duplicates.

<!--
======================================================================
-->

<a name="section-16"></a>

## 16. MINI-PROJECT: RULE-BASED CHATBOT "AI BUDDY"

<!--
======================================================================
-->

Problem: Build a terminal assistant that responds to a limited
set of study-related messages, explains known topics, and supports
exit. This is a deterministic symbolic/rule-based demo, not a
trained ML model or a real generative AI assistant.

**Requirements:**  
- Show a greeting and available commands.
- Normalize input by stripping whitespace and converting to lowercase.
- Use a dictionary to store fixed responses.
- Use a while loop to receive messages until exit.
- Handle unknown/empty messages honestly.
- Provide a safe exit without calling external tools or APIs.
- Optional: count answered questions.

**Plan:**  
   START -> show greeting -> get input -> trim/lower
     -> if exit: END
     -> if empty: ask for text; repeat
     -> if known: print fixed response; repeat
     -> otherwise: acknowledge limit; repeat

**Save as rule_based_assistant.py:**  

<sub>PYTHON_INTERACTIVE</sub>

```python
responses = {
    "hello": "Hello! I am AI Buddy.",
    "what is ai": "AI is the field of building systems for intelligent tasks.",
    "what is ml": "ML uses data to fit models that make predictions.",
    "what is dl": "DL uses neural networks with multiple computational layers.",
    "what is python": "Python is a general-purpose programming language.",
    "help": "Try hello, what is ai, what is ml, what is dl, what is python, or exit."
}
answered = 0

print("AI Buddy: Welcome to your Day 1 study assistant!")
print("Type help for commands or exit to leave.")

while True:
    user_message = input("You: ").strip().lower()

    if user_message in {"exit", "quit", "bye"}:
        print(f"AI Buddy: Goodbye! I answered {answered} known messages.")
        break

    if not user_message:
        print("AI Buddy: Please type a message.")
        continue

    if user_message in responses:
        print("AI Buddy:", responses[user_message])
        answered += 1
    else:
        print("AI Buddy: I do not know that. Type help for supported questions.")
```

<sub>END_PYTHON_INTERACTIVE</sub>


**Run:**  
   `   python rule_based_assistant.py`  

**Sample interaction:**  

```text
AI Buddy: Welcome to your Day 1 study assistant!
Type help for commands or exit to leave.
You:   HELLO
AI Buddy: Hello! I am AI Buddy.
You: what is ml
AI Buddy: ML uses data to fit models that make predictions.
You: what is ai?
AI Buddy: I do not know that. Type help for supported questions.
You:
AI Buddy: Please type a message.
You: exit
AI Buddy: Goodbye! I answered 2 known messages.
```


**Line-by-line explanation:**  
responses maps exact normalized messages to fixed strings.
answered begins at zero, tracking recognized messages (including help).
while True keeps the loop active until a break.
input gets one line from the keyboard.
.strip() removes outer whitespace and .lower() normalizes case.
Membership checks if the command belongs to a collection.
if exit command is supplied, we print and break.
if the normalized message is empty, continue skips remaining checks.
For a known key, responses[user_message] retrieves the stored reply.
For unknown input, the else branch acknowledges a missing rule.

This version intentionally matches exact phrases. "what is ai?"
differs from "what is ai". Optional improvements:  
- Remove a trailing question mark with .rstrip("?").strip().
- Add "what is artificial intelligence" as an alias.
- Add a topic menu and test inputs.
These changes improve rules but do not train a model.
Day 2 will improve structure using functions and error handling.

**TEST CASES (try each in a single run):**  
Input "HELLO" -> greeting and +1 recognized count.
Input "   what is ai   " -> fixed AI definition and +1.
Input "" (press Enter) -> ask for message, no count change.
Input "random text" -> unknown branch, no count change.
Input "help" -> available commands and +1.
Input "quit" -> exits, final count should be 3.
Test restart: count returns to zero.

**Project acceptance:**  
- [ ] It runs locally without third-party packages.
- [ ] All six cases behave as expected.
- [ ] You can explain every line in your own words.
- [ ] You can add three new questions without copying extra code.
- [ ] You accurately describe this as a rule-based assistant.

<!--
======================================================================
-->

<a name="section-17"></a>

## 17. EXERCISE SOLUTIONS (READ ONLY AFTER ATTEMPTING)

<!--
======================================================================
-->

### E01


<sub>PYTHON_EXAMPLE</sub>

```python
print("Name: Pranshu")
print("Learning goal: Applied AI Engineering")
print("Favorite technology: Python")
```

<sub>END_PYTHON_EXAMPLE</sub>


### E02


<sub>PYTHON_EXAMPLE</sub>

```python
topic = "AI"
day = 1
hours = 8.0
completed = False
for value in [topic, day, hours, completed]:
    print(value, type(value))
```

<sub>END_PYTHON_EXAMPLE</sub>


### E03


<sub>PYTHON_EXAMPLE</sub>

```python
print(int("120") + 30)
print(str(4.5))
print("120" + "30")
```

<sub>END_PYTHON_EXAMPLE</sub>

150, 4.5 (as text), 12030. String + concatenates.

### E04


<sub>PYTHON_EXAMPLE</sub>

```python
a, b = 17, 5
print(a + b, a - b, a * b, a / b, a // b, a % b, a ** b)
```

<sub>END_PYTHON_EXAMPLE</sub>


```text
22 12 85 3.4 3 2 1419857
```


### E05


<sub>PYTHON_INTERACTIVE</sub>

```python
first = input("First name: ").strip()
last = input("Last name: ").strip()
print(f"Hello, {first} {last}!")
```

<sub>END_PYTHON_INTERACTIVE</sub>


### E06


<sub>PYTHON_EXAMPLE</sub>

```python
clean = "  Artificial Intelligence  ".strip()
print(clean.lower())
print(len(clean))
print(clean[:10])
```

<sub>END_PYTHON_EXAMPLE</sub>


```text
artificial intelligence
23
Artificial
```


### E07


<sub>PYTHON_INTERACTIVE</sub>

```python
n = int(input("Enter an integer: "))
if n > 0:
    print("Positive")
elif n < 0:
    print("Negative")
else:
    print("Zero")
```

<sub>END_PYTHON_INTERACTIVE</sub>


### E08


<sub>PYTHON_INTERACTIVE</sub>

```python
n = int(input("Enter an integer: "))
if n % 2 == 0:
    print("Even")
else:
    print("Odd")
```

<sub>END_PYTHON_INTERACTIVE</sub>

Test: 0 (Even), -3 (Odd), -4 (Even).

### E09


<sub>PYTHON_INTERACTIVE</sub>

```python
score = int(input("Score: "))
if score < 0 or score > 100:
    print("Invalid score")
elif score >= 90:
    print("A")
elif score >= 75:
    print("B")
elif score >= 60:
    print("C")
elif score >= 40:
    print("D")
else:
    print("F")
```

<sub>END_PYTHON_INTERACTIVE</sub>

Boundary tests: -1 invalid, 0 F, 40 D, 60 C, 75 B, 90 A, 101 invalid.

### E10


<sub>PYTHON_INTERACTIVE</sub>

```python
n = int(input("Number: "))
for i in range(1, 11):
    print(f"{n} x {i} = {n * i}")
```

<sub>END_PYTHON_INTERACTIVE</sub>


### E11


<sub>PYTHON_EXAMPLE</sub>

```python
total = 0
for i in range(1, 101):
    total += i
print(total)
```

<sub>END_PYTHON_EXAMPLE</sub>


```text
5050
```


### E12


<sub>PYTHON_EXAMPLE</sub>

```python
scores = [75, 80, 60, 90, 85]
print(sum(scores) / len(scores))
print(max(scores))
scores.append(88)
count = 0
for score in scores:
    if score >= 75:
        count += 1
print(count)
```

<sub>END_PYTHON_EXAMPLE</sub>

78.0, 90, 5 (count after adding 88).

### E13


<sub>PYTHON_EXAMPLE</sub>

```python
topics = ["AI", "ML", "AI", "DL", "ML"]
print(sorted(set(topics)))
```

<sub>END_PYTHON_EXAMPLE</sub>


```text
['AI', 'DL', 'ML']
```


### E14


<sub>PYTHON_EXAMPLE</sub>

```python
student = {"name": "Pranshu", "marks": [70, 80, 90]}
student["average"] = sum(student["marks"]) / len(student["marks"])
for key, value in student.items():
    print(key, ":", value)
```

<sub>END_PYTHON_EXAMPLE</sub>


```text
name : Pranshu
marks : [70, 80, 90]
average : 80.0
```


### E15


<sub>PYTHON_EXAMPLE</sub>

```python
print([n ** 2 for n in range(1, 21) if n % 2 == 0])
print({word: len(word) for word in ["AI", "ML", "Python"]})
```

<sub>END_PYTHON_EXAMPLE</sub>


```text
[4, 16, 36, 64, 100, 144, 196, 256, 324, 400]
```

{'AI': 2, 'ML': 2, 'Python': 6}

<!--
======================================================================
-->

<a name="section-18"></a>

## 18. INTERVIEW QUESTIONS AND FINAL SELF-ASSESSMENT

<!--
======================================================================
-->

#### 01. What is AI?

A field concerned with building systems for tasks associated with
intelligence, including reasoning, perception, learning and planning.

#### 02. What is the difference between AI and ML?

AI is broader. ML learns models from data. AI also includes search,
logic and other methods that do not require model training.

#### 03. Is data science a subset of AI?

Not simply. Data science overlaps with AI/ML and also includes
statistics, visualization and other non-AI analysis.

#### 04. What is deep learning?

Machine learning that uses neural networks with multiple layers.

#### 05. What is a label?

The target value associated with a supervised learning example.

#### 06. What is training vs inference?

Training estimates model parameters; inference uses a trained model
to produce an output for input data.

#### 07. What is generative AI?

AI models that can produce samples/content, e.g. text or images.

#### 08. Are all chatbots agents? Are all AI systems ML?

No to both. Agents use goal-directed decisions/tools; chatbots can
simply reply. Some AI systems use rules/search rather than ML.

#### 09. What are supervised and unsupervised learning?

Supervised fits target-labeled examples; unsupervised finds structure
without the target labels used in supervised learning.

#### 10. What is overfitting?

A model represents properties of the training data too specifically
and does poorly on new examples.

#### 11. Why is AI evaluation necessary?

Outputs may be wrong, biased or unsafe; evaluation measures task
performance and identifies failure modes.

#### 12. Is Python compiled or interpreted?

CPython generally compiles source into bytecode that is executed
by its interpreter; implementations differ.

#### 13. What does dynamically typed mean?

Types are properties of objects; names can refer to objects of
different types over time.

#### 14. Difference between = and ==?

= assigns a value to a name/target; == compares values for equality.

#### 15. List vs tuple?

A list is mutable; a tuple does not allow changing its elements.

#### 16. Set vs dictionary?

Set stores unique hashable items; dict maps unique hashable keys
to associated values.

#### 17. Difference between / and //?

True division and floor division; // rounds towards negative infinity.

#### 18. What is slicing?

Extract a sequence segment or subsequence with [start:stop:step].

#### 19. What is range(1, 5)?

An iterable range containing 1, 2, 3, 4, excluding 5.

#### 20. What is a list comprehension?

A compact expression for constructing a list by iteration and
optional filtering.

#### 21. What are break and continue?

Break exits the nearest loop; continue skips to its next iteration.

#### 22. What is a hallucination in generative AI?

Generated content that is unsupported or incorrect, despite perhaps
being plausible.

#### 23. Is our rule-based chatbot machine learning?

No. We wrote its response rules manually. No fitting or training
occurred.

#### 24. What is BFS?

Breadth-first search explores by levels and finds a fewest-edge
path in a reachable unweighted graph.

#### 25. What is responsible AI?

Designing, evaluating and operating AI with attention to safety,
fairness, accuracy, privacy, transparency and accountability.

### CLOSED-NOTES QUIZ (10 points each; answer before checking).

1. Give one example of a non-learning AI method.
2. Describe training and inference in one sentence each.
3. Is AGI an agreed, established capability classification for
   every chatbot? Explain.
4. What is the type of input()?
5. What does print(17 % 5) display?
6. What is the output of "Python"[1:4]?
7. Which collection removes duplicate elements?
8. What is the list [n * n for n in range(3)]?
9. Write an if statement to check an even integer.
10. Explain why AI Buddy cannot answer every question.

**Answer key:**  
1. Rule-based system, logical reasoning or graph search.
2. Training fits a model using data; inference uses it for an output.
3. No; definitions differ and general intelligence is not established
   simply by a chatbot's existence or fluency.
4. str. 5. 2. 6. yth. 7. set. 8. [0, 1, 4].
9. if n % 2 == 0: followed by an indented statement.
10. It matches a finite collection of explicitly programmed responses.

### Daily score /100 (self-assess honestly):

- Theory and vocabulary: 20
- Independent coding ability: 30
- Exercise and project completion: 20
- Debugging and explaining results: 15
- Notes and revision: 15
Aim for 80+ overall; repeat trouble spots before moving on.
The quiz is a separate knowledge check, not this weighted score.

<!--
======================================================================
-->

<a name="section-19"></a>

## 19. REVISION, GITHUB DELIVERABLES AND REFERENCES

<!--
======================================================================
-->

**Five-minute recap:**  
AI is a broad field, ML learns patterns, DL is a neural-network
subset of ML, and data science overlaps with these fields.
Learning can be supervised, unsupervised, self-supervised or
reinforcement-based. Generative AI produces samples, and agents use
bounded decision/tool workflows. Not every AI learns or is an agent.
Python source files are .py. Variables refer to objects.
Use input() for text, print() for output, and type() to inspect types.
= assignment, == equality, % remainder, ** power.
if/elif/else chooses; for/while repeats.
list (ordered mutable), tuple (ordered fixed), set (unique),
dict (key-value). Python indices begin at zero.
Strings are immutable; slicing stop is excluded.
Comprehensions construct collections compactly.
Test assumptions, protect private information and document limits.

**Suggested GitHub layout:**  

```text
AI-Engineering-Journey-2027/
  README.md
  .gitignore
  Day-01-AI-and-Python/
    Day-01-AI-and-Python-Complete-Notes.txt
    hello.py
    exercises/
      exercise_01.py ... exercise_15.py
    rule_based_assistant.py
    python_fundamentals.ipynb (optional)
```


**Create .gitignore at repository root (plain text named .gitignore):**  

```text
.venv/
__pycache__/
*.pyc
.env
.ipynb_checkpoints/
```

Do not commit credentials or private data. A GitHub repository is
not needed to run code offline. To create a local repository, from
the root use git init if not already a repository. Use git status
and inspect before staging. Add only the intended files, then
git commit -m "Complete Day 1 AI and Python fundamentals".
Git may require you to set your name and email locally before the
first commit. If you have an existing repository, avoid reinitializing
and add the files there. Create a GitHub repository and connect
using its instructions; push only after reviewing the content.
You can also add the .txt file using GitHub's web upload interface.
We are not creating or pushing any remote repository automatically.

### DAY 1 COMPLETION CHECKLIST

- [ ] Explain AI vs ML vs DL and data science without notes.
- [ ] Explain rules vs learning, classification vs generation.
- [ ] Explain limits, hallucinations, responsible use and agent basics.
- [ ] Run a Python file or notebook.
- [ ] Define and use variables/types, operators, input/output.
- [ ] Use conditions, for/while loops and collection operations.
- [ ] Complete 15 practice exercises independently.
- [ ] Build and test AI Buddy.
- [ ] Check answers and identify concepts to revise.
- [ ] Save notes + code in your repository.
- [ ] Tell your teacher your score and questions before Day 2.

### OPTIONAL EXTRA LEARNING (not required to complete today)

Official Python tutorial: https://docs.python.org/3/tutorial/  
Python data structures:  
https://docs.python.org/3/tutorial/datastructures.html  
Python control flow:  
https://docs.python.org/3/tutorial/controlflow.html  
VS Code Python tutorial:  
https://code.visualstudio.com/docs/python/python-tutorial  
Google ML Crash Course:  
https://developers.google.com/machine-learning/crash-course/  
Jupyter: https://jupyter.org/  
GitHub Git basics:  
https://docs.github.com/en/get-started/learning-to-code/getting-started-with-git  
Use ML Crash Course as a preview only; the mathematics and ML  
labs are scheduled for later days. Online resources require internet.

### NEXT DAY

Day 2: Functions, packages, error handling, files, OOP, testing and
other advanced Python foundations. Before beginning we will review
types, conditionals, loops, collections and Day 1's assistant.

<!--
======================================================================
-->
## END OF DAY 01

<!--
======================================================================
-->
