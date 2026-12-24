# Project AI 2027 — Day 01: Introduction to AI and Python Foundations

**Planned lesson:** Friday, 1 January 2027  
**Level:** Absolute beginner → independent beginner programmer  
**Goal:** Understand the AI landscape and write small Python programs using fundamental language features.  
**Estimated time:** 8 productive hours, with regular breaks. Take longer where necessary.  
**Companion:** `python_fundamentals.ipynb` — runnable examples, 15 exercises, solutions and a mini-project.

> **How to study:** Read a small section, explain it aloud in your own words, type the example yourself, predict its output, run it, change one detail and observe what happens. Do not just copy code. Use these notes as your permanent GitHub reference. No prior AI knowledge is assumed.

## Contents

- [0. Prerequisites and environment setup](#0-prerequisites-and-environment-setup)
- [1. What is Artificial Intelligence?](#1-what-is-artificial-intelligence)
- [2. History and evolution of AI](#2-history-and-evolution-of-ai)
- [3. ANI, AGI and ASI](#3-ani-agi-and-asi)
- [4. Symbolic AI vs learning-based AI](#4-symbolic-ai-vs-learning-based-ai)
- [5. AI vs ML vs DL vs Data Science](#5-ai-vs-ml-vs-dl-vs-data-science)
- [6. Generative AI vs discriminative AI](#6-generative-ai-vs-discriminative-ai)
- [7. Agentic AI](#7-agentic-ai)
- [8. Search algorithms and knowledge representation](#8-search-algorithms-and-knowledge-representation)
- [9. Applications across industries](#9-applications-across-industries)
- [10. AI development lifecycle](#10-ai-development-lifecycle)
- [11. Limitations, ethics and responsible AI](#11-limitations-ethics-and-responsible-ai)
- [12. Python architecture and interpretation](#12-python-architecture-and-interpretation)
- [13. Variables and data types](#13-variables-and-data-types)
- [14. Operators and expressions](#14-operators-and-expressions)
- [15. Input and output](#15-input-and-output)
- [16. Conditionals](#16-conditionals)
- [17. Loops](#17-loops)
- [18. Lists, tuples, sets and dictionaries](#18-lists-tuples-sets-and-dictionaries)
- [19. Strings and slicing](#19-strings-and-slicing)
- [20. Comprehensions](#20-comprehensions)
- [21. Fifteen programming exercises](#21-fifteen-programming-exercises)
- [22. Mini-project: rule-based conversational assistant](#22-mini-project-rule-based-conversational-assistant)
- [23. Git and GitHub learning repository](#23-git-and-github-learning-repository)
- [24. Exercise solutions](#24-exercise-solutions)
- [25. Troubleshooting, revision and assessment](#25-troubleshooting-revision-and-assessment)
- [26. References](#26-references)

### Learning schedule

| Session | Time | Outcome |
|---|---:|---|
| Setup and knowledge prerequisites | 45 min | Run your first Python cell |
| AI concepts and history | 1 h 45 min | Explain AI and its categories |
| Search, applications, lifecycle and ethics | 45 min | Understand AI as a system |
| Python basics and control flow | 1 h 45 min | Write programs using values, conditions and loops |
| Collections, strings and comprehensions | 1 h 15 min | Organize and transform data |
| 15 exercises | 1 h | Practice independently |
| Chatbot, GitHub and assessment | 45 min | Save a runnable mini-project and notes |
| **Total** | **8 h** | **Complete Day 1** |

This is a pacing target, not a deadline. The exercises and project may require additional practice time.

---

## 0. Prerequisites and environment setup

### 0.1 Software prerequisites

| Tool | Why we need it | Offline or online | Required today? |
|---|---|---|---|
| Python 3.12 (or another supported Python 3 version) | Executes Python code | Offline after installation | Yes, for local work |
| VS Code | Write and save code and notes | Offline | Recommended |
| Microsoft Python extension | Select interpreter, run/debug Python | Offline after installation | Recommended |
| Microsoft Jupyter extension | Open and execute `.ipynb` in VS Code | Offline after installation | Recommended |
| Pylance | Editor suggestions and static analysis | Offline after installation | Optional |
| JupyterLab and ipykernel | Notebook interface and Python kernel | Offline after package installation | Yes for local notebook option |
| Git | Local version control | Offline | Yes for command-line repository workflow |
| GitHub account | Store and share learning repository | Online | Yes for uploading |
| Google Colab | Browser-based notebook alternative | Online | Optional |
| Web browser | Documentation and GitHub | Online | Yes for online tasks |

No GPU, CUDA, Docker, API key, paid subscription, NumPy, Pandas or machine learning framework is required for Day 1. All code uses built-in Python features. You can complete the coding lessons in Colab if your laptop cannot run the local environment.

Official downloads:
- Python: <https://www.python.org/downloads/>
- VS Code: <https://code.visualstudio.com/download>
- Git: <https://git-scm.com/downloads>
- Jupyter: <https://jupyter.org/install>
- Google Colab: <https://colab.research.google.com/>
- GitHub: <https://github.com/>

### 0.2 Tiny dictionary of words you need before installing anything

| Word | Baby-level meaning |
|---|---|
| Hardware | Physical computer parts: CPU, RAM, storage, keyboard |
| Software | Instructions or programs running on hardware |
| Operating system | Software that manages your computer, e.g. Windows, macOS or Linux |
| CPU | Processor that executes instructions |
| RAM | Temporary working memory |
| Storage | Long-term place for files |
| File | A named piece of stored information |
| Folder | A container for files and other folders |
| Path | Address of a file/folder |
| Terminal | Window where you type commands |
| Command | An instruction given to the terminal |
| Programming language | A formal way to express instructions |
| Editor | Tool to write source code |
| Interpreter | Program that executes code according to a language's rules |
| Package | Reusable code distributed for installation |
| pip | Python package installer |
| Virtual environment | Isolated project-specific Python/package environment |
| Notebook | Document combining explanations, code cells and outputs |
| Kernel | Running process that executes notebook code |
| Extension | Add-on that extends an editor's abilities |
| PATH | Operating-system list of locations to search for executable commands |
| Repository | Project folder managed by version control |

### 0.3 Local setup (Windows and macOS/Linux)

1. Install Python from its official website. On traditional Windows installers, enable the PATH option if offered. If Python is already available, check its version first.
2. Install VS Code. Open Extensions and install **Python** and **Jupyter** by Microsoft.
3. Install Git. Open a new terminal after installing.
4. Check Python and Git. These commands belong in a terminal, not a Python code cell.

```bash
python --version
git --version
```

If `python` is not recognized, try `py --version` on Windows or `python3 --version` on macOS/Linux. Use that working command wherever the initial `python` command is shown.

Create your learning folder:

```bash
mkdir AI-Engineering-Journey-2027
cd AI-Engineering-Journey-2027
python -m venv .venv
```

- `mkdir`: make a directory.
- `cd`: change directory.
- `python -m venv .venv`: run Python's virtual environment module and put the environment in a folder called `.venv`.
- The project folder is different from the virtual environment folder; put your notes and notebooks in the project, not inside `.venv`.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install notebook tools inside the active environment:

```bash
python -m pip install --upgrade pip
python -m pip install jupyterlab ipykernel
python -m pip --version
python -m jupyterlab
```

The last command launches JupyterLab. Alternatively, open your project folder in VS Code, open the supplied notebook and choose the `.venv` Python kernel. If PowerShell blocks activation, do not disable security globally: use the environment interpreter directly, for example `.\.venv\Scripts\python.exe -m pip install jupyterlab ipykernel` and select that interpreter in your editor. On macOS/Linux the corresponding path is `.venv/bin/python`.

### 0.4 Online setup (alternative)

1. Sign in to Colab.
2. Upload the supplied `.ipynb` file using the notebook-opening interface.
3. Connect to a Python runtime. CPU is sufficient.
4. Execute one cell at a time using Shift+Enter.
5. Save an editable copy and download your own completed notebook at the end.

Cloud runtimes can reset; save files back to your laptop or account. A hosted notebook executes in a remote environment, not directly on your laptop.

### 0.5 First successful program

```python
print("Hello, AI world!")
print(2 + 3)
```

Expected output:

```text
Hello, AI world!
5
```

- `print` is a built-in function that displays values.
- Parentheses enclose its arguments.
- Quotation marks identify text (a string).
- `2 + 3` is evaluated before its result is displayed.

In a notebook, create a code cell, type the example and press Shift+Enter. A Markdown cell contains formatted notes, not executable Python. Notebook values survive across cells until the kernel restarts; always restart and run from the top before submitting completed work.

### 0.6 Knowledge prerequisites — no prior AI or coding knowledge

You should be comfortable reading English instructions, performing basic addition/subtraction/multiplication/division, and understanding simple comparisons. Here are the key ideas even if you have never programmed:

- **Data:** recorded information, e.g. marks `80, 70, 90` or a message.
- **Information:** data interpreted in context, e.g. average marks = 80.
- **Algorithm:** finite, well-defined steps that solve a problem. A recipe is an analogy.
- **Program:** instructions written in a language a computer can execute.
- **Input → processing → output:** receive marks, compute average, display result.
- **Logic:** true/false statements and rules such as "if marks are at least 40, pass."
- **Model:** a representation used for predictions, decisions or other tasks. In ML it acquires parameters or structure from data.
- **Training:** learning a model from examples or other feedback.
- **Inference:** applying a learned model to an input.
- **Syntax:** grammatical rules for code.
- **Bug:** a mistake causing unexpected behavior; debugging means finding and correcting it.
- **Index:** a position in a sequence; Python starts counting from zero.

Basic maths:

```text
Average = sum of values / number of values
Example: (80 + 70 + 90) / 3 = 80
Comparison: 80 >= 40 is true
Remainder: 7 divided by 2 leaves 1
```

No calculus, linear algebra or statistics beyond simple intuition is needed today.

---

# PART A — ARTIFICIAL INTELLIGENCE

## 1. What is Artificial Intelligence?

### 1.1 Baby explanation

Imagine two robots. Robot A has instructions: turn on a light when a switch is pressed. Robot B looks at unfamiliar photos and identifies whether a cat appears. Robot A follows a fixed control rule. Robot B performs a task involving perception and recognition using a learned model. AI studies and builds computational systems that perform tasks associated with intelligence: recognizing patterns, reasoning, planning, learning, understanding language and making decisions.

Not every automatic program is AI. A calculator or fixed alarm works automatically but is usually not considered AI just because it performs calculations. The boundary is not perfectly sharp: some rule-based systems count as AI because they represent knowledge and reason about it.

### 1.2 Vocabulary with an example

| Term | Meaning | Example in spam detection |
|---|---|---|
| Task | What the system should do | Detect unwanted messages |
| Input | Information supplied | A new email |
| Feature | Measurable property of input | Whether a suspicious link occurs |
| Label | Target answer in supervised learning | Spam or not spam |
| Model | Mechanism that maps input to useful output | Trained spam classifier |
| Prediction | Model's output | Spam |
| Dataset | Collection of examples | Thousands of labeled emails |
| Parameter | A value controlling model behavior, often learned | Weight attached to a feature |
| Training | Fit model using examples or feedback | Learn from labeled emails |
| Inference | Use the model after training | Classify an unseen email |
| Evaluation | Measure behavior against criteria | Test on unseen emails |
| Deployment | Make system available to users | Integrate it into email application |

### 1.3 Traditional programming vs learning

```text
Traditional programming:
Input + hand-written rules -> output

Supervised ML training:
Training inputs + correct labels + learning algorithm -> fitted model

ML inference:
New input + fitted model -> prediction
```

Example: a manually written rule marks messages containing a suspicious phrase. A learned classifier instead uses examples to estimate patterns associated with spam. A modern production application can combine a model with hand-written safety checks.

**Check yourself:** Does AI have to be conscious? No. Does every AI system learn from data? No; symbolic AI is an important counterexample.

## 2. History and evolution of AI

### 2.1 How to understand history

AI did not appear suddenly with ChatGPT. It developed through mathematics, logic, computing, perception, statistics, neural networks, search and language research. Different approaches grew in parallel and are still combined today.

| Period | Milestone | Why it matters |
|---|---|---|
| 1940s | Formal models of artificial neurons | Early mathematical bridge between computation and neuron-like units |
| 1950 | Alan Turing published *Computing Machinery and Intelligence* and discussed an imitation-game approach | Helped frame questions about machine intelligence and observable behavior |
| 1955–1956 | Dartmouth proposal and summer AI research workshop, led by John McCarthy with collaborators | Established AI as a named research field |
| Late 1950s | Perceptron and early learning systems | Demonstrated that some decision rules could be learned from examples |
| 1960s | Symbolic problem-solving, search, early language systems including ELIZA | Computers could manipulate symbols and produce conversational-looking responses |
| 1970s–1980s | Knowledge-based and expert systems | Encoded specialist knowledge as rules for bounded tasks |
| 1970s and late 1980s onward | Periods commonly called AI winters | Funding and optimism declined when promises exceeded practical capabilities |
| 1980s | Renewed interest in neural networks and backpropagation | Enabled multi-layer networks to adjust internal parameters |
| 1990s | Statistical learning became increasingly prominent; IBM Deep Blue defeated Garry Kasparov in a match in 1997 | Data-driven methods and efficient search demonstrated strong narrow-task performance |
| 2000s | More digitized data, improved algorithms, hardware and internet-scale infrastructure | Made learning systems more practical across industries |
| 2012 | AlexNet's ImageNet result | Demonstrated the power of deep convolutional networks and GPU-based learning for vision |
| 2016 | AlphaGo defeated Lee Sedol in a Go match | Combined neural learning and search for a difficult strategy game |
| 2017 | Transformer architecture introduced in *Attention Is All You Need* | Attention-based sequence processing became foundational to many language and multimodal models |
| 2018–2021 | Large pretrained language models and transfer learning expanded | One pretrained model could be adapted to numerous language tasks |
| 2022 | Public rollout of ChatGPT; wider access to image generation | Generative AI became more accessible to everyday users |
| 2020s | Multimodal models, tool calling, retrieval, AI agents, evaluation and responsible deployment | AI increasingly became part of software systems, not merely standalone predictors |

**AI winter analogy:** A company promises a robot that can solve every problem, but its robot handles only a few examples. If results remain poor, investment and interest fall. AI winters involved wider historical factors; this analogy captures the gap between expectations and delivered results.

Technology evolved through rules, statistical learning, deep neural networks, foundation models and tool-integrated systems. None completely replaced all earlier approaches.

**Important:** Turing's imitation game is not proof of consciousness or general intelligence. Passing a conversational test is not sufficient evidence that a model can perform all human tasks. Deep Blue and AlphaGo were impressive but specialized.

History references: Dartmouth, IBM, Transformer paper, original ChatGPT announcement and further readings in Section 26.

## 3. ANI, AGI and ASI

These categories describe **breadth and level of capability**, not a particular implementation.

### 3.1 Artificial Narrow Intelligence (ANI)

A system designed or trained for a bounded domain or set of tasks. A chess system may play superb chess without knowing how to repair a car. Examples: recommender systems, spam classifiers, speech recognition and specialist vision systems. Modern foundation models can perform a broad range of tasks but still have important reliability and generalization limits; breadth alone does not establish AGI.

### 3.2 Artificial General Intelligence (AGI)

A debated research idea involving broadly transferable, adaptable intellectual capability across many domains. Researchers disagree about the exact definition, tests and required autonomy. Human-like conversation alone does not establish AGI. Do not assume that the term identifies a universally agreed, already verified technology.

### 3.3 Artificial Superintelligence (ASI)

A hypothetical level of capability exceeding human performance across a very broad range of important intellectual tasks, not merely outperforming humans at one game or benchmark. It is speculative.

| Dimension | ANI | AGI | ASI |
|---|---|---|---|
| Scope | Bounded/specialized | Broad, adaptable | Hypothetically beyond human ability across domains |
| Transfer to new tasks | Limited or varying | Broad transfer is central | Hypothetically extremely broad |
| Example | Dedicated spam classifier | Proposed general-purpose reasoning system | Hypothetical superintelligent system |
| Status of term | Established category | Definition and measurement debated | Speculative |

**Misconception:** ANI does not mean weak performance. A narrow system can exceed humans at a specific task without being generally intelligent.

## 4. Symbolic AI vs learning-based AI

### 4.1 Symbolic AI (rules and knowledge)

Imagine a teacher makes a rule: if attendance is at least 75% AND marks are at least 40, qualify. Rather than learn from examples, the program uses explicitly represented knowledge.

```python
attendance = 80
marks = 65

if attendance >= 75 and marks >= 40:
    print("Eligible under the example rule")
else:
    print("Not eligible under the example rule")
```

This is a simple rule automation example. Larger symbolic systems may use logic, facts, knowledge graphs, planning or inference engines.

- **Strengths:** explicit rules, predictable behavior, reviewability, small data requirements in some tasks.
- **Weaknesses:** brittle on ambiguous/unexpected inputs, labor-intensive rule writing, scaling conflicts.
- **Best fit:** well-defined policies, constraints, workflows and specialist reasoning.

### 4.2 Learning-based AI (patterns from data)

Imagine showing a child many labeled examples of fruit. They learn useful patterns instead of being given every possible rule. A machine learning algorithm fits a model to data using a mathematical objective. It is not the same as human understanding.

```text
Training examples -> learning algorithm -> learned model
Unseen example -> learned model -> output
```

- **Strengths:** can learn complex patterns not easily specified manually; useful for text, images and audio.
- **Weaknesses:** may require representative data and compute; can fail on unfamiliar data; learned behavior can be difficult to explain.
- **Best fit:** pattern recognition, prediction and generation.

### 4.3 Hybrid and neuro-symbolic approaches

A document assistant might use a learned language model to understand a question, a knowledge graph to identify known relationships, and programmed rules to prevent unauthorized access. This is why AI engineering includes normal software engineering and controls as well as models.

| Comparison | Symbolic AI | Learning-based AI |
|---|---|---|
| Primary source of behavior | Explicit facts and rules | Learned patterns |
| Updates | Change rules/knowledge | Retrain, adapt or update model/data |
| Explanation | Often traceable rules | Varies by model |
| Common risk | Brittle rule coverage | Generalization, bias and unreliable predictions |

The Day 1 assistant is rule-based, not an LLM and not a learning model.

## 5. AI vs ML vs DL vs Data Science

### 5.1 Artificial Intelligence (AI)

Umbrella field concerned with intelligent computational behavior, including search, planning, symbolic reasoning and learning.

### 5.2 Machine Learning (ML)

A subfield of AI in which algorithms use data or experience to improve performance on a task. Examples: predict house prices or classify messages.

Three introductory paradigms:

- **Supervised learning:** examples include target labels; classify spam or predict numeric prices.
- **Unsupervised learning:** find structure in largely unlabeled data, e.g. cluster similar documents.
- **Reinforcement learning:** an agent chooses actions, receives feedback expressed as rewards, and learns a policy to improve cumulative reward.
- **Self-supervised learning:** construct training signals from the data itself, such as predicting missing or next tokens. This is important for modern language models.

Tasks include classification (category), regression (numeric value), clustering (grouping) and generation (new content). These task types are not identical to training paradigms.

### 5.3 Deep Learning (DL)

A family of ML methods using neural networks with multiple layers of learned transformations. Layers can progressively represent useful signals. A deep vision model may learn features related to edges, shapes and object categories, though real representations are not always simple or human-interpretable.

```text
Artificial Intelligence
|-- Symbolic reasoning, search, planning, etc.
|-- Machine Learning
    |-- Non-deep ML (e.g., decision trees)
    |-- Deep Learning (deep neural networks)
```

### 5.4 Data Science (DS)

The interdisciplinary practice of extracting insight and value from data using statistics, computing, domain knowledge and communication. It can include collecting, cleaning, analyzing and visualizing data without any AI model. It overlaps with ML and AI but is not completely inside either.

```text
Data Science: analysis, statistics, visualization, experiments
                 \ overlaps with /
AI: reasoning, learning, perception, planning and generation
```

| Field | Core question | Example |
|---|---|---|
| AI | How can a computer perform intelligent tasks? | Route planner |
| ML | What patterns can be learned from data? | Predict customer churn |
| DL | What can multi-layer networks learn? | Image recognition |
| DS | What insights can data provide? | Analyze sales trends |
| Software engineering | How can we build reliable software? | Develop and deploy an API |

**AI engineer's role:** connect models, data, evaluation, APIs and interfaces into useful, reliable software.

## 6. Generative AI vs discriminative AI

### 6.1 Baby explanation

Give two students drawings. One sorts them into "cat" and "dog". The other learns patterns in drawings and produces a new drawing. The former is an analogy for discriminative behavior; the latter for generation.

### 6.2 Technical distinction

A **discriminative model** typically models the relationship between input and target (such as P(label | input)) or learns a decision boundary. It may output a class, probability estimate or numeric prediction. Examples include logistic regression and many classifiers.

A **generative model** models how data or combinations of variables are distributed, allowing new samples or conditional outputs to be produced. Modern examples include language models generating text, diffusion models generating images and models that generate other media. Some classical generative models, such as Naive Bayes, are used for classification rather than content generation.

| Aspect | Generative example | Discriminative example |
|---|---|---|
| Input | "Summarize this paragraph" | Email text |
| Output | Generated summary | Spam/not spam |
| Goal | Generate or model the distribution of data | Distinguish or predict targets |
| Example | Autoregressive language model | Logistic regression classifier |

The labels are not mutually exclusive descriptions of a system's uses. A generative language model can be prompted to classify; a product may use both kinds of model.

### 6.3 LLM vocabulary preview

- **Token:** unit of text processed by a model; may be a word, a fragment or punctuation.
- **Large Language Model (LLM):** a large learned language model, often Transformer-based.
- **Prompt:** supplied instructions/context.
- **Context window:** amount of input and generated sequence a model can process in a call, subject to implementation limits.
- **Hallucination:** plausible but unsupported or incorrect generated content.
- **Multimodal:** processes or produces more than one data modality, such as text and images.
- **Embedding:** numeric vector representing data for tasks like similarity search. We study it later.

An LLM often predicts a probability distribution over possible next tokens and selects one according to its decoding procedure. It is not automatically a factual database. We will implement LLM experiments later in the bootcamp.

## 7. Agentic AI

### 7.1 From chatbot to agent

A chatbot may answer “How should I prepare for AI?” A tool-enabled study agent can retrieve an approved syllabus, identify missing subjects and prepare a draft schedule for your review. **Agentic AI** refers to systems that can pursue a goal via a sequence of decisions and actions, often using models, tools, state and feedback. Autonomy comes in degrees.

```text
User goal
   |
   v
Observe current state -> select next step -> use approved tool
         ^                                      |
         |                                      v
         +-------- assess result / update state -+
                         |
                   stop or ask human
```

### 7.2 Core components

| Component | Meaning | Example |
|---|---|---|
| Goal | Desired result | Prepare revision plan |
| State | Current task information | Completed topics |
| Model/controller | Decides or selects steps | Classifies request |
| Plan | Ordered proposed actions | Read notes, identify gaps, draft plan |
| Tools | Functions or services the system can invoke | Approved document search |
| Memory | Retained relevant context | Prior study progress |
| Observation | Result of action | Retrieved topic list |
| Verification | Checks if action/output satisfies constraints | Does plan include every topic? |
| Human approval | User authorizes consequential action | Approve publishing a repository |

### 7.3 Workflow vs agent

A deterministic workflow executes predetermined steps with explicit branches. An agent may choose steps dynamically in response to observations. An LLM call alone does not automatically make it an agent. Reinforcement-learning agents and LLM-based tool agents share the notion of acting in an environment, but their control/learning methods can differ.

**Safety:** Use restricted tools, validate arguments, limit iterations/cost, separate trusted instructions from untrusted documents, and ask for human approval before consequential external changes. Agents can repeat mistakes, hallucinate, misuse tools or get stuck.

**Preview:** In Phase 4 we will build bounded, tool-using workflows, use stateful orchestration and study MCP. You do not need frameworks today.

## 8. Search algorithms and knowledge representation

### 8.1 Search — finding a path through possibilities

Imagine finding your classroom in a building. You can look room by room, follow promising directions or use a map. AI search explores a space of possible states to find a goal. Examples: routes, puzzle solving, chess planning.

| Term | Meaning |
|---|---|
| State | One configuration of the problem |
| Initial state | Starting configuration |
| Goal state | A state satisfying the goal condition |
| Action | A possible change or movement |
| Transition | Result of applying an action to a state |
| State space | All reachable possibilities |
| Path | Sequence of connected states/actions |
| Path cost | Total cost of a path |
| Frontier | Discovered candidates not yet expanded |
| Visited set | States already discovered, used to avoid repeats |
| Heuristic | Estimate guiding search, often estimated remaining cost |

Consider an unweighted graph (nodes joined by edges):

```text
       A
      / \
     B   C
    / \   \
   D   E   F (goal)
```

Starting at A, explore possibilities in a fixed alphabetical left-to-right order.

- **Breadth-First Search (BFS):** explores by increasing distance in number of edges. A, B, C, D, E, F. Uses a FIFO queue (first in, first out). With equal edge costs, finds a shortest path when one exists.
- **Depth-First Search (DFS):** explores a branch deeply before backtracking. A, B, D, E, C, F. Uses a stack or recursion. Does not generally guarantee a shortest path; infinite paths/cycles need care.
- **Uniform-Cost Search (UCS):** expands the candidate with lowest cumulative path cost g(n). With suitable nonnegative cost conditions and correct handling of repeated states, can find a minimum-cost path.
- **Greedy Best-First Search:** expands according to estimated distance h(n) to the goal. Can be fast, but does not guarantee shortest paths.
- **A\* search:** prioritizes f(n) = g(n) + h(n). Under appropriate assumptions (e.g., nonnegative costs and an admissible/consistent heuristic with suitable graph-search implementation), can find an optimal path.
- **Minimax:** evaluates alternating choices in adversarial games by considering the best response of an opponent, often with a depth limit and position-scoring heuristic. Alpha-beta pruning can reduce unnecessary exploration while preserving the minimax result for the same search tree.

A queue resembles people waiting at a counter, while a stack resembles plates: the most recently placed plate is removed first.

### 8.2 Optional practical preview — BFS with Python collections

The following example is a look ahead. The Python syntax will become clear in Sections 16–20. We use a small list as a teaching queue; a real large queue would generally use `collections.deque`.

```python
graph = {
    "A": ["B", "C"],
    "B": ["D", "E"],
    "C": ["F"],
    "D": [],
    "E": [],
    "F": []
}

frontier = ["A"]
visited = {"A"}
order = []

while frontier:
    node = frontier.pop(0)
    order.append(node)
    for neighbor in graph[node]:
        if neighbor not in visited:
            visited.add(neighbor)
            frontier.append(neighbor)

print(order)
```

Output: `['A', 'B', 'C', 'D', 'E', 'F']`.

- The dictionary describes neighbors (outgoing edges).
- The list `frontier` starts with A.
- The set `visited` records discovered nodes.
- Removing index 0 makes the list behave as a FIFO queue.
- The outer loop continues while candidates remain.
- The inner loop adds undiscovered neighbors.
- The example prints traversal order; it does **not** reconstruct a path. To reconstruct a path, retain parent links when discovering nodes.

### 8.3 Knowledge representation (KR)

A computer needs a way to store facts, relationships and rules so it can use them. Knowledge representation designs such structures.

| Representation | Example | Explanation |
|---|---|---|
| Propositional logic | Rain is true; Rain implies WetRoad | Statements and logical connections |
| Predicate logic | Student(Pranshu) and Studies(Pranshu, AI) | Objects, relations and quantified statements |
| Production rules | IF account is authorized THEN allow access | Condition and action/conclusion |
| Semantic network | Cat → is-a → Animal | Nodes and labeled relationships |
| Knowledge graph | (Python, used_for, AI) | Structured entities and relationships |
| Frames | Student with slots for name, course, year | Structured description of an entity |
| Ontology | Definitions of concepts and allowed relationships | Shared vocabulary and semantics |

Example:

```text
Fact 1: Buddy is a dog.
Rule: Every dog is an animal.
Inference: Buddy is an animal.
```

Simple rule-based data representation:

```python
facts = {"Buddy": "dog", "Milo": "cat"}
animal_types = {"dog", "cat", "bird"}

if facts["Buddy"] in animal_types:
    print("Buddy is an animal")
```

Output: `Buddy is an animal`.

**Search vs KR:** KR describes what the system knows and how it is structured. Search explores available possibilities. Reasoning applies rules or other inference mechanisms to derive conclusions. All three can work together.

## 9. Applications across industries

| Industry | Example AI task | Possible technique | Value | Important limitation/control |
|---|---|---|---|---|
| Healthcare | Flag images for clinician review | Deep image classifier | Assist screening | Clinical validation and human oversight |
| Education | Provide practice questions | Generative model | Personalized practice | Verify facts and avoid collecting unnecessary student data |
| Finance | Flag unusual transactions | Anomaly detection/classification | Support fraud review | False positives, fairness and privacy |
| Manufacturing | Detect defective products | Computer vision | Consistent inspection | Validate under different lighting/dust conditions |
| Retail | Recommend relevant products | Recommendation model | Improve discovery | Respect consent; avoid unfair targeting |
| Agriculture | Identify possible crop disease | Vision classifier | Support crop monitoring | Local environment and expert confirmation |
| Transport | Suggest efficient routes | Search/optimization | Reduce travel cost | Validate map and live conditions |
| Cybersecurity | Flag suspicious traffic patterns | ML classification | Support analysts | Monitor false alerts; keep human review |
| Software engineering | Explain code and draft tests | LLM | Faster development | Review code, licenses, security and correctness |
| Research | Retrieve and summarize articles | RAG / language model | Faster literature review | Check primary sources and citations |
| Customer support | Categorize and answer common requests | Classifier, RAG or chatbot | Faster support | Escalate uncertain and sensitive cases |
| Accessibility | Generate captions or transcriptions | Speech recognition | Make content accessible | Language/accent coverage and privacy |

A single application may use several techniques. For example, a support system might classify a ticket, retrieve policy documents, generate a draft and route it to a human for approval.

## 10. AI development lifecycle

### 10.1 Start with a problem, not a model

Example: a college wants to help students find answers from approved course notes. First decide if ordinary search is sufficient. An AI system is justified only if it adds measurable value.

| Stage | Questions and actions | Example deliverable |
|---|---|---|
| 1. Problem definition | Who needs it? What should it do? What should it not do? | Student knowledge assistant specification |
| 2. Success and risk criteria | How will you measure quality, cost, latency and harm? | Answer correctness, citations, abstention tests |
| 3. Data acquisition | Are data relevant, authorized and representative? | Approved course documents |
| 4. Data preparation | Clean, deduplicate, label if necessary, preserve provenance | Validated document dataset |
| 5. Splitting and baselines | Separate evaluation examples; compare simple approaches | Keyword search baseline |
| 6. Development / model selection | Choose rules, learned model, API or hybrid; train only if needed | Working prototype |
| 7. Evaluation | Test on unseen and difficult cases, compare baseline | Test report and error analysis |
| 8. Integration | Connect UI, APIs, data and security controls | Application with permission checks |
| 9. Deployment | Make version available with controlled rollout | Local/server deployment |
| 10. Monitoring | Track errors, cost, latency, drift and feedback | Logs and quality indicators |
| 11. Iteration/retirement | Fix failures, update versions, rollback or discontinue unsafe systems | Re-evaluation and release history |

```text
Problem -> data -> baseline -> build -> evaluate -> deploy -> monitor
  ^                                                        |
  +---------------- improvements and feedback -------------+
```

**Data splits:** training fits a model, validation guides selection and tuning, and a held-out test estimates performance on previously unseen examples. Repeatedly tuning based on the test set biases evaluation. Later we will learn cross-validation and leakage prevention.

**Generative systems:** not every project trains its own model. When using an existing LLM, development may involve prompting, retrieval, tool integration and evaluation rather than weight updates. The lifecycle still applies.

**Success example:** A document assistant should cite actual passages, respond appropriately when evidence is absent and restrict documents according to the user's access. Fluent language alone is not a success metric.

## 11. Limitations, ethics and responsible AI

### 11.1 Limitations

| Limitation | Beginner explanation | Mitigation |
|---|---|---|
| Hallucinations | A model can sound confident while being wrong | Verify with trusted evidence, citations, abstention |
| Bias | Performance can vary across groups or contexts | Representative data, subgroup evaluation, review |
| Overfitting | Memorizes training patterns and fails on unfamiliar data | Validation, regularization, careful data splits |
| Data drift | Real-world input patterns change over time | Monitor and re-evaluate |
| Distribution shift | New inputs differ from training conditions | Stress tests, fallback and uncertainty handling |
| Privacy risk | Personal information may be collected, logged or exposed | Data minimization, access controls, retention/deletion policies |
| Security risk | Malicious inputs or untrusted content can influence systems | Input validation, permissions, prompt injection defenses |
| Cost and latency | Models may be expensive or slow | Appropriate model size, caching, budgets |
| Explainability | Reason for prediction may be difficult to understand | Document limitations, use suitable explanations and interpretable baselines |
| Lack of common-sense reliability | May produce unexpected results in edge cases | Bounded scope and supervision |
| Environmental impact | Training and inference consume resources | Match model size to need; measure resources |

### 11.2 Responsible AI principles

- **Validity and reliability:** demonstrate the system works for intended conditions.
- **Safety:** anticipate foreseeable harms, fail safely and use appropriate oversight.
- **Security and resilience:** restrict access and recover from failures.
- **Fairness:** assess harmful bias and differences in performance.
- **Privacy:** collect only necessary data and protect sensitive information.
- **Transparency and accountability:** communicate purpose, limits and responsibility.
- **Explainability:** give users useful explanations suited to the decision.
- **Human oversight:** do not outsource consequential decisions blindly.
- **Copyright and licensing:** respect permission for datasets, model weights and generated outputs.
- **Continuous monitoring:** track problems after release and improve or retire unsafe systems.

The NIST AI Risk Management Framework groups risk management into Govern, Map, Measure and Manage (see Section 26). These activities complement one another; ethical AI is an ongoing engineering responsibility, not a checkbox.

### 11.3 Case study: fictional student AI assistant

Suppose a student uploads a private document and asks for a summary. The responsible system checks that the user may access that file, sends only necessary information to approved services, identifies sources, and declines to invent unavailable evidence. It does not automatically publish the document or send messages without authorization.

### 11.4 AI foundations checkpoint

Answer aloud before moving to Python:
1. Explain the difference between traditional rules and training.
2. Why is a world-class chess system not necessarily AGI?
3. What is one example of AI that is not deep learning?
4. How do discriminative and generative models differ?
5. Explain the difference between a workflow and an agent.
6. Which search finds a shortest path in an unweighted graph: BFS or DFS?
7. How would facts and rules represent “all dogs are animals”?
8. Why should a model be evaluated on unseen data?
9. What is hallucination and how can it be mitigated?
10. Why do consequential actions need human oversight?

---

# PART B — PYTHON FOUNDATIONS

## 12. Python architecture and interpretation

### 12.1 Why Python for AI?

Python is a widely used general-purpose, high-level programming language with a large AI/data ecosystem. Its readable syntax allows us to focus on ideas; libraries often execute computationally intensive work using optimized native code.

A **language** is a specification. An **implementation** provides a runtime that executes programs according to that language's behavior. CPython (written largely in C) is the reference and most commonly used implementation. Alternatives exist, so details of execution and memory management are not identical everywhere.

### 12.2 How CPython executes code

```text
Source code (.py or notebook cell)
          |
          v
Tokenization and parsing -> abstract syntax tree (AST)
          |
          v
Compilation into bytecode
          |
          v
CPython runtime / virtual machine executes instructions
          |
          v
Objects, operations, input/output, results
```

- **Source code:** human-readable instructions.
- **Token:** basic syntax unit, such as a name, number or operator. This is distinct from LLM tokens.
- **Parser:** checks syntax and builds a structured representation.
- **AST:** tree representing program structure.
- **Bytecode:** lower-level runtime instructions.
- **Runtime:** machinery that executes instructions and manages objects.
- **Garbage collection:** automatic memory management; CPython primarily uses reference counting plus a cyclic garbage collector.
- **.pyc:** cached bytecode that may be created for imported modules, often in `__pycache__`. Not every script execution creates one.

Python is often called interpreted because common implementations execute code through a runtime, but CPython compiles source to bytecode first. It is incorrect to say Python simply executes source text line by line without compilation.

### 12.3 A tiny look inside

```python
import dis

dis.dis("2 + 3")
```

`import` loads a module. `dis` is Python's standard-library bytecode disassembler. Exact output differs across Python versions; some compilers simplify constant expressions in advance. You do not need to memorize bytecode.

### 12.4 Script, interactive shell and notebook

| Mode | How | Use |
|---|---|---|
| REPL | Run `python` in terminal, then type expressions | Small experiments |
| Script | Save `hello.py`, run `python hello.py` | Repeatable program |
| Notebook | Execute separate cells in a Python kernel | Learning, experiments and notes |
| IDE/editor | VS Code with selected interpreter | Editing, debugging and projects |

Create a file named `hello.py` and write:

```python
# This line is a comment.
message = "My first AI lesson"
print(message)
```

Run `python hello.py` in the terminal from its folder. Expected: `My first AI lesson`.

Comments start with `#` outside strings. A comment is for the reader; it does not execute. Python is case-sensitive: `message` and `Message` are different names.

### 12.5 Indentation and errors

Unlike languages that primarily use braces to mark blocks, Python uses indentation. Four spaces per level is a common style. Consistent indentation is required.

```python
if True:
    print("This belongs to the if block")
print("This is outside that block")
```

- **Syntax error:** invalid grammar (e.g., missing colon after `if`).
- **Runtime error/exception:** valid syntax but failure while running (e.g., division by zero).
- **Logic error:** runs but returns wrong result (e.g., subtracting instead of adding).

Use traceback messages to identify the error type and source line.

## 13. Variables and data types

### 13.1 Variable — a label for a value

Imagine a box with label "age". In Python, more precisely, a variable name is bound to an object. Assignment connects a name to a value; it is not a mathematical equation.

```python
student = "Pranshu"
day = 1
hours = 8.0
is_learning = True

print(student)
print(day)
print(hours)
print(is_learning)
```

Output: Pranshu, 1, 8.0 and True, on separate lines.

`=` assigns. `==` compares. Python uses dynamic typing: objects have types, and a name can later refer to another type. Python is strongly typed in the sense that unsupported mixed-type operations raise errors rather than silently converting everything.

Naming rules: letters/underscore and digits (not starting with a digit); Unicode identifiers are supported but use readable names. No spaces or hyphens. Reserved keywords such as `if`, `for`, `class` cannot be ordinary variable names. Use `snake_case`; avoid shadowing built-ins such as `list`, `str`, `sum`, `input`.

```python
count = 3
count = count + 1
print(count)
```

Output: `4`. First evaluate the right side using the old binding; then bind the name to the result.

### 13.2 Built-in data types

| Type | Example | Meaning | Mutable? |
|---|---|---|---|
| int | `42` | Integer (arbitrary precision, limited by memory) | No |
| float | `3.14` | Floating-point number (approximate representation) | No |
| complex | `2 + 3j` | Complex number | No |
| bool | `True`, `False` | Truth value | No |
| str | `"AI"` | Unicode text sequence | No |
| list | `[1, 2, 3]` | Ordered mutable sequence | Yes |
| tuple | `(1, 2, 3)` | Ordered immutable sequence | No |
| set | `{1, 2, 3}` | Unordered collection of distinct hashable items | Yes |
| frozenset | `frozenset({1, 2})` | Immutable set | No |
| dict | `{"name": "Pranshu"}` | Key-value mapping | Yes |
| range | `range(3)` | Compact integer sequence | No |
| bytes | `b"AI"` | Immutable byte sequence | No |
| bytearray | `bytearray(b"AI")` | Mutable byte sequence | Yes |
| NoneType | `None` | Absence of a value or explicit placeholder | No |

Core Day 1 types: int, float, bool, str, list, tuple, set, dict and None. Other types are awareness-level extras.

```python
value = 42
print(type(value))
print(isinstance(value, int))
print(type("42"))
print(type(None))
```

Output:

```text
<class 'int'>
True
<class 'str'>
<class 'NoneType'>
```

`type()` returns an object's type; `isinstance()` tests whether an object belongs to a type or its subclasses. Note `bool` is a subclass of `int` in Python, although treat truth values as booleans for clarity.

### 13.3 Casting and conversion

```python
print(int("42"))
print(float("3.5"))
print(str(2027))
print(int(3.9))
print(int(-3.9))
print(bool(0), bool(1), bool(""), bool("False"))
```

Output: 42, 3.5, 2027 (as text), 3, -3, then `False True False True`.

`int(float_value)` truncates toward zero; it does not round. `bool("False")` is True because any nonempty string is truthy. Parse yes/no answers explicitly.

Falsy values include `False`, `None`, numeric zero and empty sequences/collections; most other objects are truthy. Calling `int("hello")` raises ValueError. Calling `"2" + 3` raises TypeError.

### 13.4 Mutability, aliases and copies

Immutable objects cannot be changed in place. Mutable collections can. Two names may refer to the same object.

```python
a = [1, 2]
b = a
b.append(3)
print(a)
c = a.copy()
c.append(4)
print(a, c)
```

Output:

```text
[1, 2, 3]
[1, 2, 3] [1, 2, 3, 4]
```

Assignment did not copy the list. `copy()` makes a **shallow copy**: nested mutable objects can still be shared. A tuple cannot change its slots, but a mutable item inside a tuple can change.

Multiple assignment and unpacking:

```python
x, y = 10, 20
x, y = y, x
print(x, y)
```

Output: `20 10`. Python evaluates the right-hand values before assigning them.

Constants by convention: `MAX_ATTEMPTS = 3` uses uppercase; Python does not make it immutable merely because of the name.

## 14. Operators and expressions

An **expression** evaluates to a value; a **statement** performs an operation. An operator combines operands. In `3 + 2`, the operands are 3 and 2; operator is +.

### 14.1 Arithmetic

| Operator | Meaning | Example/result |
|---|---|---|
| + | Addition | 7 + 2 = 9 |
| - | Subtraction | 7 - 2 = 5 |
| * | Multiplication | 7 * 2 = 14 |
| / | True division | 7 / 2 = 3.5 |
| // | Floor division | 7 // 2 = 3 |
| % | Modulo/remainder | 7 % 2 = 1 |
| ** | Exponentiation | 7 ** 2 = 49 |

```python
a = 7
b = 2
print(a + b, a - b, a * b, a / b)
print(a // b, a % b, a ** b)
print(-7 // 2, -7 % 2)
```

Output:

```text
9 5 14 3.5
3 1 49
-4 1
```

Floor division rounds downward, not toward zero. For integer b not equal to zero, `a == (a // b) * b + a % b`. Dividing by zero raises ZeroDivisionError. Float comparisons may surprise: `0.1 + 0.2` is approximately 0.3, not always exactly; use `math.isclose` for suitable approximate comparisons.

### 14.2 Comparisons

```python
print(5 == 5)
print(5 != 3)
print(5 > 3)
print(5 < 3)
print(5 >= 5)
print(5 <= 4)
print(0 <= 75 <= 100)
```

Output: True, True, True, False, True, False, True (separate lines). Comparisons evaluate to booleans; chained comparisons are useful for range checks.

### 14.3 Logical operators

| A | B | A and B | A or B | not A |
|---|---|---|---|---|
| False | False | False | False | True |
| False | True | False | True | True |
| True | False | False | True | False |
| True | True | True | True | False |

```python
marks = 75
attendance = 85
print(marks >= 40 and attendance >= 75)
print(marks >= 90 or attendance >= 80)
print(not (marks < 40))
```

Output: True, True, True.

`and` and `or` short-circuit and return one operand, not necessarily a Boolean. For example `"" or "default"` returns `"default"`. In `denominator != 0 and 10 / denominator > 1`, division is skipped if the first condition is false.

### 14.4 Assignment operators

```python
score = 10
score += 5
score -= 2
score *= 3
print(score)
```

Output: 39. Other augmented operators include `/=`, `//=`, `%=`, `**=` and bitwise counterparts. Some augmented assignments can mutate objects in place.

### 14.5 Membership and identity

```python
print("AI" in ["AI", "ML", "DL"])
print("x" not in "Python")
a = [1, 2]
b = [1, 2]
c = a
print(a == b, a is b, a is c)
result = None
print(result is None)
```

Output:

```text
True
True
True False True
True
```

`in` checks membership; for dictionaries it checks keys by default. `==` compares values; `is` checks whether two references identify the same object. Use `is None`, not `is` for string/number value comparison.

### 14.6 Bitwise operators (introductory)

Bitwise operations work on integer binary representations. Binary numbers use digits 0 and 1. For example 6 = 110₂, 3 = 011₂.

```python
print(6 & 3)  # 2: AND bits
print(6 | 3)  # 7: OR bits
print(6 ^ 3)  # 5: XOR bits
print(~6)     # -7: bitwise inversion
print(6 << 1) # 12: left shift
print(6 >> 1) # 3: right shift
```

These are awareness only. Use `and` / `or` for ordinary logical conditions, not `&` / `|` unless a suitable type/operation specifically requires them.

### 14.7 Precedence

Parentheses can override normal order. A simplified high-to-low list for common operators: grouping; exponentiation; unary +/-; multiplication/division/floor/modulo; addition/subtraction; shifts; bitwise; comparisons/membership/identity; not; and; or. There are special grammar details (e.g., exponentiation vs unary minus on its right operand).

```python
print(2 + 3 * 4)
print((2 + 3) * 4)
print(2 ** 3 ** 2)
print(-2 ** 2, (-2) ** 2)
```

Output: 14, 20, 512, then -4 and 4. Exponentiation groups from right to left. Use parentheses to make intention obvious.

## 15. Input and output

### 15.1 print()

```python
name = "Pranshu"
day = 1
print("Student:", name, "Day:", day)
print("AI", "ML", "DL", sep=" | ")
print("Hello", end=" ")
print("World")
print(f"{name} — Day {day:02d}")
print(f"Average: {80 / 3:.2f}")
```

Output:

```text
Student: Pranshu Day: 1
AI | ML | DL
Hello World
Pranshu — Day 01
Average: 26.67
```

- `sep`: text inserted between arguments (default space).
- `end`: text appended after arguments (default newline).
- f-string embeds expressions between braces.
- `:02d` formats an integer with a minimal width of two, padded with zeros.
- `:.2f` displays a float to two decimal places; this formatting does not change its stored value.

### 15.2 input()

`input()` pauses, reads a line from the user and returns it as a string. A notebook cell with input waits until you enter a response.

```python
# INTERACTIVE: Run this cell when you are ready to enter a name.
name = input("Enter your name: ")
print(f"Welcome, {name}!")
```

Example: typing `Pranshu` prints `Welcome, Pranshu!`.

```python
# INTERACTIVE: enter a whole number, such as 8.
hours = int(input("Enter study hours: "))
print("Minutes:", hours * 60)
```

For input 8, output is `Minutes: 480`. Non-integer text raises ValueError. A simple validation technique for nonnegative ASCII integer input:

```python
raw = " 80 "
cleaned = raw.strip()
if cleaned.isascii() and cleaned.isdecimal():
    marks = int(cleaned)
    if 0 <= marks <= 100:
        print("Valid marks:", marks)
    else:
        print("Marks must be from 0 to 100")
else:
    print("Enter a nonnegative whole number")
```

Output: `Valid marks: 80`. This validation intentionally excludes negative numbers, signs, decimal fractions and non-ASCII digits. Day 2 will teach exception handling for general conversion.

**Golden rule:** never collect passwords or API keys in example notebooks. Outputs are saved with notebook files and might be uploaded accidentally.

## 16. Conditionals

### 16.1 if, elif, else

A condition is a decision point: if battery is low, show a warning; otherwise continue.

```python
marks = 72

if marks < 0 or marks > 100:
    print("Invalid marks")
elif marks >= 90:
    print("Grade A")
elif marks >= 75:
    print("Grade B")
elif marks >= 40:
    print("Pass")
else:
    print("Fail")
```

Output: `Pass`. Conditions are tested from top to bottom. Only the first matching branch executes. The final `else` has no condition. Separate `if` statements may all run, unlike one `if/elif/else` chain.

### 16.2 Nested conditionals

```python
logged_in = True
has_permission = False

if logged_in:
    if has_permission:
        print("Access granted")
    else:
        print("Permission required")
else:
    print("Please log in")
```

Output: `Permission required`. The inner decision is evaluated only in the matching outer branch.

### 16.3 Conditional expression

```python
number = 7
parity = "even" if number % 2 == 0 else "odd"
print(parity)
```

Output: `odd`. Use this expression for simple value selection; prefer normal blocks for complicated logic.

### 16.4 match/case awareness (Python 3.10+)

```python
command = "help"
match command:
    case "hello":
        print("Hello!")
    case "help":
        print("Available commands: hello, help, exit")
    case _:
        print("Unknown command")
```

Here `match` compares against patterns; `_` is a wildcard fallback. Output: `Available commands: hello, help, exit`. Pattern matching supports more than exact literal matching; we use only simple literals today.

Common mistakes: writing `=` instead of `==`, forgetting a colon, inconsistent indentation, writing overlapping grade boundaries in the wrong order, or comparing numeric input as text.

## 17. Loops

Repeated work = loop. One complete pass is an iteration.

### 17.1 for loop and range

```python
for day in range(1, 6):
    print(day)
```

Output: 1, 2, 3, 4, 5, each on its own line. General form: `range(start, stop, step)`; stop is exclusive. Default start is 0 and step is 1. Step cannot be zero.

```python
print(list(range(5)))
print(list(range(2, 11, 2)))
print(list(range(5, 0, -1)))
```

Output: `[0, 1, 2, 3, 4]`, `[2, 4, 6, 8, 10]`, `[5, 4, 3, 2, 1]`.

A for-loop can iterate over strings, lists, tuples, sets, dictionaries and other iterables.

```python
topics = ["AI", "Python", "Git"]
for topic in topics:
    print(topic)
```

### 17.2 while loop

```python
count = 3
while count > 0:
    print(count)
    count -= 1
print("Done!")
```

Output: 3, 2, 1, Done! `while` rechecks its condition each iteration. Make sure the condition eventually becomes false, or supply a safe break condition. Infinite loops can hang cells; interrupt the kernel if needed.

### 17.3 Accumulator pattern

```python
total = 0
for number in [10, 20, 30]:
    total += number
print(total)
```

Output: 60. Initialize the accumulator outside the loop and update it inside.

### 17.4 break, continue, pass and loop else

```python
for n in range(1, 7):
    if n == 2:
        continue
    if n == 5:
        break
    print(n)
```

Output: 1, 3, 4. `continue` skips to the next iteration; `break` exits the innermost loop.

```python
for item in ["AI", "Python", "Git"]:
    if item == "ML":
        print("Found")
        break
else:
    print("Not found")
```

Output: `Not found`. Loop `else` executes when the loop finishes normally without a break, including a loop that runs zero iterations. `pass` does nothing and serves as a syntactically valid placeholder.

### 17.5 Nested loops

```python
for row in range(1, 3):
    for col in range(1, 4):
        print(f"({row}, {col})")
```

Output: (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), each on its own line. The inner loop repeats fully for each outer value.

### 17.6 enumerate and zip

```python
topics = ["AI", "Python", "Git"]
for index, topic in enumerate(topics, start=1):
    print(index, topic)

subjects = ["AI", "Python"]
marks = [85, 90]
for subject, mark in zip(subjects, marks):
    print(subject, mark)
```

`enumerate()` yields index/item pairs; `zip()` yields corresponding items from iterables (stops at the shortest by default). Outputs: 1 AI; 2 Python; 3 Git; AI 85; Python 90.

**Avoid mutating a list or dictionary structurally while iterating over it.** Build a new collection or iterate over a suitable copy instead.

## 18. Lists, tuples, sets and dictionaries

A collection stores multiple related values. In AI we use collections for training examples, labels, metadata, messages and configurations.

### 18.1 Comparison cheat sheet

| Property | List | Tuple | Set | Dictionary |
|---|---|---|---|---|
| Syntax | `[1, 2]` | `(1, 2)` | `{1, 2}` | `{"a": 1}` |
| Indexed by position | Yes | Yes | No | No, indexed by key |
| Insertion order | Yes | Yes | Not guaranteed | Preserved in modern Python |
| Duplicate elements | Yes | Yes | No | Keys unique; values may repeat |
| Mutable | Yes | No (slots) | Yes | Yes |
| Typical purpose | Ordered data to update | Fixed record | Unique values/membership | Look up named values |
| Empty | `[]` | `()` | `set()` | `{}` |

A **hashable** object has a stable hash and equality behavior required by sets/dictionary keys. Integers, strings and tuples of hashable items are common hashable types; lists, sets and dictionaries are not. Dictionary values can be almost any object.

### 18.2 Lists

Lists are ordered, mutable sequences, and can hold mixed types. Indexing begins at 0; negative indices count from the end.

```python
topics = ["AI", "Python", "Git"]
print(topics[0], topics[-1])
topics[1] = "Python basics"
topics.append("ML")
topics.insert(1, "Math")
topics.extend(["DL", "NLP"])
print(topics)
topics.remove("Git")
removed = topics.pop()
print(removed)
print(topics)
```

Output:

```text
AI Git
['AI', 'Math', 'Python basics', 'Git', 'ML', 'DL', 'NLP']
NLP
['AI', 'Math', 'Python basics', 'ML', 'DL']
```

| Method | Meaning |
|---|---|
| append(x) | Add a single item at the end |
| extend(iterable) | Add each item of another iterable |
| insert(i, x) | Insert before position i |
| remove(x) | Remove first matching value; ValueError if absent |
| pop(i) | Remove and return item at i (last by default); IndexError if invalid |
| index(x) | Return first matching index; ValueError if absent |
| count(x) | Number of matching items |
| sort() | Sort list in place; returns None |
| reverse() | Reverse list in place; returns None |
| clear() | Remove all items |
| copy() | Shallow copy |

```python
marks = [70, 90, 80, 90]
print(len(marks), min(marks), max(marks), sum(marks))
print(sum(marks) / len(marks))
print(marks.count(90), marks.index(90))
print(sorted(marks))
print(marks)
marks.sort(reverse=True)
print(marks)
```

Output:

```text
4 70 90 330
82.5
2 1
[70, 80, 90, 90]
[70, 90, 80, 90]
[90, 90, 80, 70]
```

`sorted()` returns a new sorted list. `sort()` changes the original. Avoid assigning `marks = marks.sort()`; that would bind marks to None.

### 18.3 List slicing and nested lists

```python
numbers = [10, 20, 30, 40, 50]
print(numbers[1:4])
print(numbers[::2])
print(numbers[::-1])
matrix = [[1, 2], [3, 4]]
print(matrix[1][0])
```

Outputs: [20, 30, 40], [10, 30, 50], [50, 40, 30, 20], 3. A slice returns a shallow list copy; the matrix here is a list of lists, not a NumPy array.

### 18.4 Tuples

A tuple is an ordered immutable sequence. Use it for fixed-size records, e.g. coordinate pairs. Commas form tuples; singleton tuples require a trailing comma.

```python
point = (10, 20)
x, y = point
print(x, y)
print(point[0], point[-1])
print(type((5,)))
print(type((5)))
print((1, 2, 2).count(2))
```

Output: `10 20`, `10 20`, `<class 'tuple'>`, `<class 'int'>`, 2. Tuple methods include `count` and `index`. Trying `point[0] = 30` raises TypeError.

### 18.5 Sets

A set stores distinct hashable items. It is useful for deduplication, fast typical membership tests and set algebra. Do not depend on its iteration order.

```python
duplicates = ["AI", "ML", "AI", "DL"]
unique_topics = set(duplicates)
unique_topics.add("Python")
unique_topics.discard("ML")
print(sorted(unique_topics))
print("AI" in unique_topics)
```

Output: `['AI', 'DL', 'Python']` and True. `discard(x)` does nothing if absent; `remove(x)` raises KeyError if absent. `update()` adds multiple items. `pop()` removes an arbitrary item; `clear()` empties a set.

```python
a = {"AI", "ML", "Python"}
b = {"AI", "DL"}
print(sorted(a | b))  # union
print(sorted(a & b))  # intersection
print(sorted(a - b))  # difference
print(sorted(a ^ b))  # symmetric difference
print({"AI"} <= a)   # subset
```

Outputs: ['AI', 'DL', 'ML', 'Python']; ['AI']; ['ML', 'Python']; ['DL', 'ML', 'Python']; True. Set comparisons can express subsets/supersets. To preserve original order when deduplicating hashable items, use `list(dict.fromkeys(items))`.

### 18.6 Dictionaries

A dictionary maps unique hashable keys to values, like a phone book.

```python
student = {"name": "Pranshu", "day": 1, "marks": 85}
print(student["name"])
print(student.get("email", "Not provided"))
student["day"] = 2
student["completed"] = True
print(student)
print("marks" in student)
```

Output:

```text
Pranshu
Not provided
{'name': 'Pranshu', 'day': 2, 'marks': 85, 'completed': True}
True
```

Direct lookup of a missing key raises KeyError. `get(key, default)` returns the default instead. If a key is present with a value of None, get returns None rather than the fallback.

```python
for key, value in student.items():
    print(key, "=", value)
```

Methods: `keys()`, `values()`, `items()` provide views; `get()` safe lookup; `update()` adds/updates entries; `pop()` removes and returns a value; `setdefault()` returns existing value or inserts a default; `clear()` empties; `copy()` shallow copies.

AI-oriented example — a manually defined data record:

```python
dataset = [
    {"text": "I love coding", "label": "positive"},
    {"text": "This is difficult", "label": "negative"},
    {"text": "I enjoy learning", "label": "positive"}
]
for record in dataset:
    print(record["text"], "=>", record["label"])
```

A list of dictionaries is a common way to represent records. This is not training a model, merely organizing examples.

## 19. Strings and slicing

A string (`str`) stores text as an immutable sequence of Unicode code points. Some visible characters consist of multiple code points, so a string index is not necessarily a whole visible character.

### 19.1 Creating strings, quotes and escape sequences

```python
a = "Artificial Intelligence"
b = 'Python'
c = """First line
Second line"""
print(a, b)
print(c)
print("Hello\nWorld")
print("It\'s AI")
```

`\n` inserts a newline, `\t` inserts a tab, and `\\` represents a literal backslash. Triple quotes allow multi-line text. Raw strings such as `r"C:\new\test"` generally preserve backslashes (they cannot end in a single unescaped backslash). Python source is normally UTF-8, and text can include characters from many languages.

### 19.2 Indexing

```text
Text:      P  y  t  h  o  n
Positive:  0  1  2  3  4  5
Negative: -6 -5 -4 -3 -2 -1
```

```python
word = "Python"
print(word[0], word[2], word[-1])
print(len(word))
```

Output: `P t n`, then 6. `word[6]` raises IndexError. Strings do not support item assignment; create a new string instead.

### 19.3 Slicing — start:stop:step

Start is inclusive; stop is exclusive. You may omit any part to use defaults appropriate for the step direction.

```python
word = "Python"
print(word[0:3])
print(word[2:])
print(word[:4])
print(word[-3:])
print(word[::2])
print(word[::-1])
print(word[100:])
```

Output:

```text
Pyt
thon
Pyth
hon
Pto
nohtyP

```

The final slice produces an empty string, not IndexError; slicing generally clips out-of-range boundaries. A zero step raises ValueError. These rules also apply to lists and tuples as sequences.

### 19.4 Concatenation, repetition and membership

```python
print("AI" + " Engineering")
print("AI " * 3)
print("Python" in "I learn Python")
print("python" in "I learn Python")
```

Outputs: AI Engineering; AI AI AI (with trailing space); True; False. String membership is substring matching and case-sensitive.

### 19.5 Common methods

```python
message = "  Hello, AI World!  "
print(message.strip())
print(message.strip().lower())
print(message.strip().upper())
print("python engineering".title())
print("AI is fun".replace("fun", "useful"))
print("AI,ML,DL".split(","))
print(" | ".join(["AI", "ML", "DL"]))
print("Python".startswith("Py"), "Python".endswith("on"))
print("banana".find("na"), "banana".count("a"))
```

Output:

```text
Hello, AI World!
hello, ai world!
HELLO, AI WORLD!
Python Engineering
AI is useful
['AI', 'ML', 'DL']
AI | ML | DL
True True
2 3
```

Other useful methods:
- `lstrip()`, `rstrip()`: remove whitespace from one side.
- `casefold()`: useful for Unicode-aware caseless comparison.
- `isalpha()`, `isdigit()`, `isdecimal()`, `isalnum()`, `isspace()`, `isascii()`: character tests.
- `index()`: like find, but raises ValueError if absent.
- `split()` with no argument splits on runs of whitespace and ignores leading/trailing whitespace.
- `strip(chars)` removes any of those characters at either end, not a whole literal substring.
- `removeprefix(prefix)`, `removesuffix(suffix)` remove an actual matching prefix/suffix.

String methods generally return new strings. For example `message.lower()` does not change `message` unless you assign the result.

### 19.6 Text processing for our AI chatbot

```python
raw = "   HELLO   "
normalized = raw.strip().casefold()
print(normalized == "hello")
text = "AI helps AI engineers"
words = text.casefold().split()
print(words, len(words))
```

Output: True and `['ai', 'helps', 'ai', 'engineers'] 4`. This is basic normalization and whitespace splitting, not sophisticated NLP tokenization. Our assistant will use this idea.

## 20. Comprehensions

Comprehensions compactly create collections from iterables. First understand the normal loop.

### 20.1 List comprehension

```python
squares = []
for n in range(1, 6):
    squares.append(n ** 2)
print(squares)

squares_comp = [n ** 2 for n in range(1, 6)]
print(squares_comp)
```

Both print [1, 4, 9, 16, 25].

Template: `[expression for item in iterable]`. Add an `if` filter at the end:

```python
evens = [n for n in range(1, 11) if n % 2 == 0]
print(evens)
labels = ["even" if n % 2 == 0 else "odd" for n in range(1, 5)]
print(labels)
```

Outputs: [2, 4, 6, 8, 10] and ['odd', 'even', 'odd', 'even'].

Filter vs transformation: the trailing `if` chooses which items to include. An if/else **expression before** the for chooses a value for every included item.

### 20.2 Set and dictionary comprehensions

```python
words = ["AI", "Python", "AI", "ML"]
unique_lower = {word.lower() for word in words}
print(sorted(unique_lower))

lengths = {word: len(word) for word in words}
print(lengths)
```

Outputs: ['ai', 'ml', 'python']; {'AI': 2, 'Python': 6, 'ML': 2}. Repeated dictionary keys overwrite previous entries.

### 20.3 Nested comprehension and generator expression

```python
matrix = [[1, 2], [3, 4]]
flat = [number for row in matrix for number in row]
print(flat)
print(sum(n ** 2 for n in range(1, 6)))
```

Outputs: [1, 2, 3, 4]; 55. A generator expression produces values lazily instead of constructing a whole list; it is not a tuple comprehension. We study generators in more depth on Day 2.

### 20.4 Small data preparation example

```python
raw_texts = ["  AI  ", "", "Python ", " ML", "  "]
clean_texts = [text.strip().lower() for text in raw_texts if text.strip()]
print(clean_texts)
```

Output: ['ai', 'python', 'ml']. The filter removes whitespace-only strings; transformation normalizes others. Use plain loops if complex comprehension logic makes code difficult to understand.

---

# PART C — PRACTICE AND PROJECT

## 21. Fifteen programming exercises

Attempt these in the supplied notebook before consulting Section 24. Each exercise includes sample input/output, expected skills and edge cases. Use fixed variables first; then optionally substitute validated input. Write one cell per solution, predict output, test at least two cases, and record mistakes.

| # | Assignment | Sample and expected result |
|---:|---|---|
| 1 | Print a learner profile using an f-string. Use name, day and study hours. | Pranshu, 1, 8 → `Pranshu \| Day 01 \| 8 hours` |
| 2 | Type detective: print type names for 42, 3.14, "42", True, None. | int, float, str, bool, NoneType |
| 3 | Calculator: given a and b, display +, -, *, /, //, %, **. Handle b = 0 for divisions. | 7, 2 → 9, 5, 14, 3.5, 3, 1, 49 |
| 4 | Convert minutes into hours and leftover minutes. Reject negative values. | 135 → `2 hours 15 minutes` |
| 5 | Determine even or odd using modulo. | 7 → Odd; 0 → Even; -4 → Even |
| 6 | Determine the greatest of three numbers using comparisons; handle equal values. | 12, 12, 8 → 12 |
| 7 | Grade classifier: reject outside 0–100; A ≥90, B ≥75, C ≥60, Pass ≥40, Fail otherwise. | 90 → A; 39 → Fail; 101 → Invalid |
| 8 | Multiplication table from 1 to 10 using for/range. | 5 → 5, 10, …, 50 |
| 9 | Sum 1 through n using a while loop; n ≥0. | n=5 → 15; n=0 → 0 |
| 10 | Calculate factorial of a nonnegative integer using a loop. | 5 → 120; 0 → 1 |
| 11 | Analyze marks list: length, minimum, maximum, total and average; handle empty list. | [70, 90, 80] → 3, 70, 90, 240, 80.0 |
| 12 | Use tuple unpacking for (name, day, hours); deduplicate a list while preserving first occurrence using list/dict/set appropriately. | ("Pranshu",1,8); ["AI","ML","AI"] → ["AI","ML"] |
| 13 | Build case-insensitive word-frequency dictionary for whitespace-separated words. | "AI ai Python" → {'ai': 2, 'python': 1} |
| 14 | Clean case and ignore nonalphanumeric characters to check palindrome using slicing. | "Never odd or even" → True; "Python" → False |
| 15 | Use comprehensions to create squares of even numbers 1–10, unique lowercase topics, and topic-length mapping. | [4,16,36,64,100]; AI, ai, ML → {'ai','ml'}; {'ai':2,'ml':2} |

Challenge rules: solve without external libraries; use meaningful names; handle stated boundaries; compare with expected output. Extra challenge: turn Exercises 3–7 into interactive scripts without accepting invalid input silently.

## 22. Mini-project: rule-based conversational assistant

### 22.1 Problem definition

Build a completely offline terminal/notebook study assistant that recognizes a small list of supported commands. It should greet the learner, describe AI/ML/Python, display a study plan and help, accept case/whitespace differences, handle unknown/blank input and exit cleanly.

No LLM, API key or training is used. It demonstrates string processing, dictionaries, conditions, loops, input/output and program state. This is intentionally a simple rule-based conversational program; it does not understand arbitrary natural language.

### 22.2 Design

```text
START
  |
  v
Display welcome
  |
  v
Read user text -> normalize with strip + casefold
  |
  +-- exit? ------> display goodbye -> STOP
  +-- blank? -----> ask for command
  +-- known? -----> return dictionary response
  +-- unknown? ---> explain supported scope
  |
  +-- repeat
```

Use an allowlist of exact phrases. This avoids accidentally interpreting a substring like "hi" in "this". More flexible intent recognition is a later learning objective.

### 22.3 Deterministic test run

```python
responses = {
    "hello": "Hello! Welcome to Project AI 2027.",
    "hi": "Hello! Welcome to Project AI 2027.",
    "ai": "AI is the field of building systems that perform intelligent tasks.",
    "what is ai": "AI is the field of building systems that perform intelligent tasks.",
    "ml": "ML learns patterns from data or experience.",
    "python": "Python is our programming language for AI engineering.",
    "plan": "Today: AI foundations, Python fundamentals, exercises and GitHub.",
    "help": "Commands: hello, hi, ai, what is ai, ml, python, plan, help, exit, quit."
}
test_messages = [" HELLO ", "what is AI", "ml", "", "this is unknown", "quit"]
for raw in test_messages:
    command = raw.strip().casefold()
    if command in {"exit", "quit"}:
        reply = "Goodbye! Keep learning."
    elif not command:
        reply = "Please enter a command. Type help."
    else:
        reply = responses.get(command, "I only know fixed commands. Type help.")
    print(f"User: {raw!r}")
    print(f"Bot: {reply}")
    if command in {"exit", "quit"}:
        break
```

The deterministic demo lets you test logic without waiting for keyboard input. `{raw!r}` displays a representation of the string, including its quotes and escapes, which helps inspect whitespace. Expected replies: greeting, AI definition, ML definition, blank-input prompt, unknown-command fallback, goodbye.

### 22.4 Interactive complete program

Save as `rule_based_assistant.py` if you want a standalone script, or run the interactive notebook cell. The same response table is defined again to make this program independent.

```python
# INTERACTIVE: enter commands one at a time; type exit or quit to stop.
responses = {
    "hello": "Hello! Welcome to Project AI 2027.",
    "hi": "Hello! Welcome to Project AI 2027.",
    "ai": "AI is the field of building systems that perform intelligent tasks.",
    "what is ai": "AI is the field of building systems that perform intelligent tasks.",
    "ml": "ML learns patterns from data or experience.",
    "python": "Python is our programming language for AI engineering.",
    "plan": "Today: AI foundations, Python fundamentals, exercises and GitHub.",
    "help": "Commands: hello, hi, ai, what is ai, ml, python, plan, help, exit, quit."
}

print("StudyBot: Welcome! Type help for commands. Type exit to stop.")
turns = 0

while True:
    raw = input("You: ")
    command = raw.strip().casefold()

    if command in {"exit", "quit"}:
        print(f"StudyBot: Goodbye! Processed {turns} non-empty messages.")
        break

    if not command:
        print("StudyBot: Please enter a command. Type help.")
        continue

    turns += 1
    reply = responses.get(command, "I only know fixed commands. Type help.")
    print("StudyBot:", reply)
```

**Line-by-line walkthrough**

1. `responses` is a dictionary whose keys are normalized user commands and values are prepared responses.
2. `print` tells users how to interact.
3. `turns = 0` initializes a counter.
4. `while True` repeats continuously until a break occurs.
5. `input` reads text; `strip` removes whitespace from both ends; `casefold` normalizes case.
6. Exit tokens are checked first; `break` ends the loop.
7. Blank text gets feedback and `continue` skips the remainder.
8. The counter increments for nonempty, non-exit messages, including unknown commands.
9. `get` retrieves a known response or fallback.
10. Output is printed and the loop repeats.

### 22.5 Test cases

| Input | Expected behavior |
|---|---|
| hello | Greeting |
| `  HI  ` | Same greeting |
| What is AI | AI explanation |
| ml | ML explanation |
| plan | Day 1 plan |
| help | List of supported commands |
| empty/whitespace only | Ask for input without counting it |
| this is unknown | Fallback, not an invented answer |
| QUIT | Stop and report number of nonempty non-exit turns |

Example session:

```text
StudyBot: Welcome! Type help for commands. Type exit to stop.
You:   HI
StudyBot: Hello! Welcome to Project AI 2027.
You: what is AI
StudyBot: AI is the field of building systems that perform intelligent tasks.
You: random
StudyBot: I only know fixed commands. Type help.
You: exit
StudyBot: Goodbye! Processed 3 non-empty messages.
```

No network call is made. An EOF/interrupt from the terminal can terminate the input loop; robust exception handling is Day 2 material.

### 22.6 Improvements to attempt yourself

- Add aliases `machine learning` and `artificial intelligence`.
- Add a "topics" command using a list and `join`.
- Count known vs unknown commands separately.
- Preserve a short session history in a list; never collect sensitive information.
- Add a simple bounded menu instead of an endless loop.
- Write test cases for changed behavior.

**Completion criteria:** offline operation, supported commands, normalized text, unknown-message fallback, safe exit and correct turn counting. Explain why the system is not a trained ML model.

## 23. Git and GitHub learning repository

### 23.1 Baby explanation

Imagine saving different versions of your homework. **Git** records changes locally. **GitHub** hosts Git repositories online so you can back up/share versions. Git and GitHub are not the same.

| Term | Meaning |
|---|---|
| Repository | Project plus version history |
| Working tree | Current files you edit |
| Staging area | Changes selected for the next commit |
| Commit | Recorded snapshot with a message |
| Branch | Named line of development |
| Remote | URL/name for a related external repository |
| Push | Upload local commits |
| Pull | Fetch and integrate remote changes |
| Clone | Copy a repository and its history |
| README | Introductory project documentation |
| .gitignore | Patterns for untracked files Git should ignore |

### 23.2 Recommended folder structure

```text
AI-Engineering-Journey-2027/
|-- README.md
|-- .gitignore
|-- Day-01-AI-and-Python/
|   |-- Day-01-AI-and-Python-Foundations.md
|   |-- python_fundamentals.ipynb
|   |-- rule_based_assistant.py   (optional; save from Section 22)
|   |-- my_reflection.md
|-- Day-02-Advanced-Python/     (create on Day 2)
|-- projects/
```

Put the two downloaded files inside the Day 01 folder. Do not put them inside `.venv`. You can make folders in your file explorer or terminal. GitHub renders Markdown and typically renders notebooks as static previews; to execute a notebook, open it locally or in Colab.

### 23.3 Initialize local Git

Run from the project root, not the Day 01 folder. If you already have a repository, use its existing root and skip initialization.

```bash
git --version
git init -b main
git config user.name "Your Name"
git config user.email "YOUR-GITHUB-VERIFIED-OR-NOREPLY-EMAIL"
git status
```

Set your real preferred Git author name and GitHub-verified or GitHub-provided no-reply email; do not paste the placeholder literally. The configuration commands above affect only this repository. If an older Git installation lacks `-b`, initialize with `git init` and use `git branch -M main` after creating your first commit.

Create `.gitignore` (exact filename, no .txt extension) in the root and include:

```gitignore
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.env
.env.*
!.env.example
.DS_Store
```

Git ignore rules do not remove files already tracked. Never commit secrets. Before committing notebook files, inspect saved cells and outputs; clear any private data. A public repository is visible to others.

Create a root `README.md` using a template:

```markdown
# AI Engineering Journey 2027

My 31-day AI engineering learning journey.

## Progress

- [ ] Day 01 — Introduction to AI and Python foundations
- [ ] Day 02 — Advanced Python

## Day 01

- [Detailed notes](Day-01-AI-and-Python/Day-01-AI-and-Python-Foundations.md)
- [Python notebook](Day-01-AI-and-Python/python_fundamentals.ipynb)
```

Stage reviewed files and commit:

```bash
git status
git add README.md .gitignore Day-01-AI-and-Python/
git diff --cached --stat
git status
git commit -m "Complete Day 01 AI and Python foundations"
git log --oneline -5
```

`git status` tells you what's changed; `git add` selects files; `git diff --cached --stat` previews staged file summaries; `git commit` records the snapshot. Review the actual file contents before committing as well.

### 23.4 Publish to GitHub

1. Sign in to <https://github.com/>.
2. Create a new repository named `AI-Engineering-Journey-2027`. Choose private initially if you wish to review before publishing.
3. For this local-first method, leave the new repository empty (do not initialize with README/license/.gitignore; you created those locally).
4. Copy the actual remote URL from GitHub.
5. Add it and push after authentication.

```bash
git remote add origin https://github.com/YOUR-USERNAME/AI-Engineering-Journey-2027.git
git remote -v
git push -u origin main
```

Replace YOUR-USERNAME with your actual account. If `origin` already exists, check `git remote -v` and use it if correct; do not overwrite blindly. If your repository uses a different branch, use its name. Authenticate using GitHub-supported methods, such as a credential manager or SSH. Do not embed passwords or access tokens in commands or files.

Open your repository in GitHub and verify both Day 1 files are visible. Open notes and notebook previews. After later lessons, repeat status, add, commit and push. If remote changes already exist, do not force-push; inspect and integrate them appropriately.

**Alternative:** GitHub's web interface can create a repository and upload files from your laptop. This is fine for a first backup, but learn the command-line workflow for a professional portfolio. Avoid initializing and pushing two independent histories into the same repository.

The repository is your action item; this lesson has not created or uploaded a repository on your behalf.

---

## 24. Exercise solutions

Try all exercises independently first. These reference solutions use only Day 1 concepts. Equivalent correct approaches are welcome.

### Solution 1 — learner profile

```python
name, day, hours = "Pranshu", 1, 8
print(f"{name} | Day {day:02d} | {hours} hours")
```

The f-string inserts variables; `:02d` pads the day number.

### Solution 2 — identify types

```python
values = [42, 3.14, "42", True, None]
for value in values:
    print(type(value).__name__)
```

The type object's `__name__` attribute returns its simple name. Attributes will be explored on Day 2.

### Solution 3 — calculator

```python
a, b = 7, 2
print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
if b != 0:
    print("Division:", a / b)
    print("Floor division:", a // b)
    print("Modulo:", a % b)
else:
    print("Division, floor division and modulo are undefined for divisor 0")
if a == 0 and b < 0:
    print("Zero cannot be raised to a negative power")
else:
    print("Power:", a ** b)
```

We guard operations that would divide by zero. Inputs are ordinary small numeric values for this exercise.

### Solution 4 — time conversion

```python
minutes = 135
if minutes < 0:
    print("Invalid")
else:
    print(f"{minutes // 60} hours {minutes % 60} minutes")
```

Floor division obtains complete hours; modulo gives remaining minutes.

### Solution 5 — parity

```python
n = 7
if n % 2 == 0:
    print("Even")
else:
    print("Odd")
```

Any integer evenly divisible by 2 has remainder zero, including 0 and negative even integers.

### Solution 6 — greatest of three

```python
a, b, c = 12, 12, 8
if a >= b and a >= c:
    greatest = a
elif b >= c:
    greatest = b
else:
    greatest = c
print(greatest)
```

Ties work because comparisons allow equality. `max(a, b, c)` is also a good built-in alternative.

### Solution 7 — grades

```python
marks = 90
if not 0 <= marks <= 100:
    grade = "Invalid"
elif marks >= 90:
    grade = "A"
elif marks >= 75:
    grade = "B"
elif marks >= 60:
    grade = "C"
elif marks >= 40:
    grade = "Pass"
else:
    grade = "Fail"
print(grade)
```

Validate the range first. Check descending thresholds.

### Solution 8 — multiplication table

```python
n = 5
for i in range(1, 11):
    print(f"{n} x {i} = {n * i}")
```

Stop 11 excludes 11 and includes 10.

### Solution 9 — sum using while

```python
n = 5
if n < 0:
    print("Invalid")
else:
    total = 0
    i = 1
    while i <= n:
        total += i
        i += 1
    print(total)
```

For n=0 the loop runs zero times and total stays 0. Assumes integer n.

### Solution 10 — factorial

```python
n = 5
if n < 0:
    print("Invalid")
else:
    factorial = 1
    for number in range(1, n + 1):
        factorial *= number
    print(factorial)
```

Multiplicative identity is 1; that is why 0! returns 1.

### Solution 11 — marks

```python
marks = [70, 90, 80]
if marks:
    print("Count:", len(marks))
    print("Minimum:", min(marks))
    print("Maximum:", max(marks))
    print("Total:", sum(marks))
    print("Average:", sum(marks) / len(marks))
else:
    print("No marks available")
```

The condition avoids min/max on empty input and division by zero.

### Solution 12 — tuple and unique values

```python
name, day, hours = ("Pranshu", 1, 8)
print(name, day, hours)
topics = ["AI", "ML", "AI"]
seen = set()
unique = []
for topic in topics:
    if topic not in seen:
        seen.add(topic)
        unique.append(topic)
print(unique)
```

A set checks whether each topic was seen; a list keeps original order.

### Solution 13 — word frequency

```python
text = "AI ai Python"
counts = {}
for word in text.casefold().split():
    counts[word] = counts.get(word, 0) + 1
print(counts)
```

First occurrence starts from 0; each appearance increments count. Whitespace splitting leaves punctuation attached, by design of this exercise.

### Solution 14 — palindrome

```python
text = "Never odd or even"
clean = "".join(char for char in text.casefold() if char.isalnum())
print(clean == clean[::-1])
```

The generator keeps only alphanumeric characters; join combines them; reverse slice compares from the opposite end. The empty normalized string is treated as a palindrome here.

### Solution 15 — comprehensions

```python
squares = [n ** 2 for n in range(1, 11) if n % 2 == 0]
topics = ["AI", "ai", "ML"]
unique = {topic.casefold() for topic in topics}
lengths = {topic: len(topic) for topic in sorted(unique)}
print(squares)
print(sorted(unique))
print(lengths)
```

Sorting for display makes the set result reproducible.

---

## 25. Troubleshooting, revision and assessment

### 25.1 Error clinic

| Error/symptom | Cause | Fix |
|---|---|---|
| Python not recognized | Not installed or PATH unavailable | Reopen terminal; use appropriate python/py/python3 command; inspect installation |
| ModuleNotFoundError: ipykernel | Package missing in selected environment | Install with selected interpreter's `-m pip`; choose correct kernel |
| SyntaxError | Missing colon/quote/parenthesis or invalid grammar | Check traceback and preceding lines |
| IndentationError | Block alignment wrong | Use consistent four-space indentation |
| NameError | Name undefined or previous cell not executed | Run definitions in order; check spelling and case |
| TypeError | Unsupported operation for types | Check with type(); convert deliberately |
| ValueError | Value cannot be interpreted as intended | Validate user input before conversion |
| ZeroDivisionError | Divisor is zero | Check denominator before division |
| IndexError | Sequence index out of bounds | Check length and index |
| KeyError | Dictionary key missing | Use membership or get() |
| Infinite loop / busy kernel | Condition remains true or cell waits for input | Enter expected input or interrupt kernel and fix loop |
| Git authentication failure | Credentials not authorized or remote incorrect | Inspect remote and follow GitHub-supported authentication |
| Notebook executes inconsistently | Cells run out of order / stale variables | Restart kernel and run cells from top |
| Unexpected sorted value None | Used list.sort() return value | Call sort in place or assign sorted(list) instead |
| Strange set output order | Sets are unordered | Use sorted() for reproducible display |

### 25.2 Debugging workflow

1. Reproduce the problem with a small input.
2. Read the final traceback line for error type/message.
3. Locate the relevant line.
4. Inspect values and types using print() and type().
5. Change one thing at a time; rerun.
6. Verify the original case and boundary cases.
7. Record error and resolution in your reflection.

### 25.3 One-page revision summary

- AI includes search, reasoning, planning and ML; ML learns patterns; deep learning uses multi-layer neural networks; data science overlaps with these fields.
- ANI is bounded; AGI is debated and broad; ASI is hypothetical.
- Symbolic systems use explicit knowledge; learned systems fit patterns; hybrid systems combine them.
- Generative models model data/generate outputs; discriminative models predict targets or separate classes.
- Agents pursue goals with state, actions/tools, feedback and limits.
- BFS explores layers; DFS explores branches; UCS uses cumulative cost; greedy search uses heuristic; A* combines cost and heuristic.
- Knowledge representation encodes facts/relations; inference derives conclusions.
- Evaluation, security, privacy, fairness, monitoring and oversight belong throughout the system lifecycle.
- CPython parses source and compiles bytecode; runtime executes instructions.
- `=` binds; `==` compares values; `is` compares object identity.
- `input()` returns text; `int()`/ `float()` convert appropriate strings.
- `if/elif/else` chooses branches; `for` iterates; `while` repeats while truthy.
- `range(start, stop, step)` excludes stop.
- List mutable/ordered; tuple fixed slots; set distinct hashable items; dict unique keys and key-value mapping.
- String immutable; indexing starts at 0; negative index counts backward; slices exclude stop.
- Comprehensions transform/filter iterables; readability first.
- Git records local history; GitHub hosts repositories; never commit secrets.

### 25.4 Interview and self-check questions with answers

| Question | Short answer |
|---|---|
| Define AI. | Field of computational systems performing tasks associated with intelligent behavior. |
| Is ML the same as AI? | No. ML is one part of AI. |
| Are neural networks required for ML? | No; trees, regression and other methods exist. |
| What is training vs inference? | Learning a model vs applying it to input. |
| Symbolic vs learning AI? | Explicit knowledge/rules vs patterns fitted to data. |
| Does a specialized champion game model demonstrate AGI? | No; narrow performance does not establish general intelligence. |
| What is a generative model? | Model of data distribution that can support generation. |
| What does an agent need besides a model? | Goal, state, action selection, feedback and appropriate limits/permissions. |
| BFS vs DFS? | Layerwise queue search vs branchwise stack search. |
| What is a heuristic? | Estimate helping guide search. |
| What is knowledge representation? | Structures for facts, relations and rules. |
| What is overfitting? | Learning training-specific patterns that generalize poorly. |
| What is hallucination? | Generated claim/content unsupported by evidence or incorrect. |
| Why evaluate AI before deployment? | Check quality, failure modes and risks on suitable inputs. |
| Is Python interpreted or compiled? | CPython compiles to bytecode and executes it through a runtime. |
| What is dynamic typing? | Objects have types; a name may be rebound to objects of different types. |
| What does input() return? | A string. |
| What does // do? | Floor division. |
| Explain break and continue. | Exit innermost loop vs skip to next iteration. |
| What is the difference between list and tuple? | List is mutable; tuple slots are immutable. |
| Why use a set? | Distinct hashable items, membership and set operations. |
| What does dict.get() do? | Return a key's value or default if absent. |
| What is the result of "Python"[1:4]? | "yth". |
| Why does list.sort() not create a new list? | It modifies in place and returns None. |
| What is a comprehension? | Compact construction of a collection from an iterable. |
| What is the difference between Git and GitHub? | Version control tool vs hosted repository service. |

### 25.5 Closed-notes mini assessment (20 points)

Answer independently, then use the answer key below.

1. (2) Draw the AI → ML → DL relationship and place Data Science appropriately.
2. (2) Why does our chatbot not count as a trained ML model? Give one limitation.
3. (2) Explain what f(n)=g(n)+h(n) means in A*.
4. (2) Name two responsible AI risks and appropriate mitigations.
5. (2) Predict the type/output of `int("12") + 3` and `"12" + "3"`.
6. (2) Predict `list(range(2, 8, 2))` and `"Python"[::-1]`.
7. (2) Write a conditional that prints "Pass" for marks from 40 through 100 inclusive, "Fail" for 0–39, "Invalid" otherwise.
8. (2) Create a dictionary of word frequencies for "AI AI ML".
9. (2) Create a comprehension of odd squares from 1 to 9, inclusive.
10. (2) Explain a commit and a push, and how to avoid publishing API keys.

**Answer key**

1. AI contains ML, which contains DL; Data Science overlaps AI/ML but also includes non-AI statistical analysis/visualization.
2. It uses manually written matching rules and fixed responses; unknown phrases fall back instead of generalizing.
3. g(n) is accumulated cost to a state, h(n) estimates remaining cost; A* prioritizes their sum.
4. Examples: privacy → minimize data and restrict access; hallucination → verify evidence and abstain when unsupported.
5. Integer 15; string "123".
6. [2, 4, 6]; "nohtyP".
7. `if not 0 <= marks <= 100: ...` then invalid; `elif marks >= 40: ...` pass; else fail.
8. {'AI': 2, 'ML': 1}; iterate over split words and increment a dictionary counter.
9. `[n**2 for n in range(1, 10) if n % 2 != 0]` → [1, 9, 25, 49, 81].
10. Commit records a local snapshot; push transmits commits to a remote. Ignore secrets and review staged content, including notebook outputs.

### 25.6 Completion checklist

- [ ] I verified my Python environment or Colab kernel.
- [ ] I can explain the AI history milestones, ANI/AGI/ASI and symbolic vs learning-based AI.
- [ ] I can explain AI, ML, DL, Data Science, discriminative/generative models and agentic AI.
- [ ] I understand introductory search, knowledge representation, AI applications and lifecycle.
- [ ] I can identify AI limitations and basic safeguards.
- [ ] I can explain source code, interpreter, bytecode and kernel.
- [ ] I can use variables, data types, operators, input/output, conditions and loops.
- [ ] I can use lists, tuples, sets, dictionaries, strings, slicing and comprehensions.
- [ ] I completed all 15 exercises without relying on the reference solution first.
- [ ] I tested edge cases and corrected mistakes.
- [ ] I tested the rule-based assistant with all required commands and exit.
- [ ] I completed and saved `python_fundamentals.ipynb`.
- [ ] I created the GitHub learning repository and verified the uploaded files.
- [ ] I scored at least 16/20 on the closed-notes questions or identified gaps to revise.

### 25.7 End-of-day reflection template

```text
DATE:
TIME STUDIED:
TOPICS I CAN EXPLAIN WITHOUT NOTES:
THREE THINGS I FOUND DIFFICULT:
ERRORS I ENCOUNTERED AND FIXED:
EXERCISES PASSED (OUT OF 15):
CHATBOT TEST RESULTS:
ASSESSMENT SCORE (OUT OF 20):
GITHUB COMMIT/REPOSITORY:
QUESTIONS TO ASK BEFORE DAY 2:
```

**Next lesson preview:** functions, modules, OOP, exceptions, files, iterators/generators, decorators, type hints, APIs and testing. If Day 1 variables, conditions, loops and collections are still unclear, revise before proceeding.

## 26. References

Use these as authoritative further reading; the explanations and examples above are original learning notes, not copied documentation.

- Python 3.12 Tutorial: <https://docs.python.org/3.12/tutorial/>
- Python built-in types: <https://docs.python.org/3.12/library/stdtypes.html>
- Python language reference: <https://docs.python.org/3.12/reference/>
- Python bytecode disassembly: <https://docs.python.org/3.12/library/dis.html>
- Python virtual environments: <https://docs.python.org/3.12/library/venv.html>
- Jupyter installation: <https://jupyter.org/install>
- GitHub, adding locally hosted code: <https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github>
- Dartmouth, founding of AI: <https://ai.dartmouth.edu/our-story>
- IBM, Deep Blue: <https://www.ibm.com/history/deep-blue>
- Turing, *Computing Machinery and Intelligence* (1950): <https://doi.org/10.1093/mind/LIX.236.433>
- Krizhevsky, Sutskever and Hinton, *ImageNet Classification with Deep Convolutional Neural Networks* (2012): <https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html>
- Silver et al., *Mastering the game of Go with deep neural networks and tree search* (2016): <https://doi.org/10.1038/nature16961>
- Vaswani et al., *Attention Is All You Need* (2017): <https://arxiv.org/abs/1706.03762>
- OpenAI, original ChatGPT introduction (2022): <https://openai.com/index/chatgpt/>
- Google Machine Learning Crash Course: <https://developers.google.com/machine-learning/crash-course>
- NIST AI Risk Management Framework 1.0: <https://doi.org/10.6028/NIST.AI.100-1>
- Search and reasoning further reading: Russell and Norvig, *Artificial Intelligence: A Modern Approach*, <https://aima.cs.berkeley.edu/>

---

**End of Day 01 — Project AI 2027**

The objective is understanding and independent practice, not memorization. Keep these Markdown notes in your repository and edit them with your own examples and observations.
