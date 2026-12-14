FULL SKILL CHECKLIST (MANDATORY)
==================================
Total items: 679 main + extra supplement below
Every item below must appear in ATLAS in some form: code, a model, an experiment, an evaluation, or documentation.
Keep a file SKILLS.md in the repo with one line per item: [ ] not done, [x] done, plus where in ATLAS it is used (file, notebook or experiment).
If an item truly cannot fit ATLAS, mark it [n/a] and write one sentence why. Do not skip silently. Review the checklist at the end of every phase.
 
 
### 0. Computer, tools and programming  ->  built in P0
 
Basic:
[ ] Hardware: CPU, RAM, storage, GPU
[ ] Operating systems
[ ] Linux terminal
[ ] Internet, DNS, HTTP
[ ] Git, GitHub
[ ] Python syntax
[ ] Functions, classes
[ ] Virtual environments
[ ] Jupyter
[ ] English reading and writing
 
Intermediate:
[ ] Python: modules, typing, async, testing
[ ] OOP, design patterns
[ ] Data structures: arrays, hash maps, trees, heaps, graphs
[ ] Algorithms: sorting, search, recursion, DP, graphs
[ ] Big O
[ ] Bash scripting
[ ] REST APIs, JSON
[ ] SQL basics
[ ] Docker basics
 
Advanced:
[ ] C++: pointers, memory, STL, templates
[ ] Concurrency, threads
[ ] Rust or Go basics
[ ] Operating systems internals
[ ] Networking: TCP/IP, TLS
[ ] Computer architecture, caches
[ ] Profiling, debugging
[ ] Software design, code review
 
Expert:
[ ] Systems programming
[ ] Compilers, MLIR, LLVM
[ ] Memory model, SIMD
[ ] Lock-free code
[ ] Kernel and drivers basics
[ ] Performance engineering
 
### 1. Mathematics  ->  built in P0
 
Basic:
[ ] Arithmetic
[ ] Algebra
[ ] Functions, graphs
[ ] Exponents, logarithms
[ ] Geometry, trigonometry
[ ] Sets, logic
[ ] Counting, combinatorics
 
Intermediate:
[ ] Vectors, matrices
[ ] Dot product, norms
[ ] Systems of equations
[ ] Derivatives, integrals
[ ] Chain rule
[ ] Probability, Bayes
[ ] Distributions: normal, binomial, Poisson
[ ] Descriptive statistics
 
Advanced:
[ ] Eigenvalues, SVD, PCA maths
[ ] Matrix calculus, Jacobian, Hessian
[ ] Multivariable calculus
[ ] Expectation, variance, covariance
[ ] Hypothesis tests, confidence intervals
[ ] Maximum likelihood, MAP
[ ] Convex optimization
[ ] Entropy, KL divergence
 
Expert:
[ ] Real analysis
[ ] Measure theory
[ ] Stochastic processes, Markov chains
[ ] Numerical linear algebra
[ ] Statistical learning theory
[ ] Information theory
[ ] Game theory
[ ] Bayesian inference, MCMC
[ ] Causal inference theory
 
### 2. Data skills  ->  built in P1
 
Basic:
[ ] Excel, spreadsheets
[ ] NumPy
[ ] Pandas
[ ] Matplotlib, Seaborn
[ ] Reading CSV, JSON
[ ] Cleaning missing values
 
Intermediate:
[ ] SQL joins, window functions
[ ] EDA
[ ] Feature engineering
[ ] Encoding, scaling
[ ] Outliers
[ ] Data leakage
[ ] A/B testing basics
[ ] Dashboards: Power BI, Tableau
 
Advanced:
[ ] Data pipelines: ETL, ELT
[ ] Airflow, Dagster
[ ] dbt
[ ] Spark, Kafka, Flink
[ ] Data warehouses: Snowflake, BigQuery
[ ] Data quality, lineage
[ ] Data labelling, annotation
[ ] Synthetic data
 
Expert:
[ ] Lakehouse architecture
[ ] Streaming at scale
[ ] Data governance, privacy
[ ] Large-scale data curation for training
[ ] Dataset design and benchmarks
 
### 3. Classical machine learning  ->  built in P2
 
Basic:
[ ] Supervised vs unsupervised
[ ] Train, validation, test split
[ ] Linear regression
[ ] Logistic regression
[ ] KNN
[ ] Overfitting, underfitting
[ ] Accuracy, MSE
 
Intermediate:
[ ] Decision trees, random forest
[ ] Gradient boosting: XGBoost, LightGBM, CatBoost
[ ] SVM, Naive Bayes
[ ] K-means, hierarchical clustering
[ ] PCA, t-SNE, UMAP
[ ] Cross-validation
[ ] Precision, recall, F1, ROC-AUC, PR-AUC
[ ] scikit-learn
[ ] Hyperparameter tuning
 
Advanced:
[ ] Regularization: ridge, lasso
[ ] Bias-variance tradeoff
[ ] Calibration
[ ] Imbalanced data
[ ] Feature selection
[ ] Ensembles, stacking
[ ] Time series: ARIMA, forecasting
[ ] Anomaly detection
[ ] Bayesian models, Gaussian processes
[ ] Model explainability: SHAP, LIME
 
Expert:
[ ] Learning theory: VC dimension, generalization bounds
[ ] Probabilistic graphical models
[ ] Kernel methods
[ ] Causal ML, uplift modelling
[ ] Online and active learning
[ ] AutoML
 
### 4. Deep learning  ->  built in P3
 
Basic:
[ ] Neuron, layer, activation
[ ] Loss functions
[ ] Gradient descent
[ ] Backpropagation
[ ] PyTorch tensors
[ ] MLP on MNIST
 
Intermediate:
[ ] Optimizers: SGD, momentum, Adam, AdamW
[ ] Learning-rate schedules
[ ] Batch norm, layer norm
[ ] Dropout, weight decay
[ ] CNNs, ResNet
[ ] RNN, LSTM, GRU
[ ] Embeddings
[ ] Data augmentation
[ ] Transfer learning
[ ] Mixed precision
 
Advanced:
[ ] Attention, transformers
[ ] Vision transformers
[ ] Autoencoders, VAEs
[ ] Initialization, residuals
[ ] Training stability, gradient clipping
[ ] Distributed training basics
[ ] PyTorch, JAX, TensorFlow
[ ] Experiment tracking
[ ] Self-supervised learning, contrastive learning
 
Expert:
[ ] Optimization theory for deep nets
[ ] Scaling behaviour
[ ] Generalization theory
[ ] Representation learning
[ ] Neural tangent kernel, loss landscapes
[ ] Efficient architectures: sparse, MoE, state-space models
[ ] Custom CUDA kernels
 
### 5. Application domains  ->  built in P5
 
NLP:
[ ] Tokenization
[ ] Bag of words, TF-IDF
[ ] Word embeddings
[ ] Sequence models
[ ] Transformers: BERT, GPT-style
[ ] Named entities, classification
[ ] Translation, summarization
[ ] Dialogue
[ ] Retrieval, search, ranking
[ ] Evaluation: BLEU, ROUGE, human
 
Vision:
[ ] Image classification
[ ] Detection: YOLO-style
[ ] Segmentation
[ ] Tracking
[ ] Pose, OCR
[ ] 3D vision, NeRF
[ ] Diffusion for images
[ ] Video understanding
[ ] Vision-language models
[ ] Medical imaging
 
Speech and audio:
[ ] Signal processing, spectrograms
[ ] Speech recognition
[ ] Text-to-speech
[ ] Speaker identification
[ ] Music, audio generation
 
Other:
[ ] Recommender systems
[ ] Graph neural networks
[ ] Time-series forecasting
[ ] Tabular deep learning
[ ] Anomaly detection
[ ] Bioinformatics, drug discovery
[ ] Robotics perception
[ ] Edge and on-device AI
[ ] Federated learning
[ ] Fraud, risk, finance, healthcare AI
 
### 6. Large language models  ->  built in P4
 
Basic:
[ ] What a token is
[ ] Next-token prediction
[ ] Prompting basics
[ ] Temperature, top-k, top-p
[ ] Context window
[ ] Using chat APIs
 
Intermediate:
[ ] Embeddings, similarity
[ ] Few-shot, chain-of-thought prompting
[ ] System prompts
[ ] Structured output, JSON
[ ] Tool or function calling
[ ] Simple evaluation of outputs
 
Advanced:
[ ] Transformer internals: self-attention, multi-head, FFN, positional encoding
[ ] Pretraining data, tokenizers
[ ] Instruction tuning, SFT
[ ] RLHF, DPO, preference data
[ ] LoRA, QLoRA, PEFT
[ ] Quantization, distillation
[ ] Long-context methods
[ ] Multimodal models
 
Expert:
[ ] Scaling laws, compute-optimal training
[ ] Data mixtures, curation, deduplication
[ ] Mixture-of-experts
[ ] Speculative decoding
[ ] Reasoning models, verifiers, process rewards
[ ] Test-time compute, search
[ ] Pretraining at scale
[ ] Post-training pipelines
[ ] Efficient inference research
 
### 7. Agents and LLM applications (basic to advanced)  ->  built in P6
 
Basic:
[ ] Agent loop: think, act, observe
[ ] One tool call
[ ] Step limit
[ ] Message history
[ ] Prompt design for tools
[ ] Reading API docs
 
Intermediate:
[ ] Multiple tools, good schemas
[ ] Planning, to-do lists
[ ] RAG: chunking, embeddings, vector DB
[ ] Hybrid search, reranking
[ ] Memory: short, long-term
[ ] Structured outputs, validation
[ ] Error handling, retries
[ ] Streaming
 
Advanced:
[ ] Orchestrator and sub-agents
[ ] Routers, prompt chains, parallel workers, evaluator loops
[ ] MCP servers and tools
[ ] Code execution sandbox
[ ] Browser and computer use
[ ] Coding agents
[ ] Human-in-the-loop approvals
[ ] Checkpointing, long-running jobs
[ ] LangGraph, CrewAI, LlamaIndex, vendor SDKs
 
Expert:
[ ] Agent evaluation suites, trace analysis
[ ] Cost and latency optimization
[ ] Multi-agent coordination research
[ ] Self-improving, learning from feedback
[ ] Agent security: prompt injection defence, least privilege
[ ] Reliability engineering for agents
[ ] RL for agents, environment design
 
### 8. Reinforcement learning and generative models  ->  built in P7 and P8
 
Basic:
[ ] Agent, environment, reward
[ ] Policy, value
[ ] Bandits
[ ] Exploration vs exploitation
 
Intermediate:
[ ] MDPs, dynamic programming
[ ] Monte Carlo, TD learning
[ ] Q-learning, DQN
[ ] Policy gradients
 
Advanced:
[ ] Actor-critic, A2C
[ ] PPO, TRPO
[ ] Reward models, RLHF
[ ] GANs, VAEs
[ ] Diffusion models
[ ] Autoregressive and flow models
[ ] Offline RL, imitation learning
[ ] Multi-agent RL
 
Expert:
[ ] Model-based RL, world models
[ ] Exploration theory
[ ] RL for reasoning and agents
[ ] Sim-to-real
[ ] Large-scale RL infrastructure
[ ] Generative modelling theory
 
### 9. Infrastructure, MLOps and deployment  ->  built in P9 and P10
 
Basic:
[ ] Cloud basics
[ ] Docker
[ ] Git, CI
[ ] REST API for a model
[ ] Cost basics
 
Intermediate:
[ ] AWS, GCP, Azure basics
[ ] Kubernetes basics
[ ] Model serving: FastAPI
[ ] MLflow, experiment tracking
[ ] Monitoring
[ ] Data and model versioning
 
Advanced:
[ ] GPU basics: CUDA, memory
[ ] Distributed training: data, tensor, pipeline parallelism
[ ] Serving: vLLM, TensorRT-LLM
[ ] Quantization, batching, KV cache
[ ] Drift detection, retraining
[ ] Terraform, Slurm
[ ] Feature stores
[ ] A/B testing models
 
Expert:
[ ] CUDA, Triton, CUTLASS kernels
[ ] Collectives, NVLink, InfiniBand, RoCE
[ ] AI compilers: MLIR, XLA, TVM
[ ] TPU, Trainium, accelerators
[ ] Cluster scheduling, fault tolerance
[ ] Training at thousands of GPUs
[ ] Inference at scale
[ ] Chip and hardware co-design
 
### 10. Evaluation, safety, security and governance  ->  built in P11
 
Basic:
[ ] Test sets
[ ] Accuracy checks
[ ] Spotting hallucinations
[ ] Privacy basics
[ ] Bias awareness
 
Intermediate:
[ ] Evaluation design
[ ] LLM-as-judge, human review
[ ] Red teaming basics
[ ] Fairness metrics
[ ] Data privacy, consent
[ ] Responsible AI practice
 
Advanced:
[ ] Robustness, adversarial examples
[ ] Jailbreaks, prompt injection
[ ] Data poisoning, model extraction
[ ] Interpretability: probing, attribution
[ ] Alignment: reward hacking, specification gaming
[ ] Safety evaluations
[ ] Auditing, compliance
[ ] Differential privacy
 
Expert:
[ ] Mechanistic interpretability: features, circuits
[ ] Scalable oversight
[ ] Goal misgeneralization
[ ] Dangerous-capability evaluations
[ ] AI policy and standards
[ ] Governance, regulation
[ ] Safe agent design
 
### 11. Research  ->  built in P12
 
Skills:
[ ] Reading papers
[ ] Literature review
[ ] Reproducing results
[ ] Hypotheses, experiment design
[ ] Ablations
[ ] Several seeds, significance
[ ] Benchmark design, contamination
[ ] Scientific writing
[ ] Peer review
[ ] Open-source release
[ ] Research ethics
 
Frontier areas:
[ ] Scaling and efficiency
[ ] Reasoning, search, verifiers
[ ] RL and post-training
[ ] Multimodal, video, world models
[ ] Alignment, interpretability
[ ] Evaluations and security
[ ] Agents and tool use
[ ] AI for science
[ ] Robotics, embodied AI
[ ] Hardware and compilers
[ ] Theory of deep learning
 
### 13. Skills by role family  ->  built in all phases (by role)
 
Research:
[ ] Python, PyTorch, JAX
[ ] Linear algebra, probability, optimization
[ ] Transformers, scaling laws
[ ] Experiment design, ablations
[ ] Paper writing
[ ] Distributed training basics
[ ] Coding under research uncertainty
 
Infra, systems:
[ ] C++, Rust, Python
[ ] CUDA, Triton, kernels
[ ] Distributed systems, Kubernetes
[ ] Networking, collectives
[ ] Profiling, performance
[ ] Inference serving, batching, KV cache
[ ] Reliability, on-call
 
Product eng.:
[ ] TypeScript, React, Python
[ ] APIs, auth, billing
[ ] Databases, search
[ ] Cloud, CI/CD
[ ] Security
[ ] Observability
[ ] Agents, MCP, evals
 
Safety:
[ ] Interpretability, alignment
[ ] Red teaming
[ ] Privacy, differential privacy
[ ] Threat modelling, GRC
[ ] Policy analysis
[ ] Evaluation design, statistics
 
Customer-facing:
[ ] Python, APIs, RAG, agents
[ ] Solution architecture
[ ] Customer discovery
[ ] Demos, writing, speaking
[ ] Industry knowledge: finance, life sciences, public sector
[ ] Stakeholder management
[ ] Language needs vary by location
 
Business, ops:
[ ] Sales, negotiation
[ ] Partnerships
[ ] Accounting, tax, audit
[ ] Contract and commercial law
[ ] Recruiting
[ ] Communications, editing
[ ] Program management
[ ] Data-centre engineering, energy, facilities
 
### 15. Frontier and beyond-PhD topics  ->  built in P12 and beyond
 
Architectures:
[ ] State-space models, Mamba
[ ] Linear attention, RWKV
[ ] Mixture-of-experts routing
[ ] Long-context and memory methods
[ ] Diffusion language models
[ ] Hybrid architectures
[ ] Tokenizer-free models
[ ] Scaling hyperparameters, muP
[ ] Low-precision training: FP8, 4-bit
[ ] Optimizers: Muon, Shampoo
[ ] Synthetic data and curricula
 
Post-training:
[ ] RL from verifiable rewards
[ ] Process and outcome reward models
[ ] GRPO and PPO variants
[ ] Constitutional AI, RLAIF
[ ] Reward model over-optimization
[ ] Debate, amplification
[ ] Scalable oversight
[ ] RL environment design at scale
[ ] Self-play, self-improvement
 
Reasoning:
[ ] Test-time compute scaling
[ ] Tree and Monte Carlo search
[ ] Verifiers, proof checking
[ ] Tool-use RL
[ ] Computer and browser use
[ ] Long-horizon planning
[ ] Agent memory architectures
[ ] Multi-agent coordination
[ ] Formal proofs with Lean
 
Interpretability:
[ ] Sparse autoencoders, dictionary learning
[ ] Circuits, attribution graphs
[ ] Activation steering
[ ] Model diffing
[ ] Probing, causal tracing
[ ] Feature geometry
[ ] Interpretability for safety audits
 
Theory:
[ ] Double descent, grokking
[ ] In-context learning theory
[ ] Implicit bias of optimizers
[ ] PAC-Bayes, generalization bounds
[ ] Feature learning, mean-field theory
[ ] Neural tangent kernel
[ ] Scaling-law theory
[ ] Loss landscapes
 
Systems:
[ ] FlashAttention, paged attention
[ ] Tensor, sequence, expert, pipeline parallelism
[ ] ZeRO, FSDP
[ ] Disaggregated prefill and decode
[ ] KV cache compression
[ ] Kernel fusion, custom kernels
[ ] Interconnect topology
[ ] Fault tolerance over thousands of chips
[ ] Custom accelerators, compilers
 
Safety:
[ ] Deceptive alignment, scheming
[ ] Evaluation awareness, sandbagging
[ ] AI control protocols
[ ] Model organisms of misalignment
[ ] Automated red teaming
[ ] Dangerous-capability evals: bio, cyber
[ ] Responsible scaling policies
[ ] Adversarial robustness at scale
[ ] Monitoring and incident response
 
Beyond LLMs:
[ ] AI for science: protein structure, materials, drug discovery
[ ] World models, video generation
[ ] Embodied AI, robot learning
[ ] Neuromorphic computing
[ ] Quantum machine learning
[ ] Brain-inspired and continual learning
[ ] Economics of AI
[ ] Governance and international policy
 
### 16. Deep specialist toolkits  ->  built in all phases (specialist depth)
 
Math tools:
[ ] Random matrix theory
[ ] High-dimensional probability
[ ] Concentration inequalities
[ ] Optimal transport
[ ] Information geometry
[ ] Differential geometry for ML
[ ] Statistical mechanics of learning
[ ] Stochastic differential equations
[ ] Variational inference theory
[ ] Topological data analysis
 
Probabilistic ML:
[ ] Normalizing flows
[ ] Score matching, diffusion SDEs
[ ] MCMC, Hamiltonian Monte Carlo
[ ] Gaussian processes at scale
[ ] Bayesian deep learning
[ ] Causal discovery
[ ] Conformal prediction
[ ] Uncertainty calibration
 
Deep RL:
[ ] Offline RL
[ ] Model-based RL, world models
[ ] Hierarchical RL
[ ] Inverse RL, reward learning
[ ] Multi-agent RL, game theory
[ ] Exploration methods
[ ] Safe RL
[ ] Meta-RL
[ ] Sim-to-real
 
Efficient ML:
[ ] Distillation
[ ] Pruning, sparsity
[ ] Quantization-aware training
[ ] Low-rank methods
[ ] Early exit, adaptive compute
[ ] Edge deployment
[ ] Neural architecture search
[ ] Energy-efficient AI
 
Data and evals:
[ ] Data attribution, influence functions
[ ] Deduplication, contamination detection
[ ] Data valuation
[ ] Evaluation science, benchmark saturation
[ ] Human preference collection
[ ] Annotator quality
[ ] Synthetic data verification
[ ] Statistical power in evals
 
Hardware:
[ ] GPU microarchitecture
[ ] HBM, memory hierarchy
[ ] Systolic arrays, TPUs
[ ] Optical and chiplet interconnects
[ ] 3D integration
[ ] Compute-in-memory
[ ] Power and cooling at data-centre scale
[ ] Hardware-software co-design
 
Sec. depth:
[ ] Model extraction, membership inference
[ ] Backdoors, trojans
[ ] Confidential computing
[ ] Watermarking, provenance
[ ] Formal verification of neural nets
[ ] Adversarial training theory
[ ] Model supply-chain security
 
Multimodal:
[ ] Vision-language-action models
[ ] Video world models
[ ] Audio-language models
[ ] 3D, Gaussian splatting
[ ] Embodied foundation models
[ ] Cross-modal alignment
[ ] Document and chart understanding
[ ] Real-time speech models
 
Research practice:
[ ] Research taste, problem selection
[ ] Running ablations at scale
[ ] Debugging training instabilities
[ ] Scaling experiments, extrapolation
[ ] Compute budgeting, reproducibility
[ ] Peer review, rebuttals
[ ] Research and engineering collaboration
[ ] Writing and giving talks
 
### GOAT level: what separates the best in AI/ML  ->  stretch goals across all phases
 
Implementation:
[ ] Write autograd, tokenizer (BPE), optimizer, transformer from scratch
[ ] Reproduce a GPT-style training run end to end
[ ] Write CUDA or Triton attention kernels
[ ] Implement FlashAttention-style tiling
[ ] Build an inference engine with KV cache
[ ] Implement LoRA, DPO, PPO from scratch
[ ] Write an all-reduce and understand its cost
[ ] Build RL loops with verifiers
 
Debugging:
[ ] Loss spikes, NaNs, divergence
[ ] Numerical stability, precision bugs
[ ] Silent data bugs
[ ] Silent bugs in evaluations
[ ] Gradient and activation statistics
[ ] GPU utilization profiling
[ ] Reading kernel traces
[ ] Chasing nondeterminism
 
Experiments:
[ ] Hypothesis-driven runs
[ ] Small proxies that extrapolate
[ ] Learning-rate and batch-size scaling
[ ] Compute-optimal planning
[ ] Variance control, seeds
[ ] Ablation discipline
[ ] Lab notebook, run tracking
[ ] Killing bad ideas fast
 
Systems sense:
[ ] Roofline model
[ ] Arithmetic intensity
[ ] Memory-bound vs compute-bound
[ ] Overlapping communication and compute
[ ] Cluster failure handling
[ ] Cost per token and per experiment
[ ] Latency vs throughput trade-offs
 
Theory:
[ ] Derive backprop and attention gradients by hand
[ ] Convergence bounds basics
[ ] Scaling-law reasoning
[ ] Information-theoretic views of learning
[ ] Read theory papers fluently
[ ] Know what a proof does and does not tell you
 
Taste, judgement:
[ ] Choosing important problems
[ ] Knowing which baselines matter
[ ] Spotting weak evaluations
[ ] Preferring simple methods that scale
[ ] Reading between the lines of papers
[ ] Forecasting what will scale
[ ] Honest reporting of negative results
 
Breadth:
[ ] Maths, systems, ML and product together
[ ] Domain knowledge: biology, physics, law, economics
[ ] Writing, teaching, mentoring
[ ] Open-source contributions
[ ] Explaining ideas simply
 
Habits:
[ ] Read several papers a week
[ ] Reimplement something every month
[ ] Weekly experiment review
[ ] Follow arXiv and conferences: NeurIPS, ICML, ICLR, ACL, CVPR
[ ] Reading groups, collaborators
[ ] Sustainable pace, sleep, health
 
Proof of mastery:
[ ] Trained a model end to end
[ ] Found and fixed a hard training bug
[ ] Paper at a top venue
[ ] Open-source library others use
[ ] Led a project from idea to deployment
[ ] Mentored others
[ ] Taught a course or wrote a tutorial
 
### GOAT reading list: landmark papers by theme (title and year)  ->  stretch goals across all phases
 
Foundations:
[ ] Backpropagation (1986)
[ ] LSTM (1997)
[ ] Dropout (2014)
[ ] Adam (2014)
[ ] Batch Normalization (2015)
[ ] ResNet (2015)
[ ] word2vec (2013)
[ ] Seq2seq (2014)
[ ] Bahdanau attention (2014)
 
LLMs:
[ ] Attention Is All You Need (2017)
[ ] BERT (2018)
[ ] GPT-3, Few-Shot Learners (2020)
[ ] Scaling Laws for Neural Language Models (2020)
[ ] Chinchilla, compute-optimal training (2022)
[ ] Switch Transformer (2021)
[ ] Chain-of-thought prompting (2022)
[ ] Retrieval-augmented generation (2020)
[ ] Mamba (2023)
 
Generative:
[ ] VAE (2013)
[ ] GAN (2014)
[ ] Vision Transformer (2020)
[ ] CLIP (2021)
[ ] DDPM diffusion (2020)
[ ] Latent diffusion (2021)
 
RL, alignment:
[ ] DQN (2013, 2015)
[ ] AlphaGo (2016)
[ ] PPO (2017)
[ ] Deep RL from human preferences (2017)
[ ] InstructGPT (2022)
[ ] Constitutional AI (2022)
[ ] DPO (2023)
[ ] Concrete Problems in AI Safety (2016)
 
Efficiency:
[ ] ZeRO (2019)
[ ] Megatron-LM (2019)
[ ] LoRA (2021)
[ ] FlashAttention (2022)
[ ] Quantization papers: LLM.int8, GPTQ (2022)
[ ] Speculative decoding (2022)
 
Theory:
[ ] Deep double descent (2019)
[ ] Grokking (2022)
[ ] Toy Models of Superposition (2022)
[ ] Scaling Monosemanticity (2024)
[ ] In-context learning and induction heads (2022)
 
### GOAT project ladder: 20 hard projects  ->  stretch goals across all phases
 
From scratch:
[ ] Autograd engine
[ ] BPE tokenizer
[ ] Transformer language model
[ ] Mini GPT trained on your own data
[ ] Diffusion model on small images
[ ] DQN or PPO agent that beats a game
 
Systems:
[ ] Your own inference server with batching and KV cache
[ ] Custom CUDA or Triton kernel faster than a naive baseline
[ ] Data-parallel training across several GPUs
[ ] Quantize a model and measure the loss in quality
[ ] Profile and fix a slow training run
 
Research:
[ ] Reproduce a paper with three seeds
[ ] Find where a published claim breaks
[ ] Design a new evaluation and test several models
[ ] Train a sparse autoencoder on a small model
[ ] Run a scaling study on tiny models
 
Applied, agents:
[ ] Build a coding agent that passes a bug-fix benchmark you create
[ ] Build a research agent with citation checking
[ ] Build and red-team an agent with tool permissions
[ ] Ship an AI product with monitoring and a rollback plan
 
### GOAT open problems at the frontier  ->  stretch goals across all phases
 
Core:
[ ] Reliable reasoning on long tasks
[ ] Reducing hallucination
[ ] Continual learning without forgetting
[ ] Data efficiency
[ ] Robustness to distribution shift
[ ] Better evaluation and benchmarks
[ ] Theory of why deep nets generalize
 
Safety:
[ ] Scalable oversight
[ ] Interpretability that scales to large models
[ ] Detecting deceptive behaviour
[ ] Robust refusal and jailbreak defence
[ ] Agent security against prompt injection
[ ] Measuring dangerous capabilities
[ ] Governance and verification
 
Systems, science:
[ ] Training and inference cost reduction
[ ] Longer context, better memory
[ ] World models and planning
[ ] Sample-efficient RL
[ ] AI for mathematics and proofs
[ ] AI for biology, materials and climate
[ ] Energy-efficient AI hardware
 
 
SUPPLEMENT: EXTRA AI/ML SKILLS (also mandatory, add to SKILLS.md)
============================================================
Added after a gap check against common AI/ML topics. Same rules as the main checklist.
 
### Classical and statistical ML gaps (P2)
[ ] Survival analysis
[ ] Probabilistic programming (PyMC, Stan, NumPyro)
[ ] Semi-supervised learning
[ ] Meta-learning
[ ] Dimensionality reduction: PCA, t-SNE, UMAP
[ ] Topic models (LDA, BERTopic)
[ ] Out-of-distribution detection
[ ] Counterfactual explanations
[ ] Symbolic regression
[ ] Entity resolution
[ ] Knowledge graphs and ontologies
[ ] A/B testing and online experiments
[ ] Neuro-symbolic methods
 
### Architectures and training gaps (P3, P4)
[ ] Mixture of experts
[ ] State space models (Mamba)
[ ] Hyena, RetNet, linear and sparse attention
[ ] Grouped-query and multi-query attention
[ ] ALiBi and long-context methods
[ ] Energy-based models, Boltzmann machines, Hopfield networks
[ ] Neural ODEs
[ ] Flow matching and consistency models
[ ] JEPA and world-model architectures
[ ] Spiking and neuromorphic networks
[ ] Capsule networks
[ ] Learning-rate schedules, warmup, annealing
[ ] Second-order optimisers (Shampoo, Muon)
[ ] Critical batch size and scaling of batch size
[ ] Data mixing, curriculum, midtraining, decontamination
[ ] SentencePiece and tokenizer design
[ ] Adapters and model merging
[ ] Evolutionary and genetic algorithms, neural architecture search
[ ] Swarm methods, simulated annealing
[ ] Gradient checkpointing, torch.compile, Triton kernels, ROCm
 
### Domain tasks gaps (P5)
[ ] Object detection and pose estimation
[ ] Point clouds, SLAM, autonomous driving stack
[ ] Machine translation
[ ] Question answering and information extraction
[ ] Sentiment and opinion mining
[ ] Voice cloning and music generation
[ ] Geospatial ML
[ ] Program synthesis, code generation, theorem proving
[ ] Constraint solving, SAT solvers, PDDL planning
[ ] MCTS, AlphaZero, game AI and poker
[ ] Multi-agent RL (MARL)
[ ] Inverse reinforcement learning
 
### LLM apps and data gaps (P6)
[ ] RAG evaluation
[ ] Prompt caching and context management
[ ] Vector database internals
[ ] Data-centric AI
[ ] Labelling, crowdsourcing, rater guidelines, inter-annotator agreement
[ ] TinyML and on-device models
 
### Systems and ops gaps (P9, P10)
[ ] Tensor parallelism
[ ] Continuous batching
[ ] Feature flags and shadow deployments
[ ] Postmortems and incident response
[ ] Cost optimisation and FinOps
[ ] Carbon and green AI
 
### Evaluation, safety and governance gaps (P11)
[ ] Benchmarks and their limits: MMLU, SWE-bench, HumanEval, holistic and dynamic evals, arenas
[ ] Sycophancy
[ ] Persuasion and deception evals
[ ] Corrigibility
[ ] Compute governance
[ ] Model cards and datasheets
[ ] Bio-risk evaluations
[ ] EU AI Act, GDPR, HIPAA, SOC 2
[ ] Copyright, licensing, open-source and model-release decisions
 
### Research habits (P12)
[ ] Paper reading and note-taking routine
[ ] Reproducing a published result
[ ] Writing a research report
 
