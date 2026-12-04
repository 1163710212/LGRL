# 📈 LGRL

**LGRL** is an LLM-guided multi-agent reinforcement learning framework for sector-aware stock portfolio allocation.

---

## 🚀 Overview

LGRL combines semantic market reasoning from large language models with feedback-driven reinforcement learning for portfolio optimization.

The overall workflow is:

1. **🧠 Dual-level semantic guidance**  
   Local Ollama-served LLM teachers analyze news and quantitative indicators to generate coarse allocation priors for sectors and stocks.

2. **🤖 Hierarchical portfolio allocation**  
   A sector-level DDPG policy produces continuous budgets across cash and sectors, and MADDPG policies allocate each sector budget among its stocks.

3. **📊 Curriculum-based policy learning**  
   Training progresses through joint prior warm-up, return-gated guided learning, and autonomous RL fine-tuning before evaluation.

---

## ✨ Highlights

- 🔀 Automatic `6:2:2` train/validation/test split.
- 📁 Reproducible experiment logs with timestamped output folders.
- 🦙 Support for multiple local LLM backbones through Ollama.
- 📴 LLM-free inference after autonomous RL fine-tuning.

---

## 🛠️ Environment Setup

### 1. Create the Python Environment

```bash
conda create -n LGRL python=3.13.5
conda activate LGRL
```

Install the required Python packages:

```bash
pip install torch==2.5.1
pip install numpy==2.2.5
pip install pandas==2.3.0
pip install requests
```

If your machine requires a specific CUDA-compatible PyTorch build, please install the matching PyTorch wheel before installing the remaining packages.

---

## 🧩 LLM Backend Setup

LGRL uses frozen LLM teachers served locally by Ollama during training.

Please install Ollama and prepare the required LLM backbones before running the experiments.

Supported LLM backbones include:

- 🦙 Llama 3.1-8B
- 🌪️ Mistral
- 💎 Gemma4-E2B
- 🔮 GLM4

After installing Ollama, make sure the selected model can be called locally.

---

## ▶️ Running Experiments

### 1. Start the LLM Service

Open a terminal and start the local LLM service on port `6019`:

```bash
nohup python run_llama/run_llama1.py &
```

### 2. Run

Open another terminal and run:

```bash
python /home/choxia/Data/LGRL/LGRL-Final/run/run_asg_hmarl.py
```
