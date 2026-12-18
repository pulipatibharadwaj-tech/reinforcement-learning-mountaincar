# Reinforcement Learning – MountainCar Energy Control

## Project Overview

This project applies Reinforcement Learning (RL) to the MountainCar environment using **Tabular Q-Learning**.

The main objective is to train an intelligent agent to drive an underpowered car up a hill by learning an effective sequence of actions while considering energy-efficient control.

The agent learns through interaction with the environment, receiving rewards and improving its policy over multiple training episodes.

## Project Objectives

- Understand the MountainCar reinforcement learning problem.
- Implement and configure the MountainCar environment.
- Develop a Tabular Q-Learning agent.
- Train the agent using multiple random seeds.
- Evaluate the trained agent's performance.
- Analyse energy consumption and control behaviour.
- Identify risks, monitor performance and discuss retraining strategies.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- PyTorch
- Gymnasium
- Jupyter Notebook

## Repository Structure

```text
reinforcement-learning-mountaincar/
│
├── src/
│   ├── __init__.py
│   └── mountaincar.py
│
├── notebooks/
│   ├── 01_problem_and_environment_2.ipynb
│   ├── 02_sanity_checks_2.ipynb
│   ├── 03_q_learning_experiments_2.ipynb
│   ├── 04_final_agent_and_energy_2.ipynb
│   └── 05_risks_monitoring_retraining_2.ipynb
│
├── results/
│   └── models/
│       ├── README.md
│       ├── q_table_seed0.pt
│       ├── q_table_seed1.pt
│       └── q_table_seed2.pt
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Project Workflow

### 1. Problem Definition and Environment
Introduces the MountainCar problem, its state space, action space, reward structure and environment configuration.

### 2. Sanity Checks
Performs initial environment checks and validates the basic functionality of the reinforcement learning setup.

### 3. Q-Learning Experiments
Implements Tabular Q-Learning and trains the agent using three different random seeds (0, 1 and 2).

### 4. Final Agent and Energy Evaluation
Loads the trained Q-tables, evaluates the final agents and analyses their performance and energy-related behaviour.

### 5. Risks, Monitoring and Retraining
Discusses potential risks, performance monitoring, limitations and possible retraining strategies.

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/pulipatibharadwaj-tech/reinforcement-learning-mountaincar.git
cd reinforcement-learning-mountaincar
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Start Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory and follow them in numerical order.

## Trained Models

The trained Q-learning models are stored in:

```text
results/models/
```

The repository contains three trained model files:

- `q_table_seed0.pt`
- `q_table_seed1.pt`
- `q_table_seed2.pt`

These models are used by the final evaluation and monitoring notebooks.

## Evaluation

The project evaluates the learned policy through the MountainCar environment.

The evaluation considers:

- Agent performance.
- Learning behaviour across different random seeds.
- Reward and episode performance.
- Energy-related control behaviour.
- Model limitations and potential improvements.

## Limitations and Future Improvements

- Improve the efficiency of the learned policy.
- Experiment with different learning rates and exploration strategies.
- Compare additional reinforcement learning algorithms.
- Improve energy consumption measurements.
- Investigate more advanced approaches such as Deep Q-Networks (DQN).

## Team Members

- Bharadwaj Pulipati
- Yaswanth Godavarthi
  

## Conclusion

This project demonstrates the application of Tabular Q-Learning to the MountainCar reinforcement learning problem.

Through environment setup, experimentation, model training and evaluation, the project explores how an agent can learn effective control strategies through repeated interaction with its environment.
