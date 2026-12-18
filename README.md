# Reinforcement Learning – MountainCar Energy Control

## 1. Project Overview

This project applies Reinforcement Learning (RL) to the MountainCar environment using **Tabular Q-Learning**.

The objective is to train an intelligent agent to control an underpowered car and reach the top of a hill by learning an effective sequence of actions through interaction with the environment.

The project also investigates energy-related control behaviour and evaluates the performance of trained agents across multiple random seeds.

## 2. Project Objectives

- Understand the MountainCar reinforcement learning problem.
- Configure and explore the MountainCar environment.
- Implement a Tabular Q-Learning algorithm.
- Train agents using multiple random seeds.
- Evaluate the performance of trained agents.
- Analyse energy-related control behaviour.
- Identify risks, monitor performance and discuss retraining strategies.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- PyTorch
- Gymnasium
- Jupyter Notebook

## 4. Repository Structure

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

## 5. Project Workflow

### Notebook 01 – Problem and Environment

Introduces the MountainCar problem, including the state space, action space, reward structure and environment configuration.

### Notebook 02 – Sanity Checks

Performs initial environment checks and validates the basic functionality of the reinforcement learning setup.

### Notebook 03 – Q-Learning Experiments

Implements Tabular Q-Learning and trains agents using three different random seeds:

- Seed 0
- Seed 1
- Seed 2

The trained Q-tables are saved for subsequent evaluation.

### Notebook 04 – Final Agent and Energy Evaluation

Loads the trained Q-learning models and evaluates the final agents. It investigates agent performance and energy-related control behaviour.

### Notebook 05 – Risks, Monitoring and Retraining

Discusses potential risks, performance monitoring, limitations and possible retraining strategies for the trained agents.

## 6. Trained Models

The trained Q-learning models are stored in the following directory:

`results/models/`

The repository contains three trained model files:

| Model | Description |
|---|---|
| `q_table_seed0.pt` | Trained Q-table using seed 0 |
| `q_table_seed1.pt` | Trained Q-table using seed 1 |
| `q_table_seed2.pt` | Trained Q-table using seed 2 |

These models are used by the final evaluation and monitoring notebooks.

## 7. Installation and Setup

### Step 1 – Clone the Repository

```bash
git clone https://github.com/pulipatibharadwaj-tech/reinforcement-learning-mountaincar.git
cd reinforcement-learning-mountaincar
```

### Step 2 – Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Start Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory and follow them in numerical order.

## 8. Evaluation

The project evaluates the learned policy through interaction with the MountainCar environment.

The evaluation considers:

- Agent performance.
- Learning behaviour across different random seeds.
- Reward and episode performance.
- Energy-related control behaviour.
- Model limitations and possible improvements.

## 9. Risks and Limitations

Some limitations of the project include:

- Tabular Q-Learning depends on state discretisation.
- Performance may vary across random seeds.
- The learned policy may not generalise to different environments.
- Energy-related behaviour depends on the selected measurement and reward design.

## 10. Future Improvements

Possible future improvements include:

- Experimenting with different learning rates.
- Testing alternative exploration strategies.
- Comparing additional reinforcement learning algorithms.
- Improving energy consumption measurements.
- Investigating Deep Q-Networks (DQN).

## 11. Team Members

- **Bharadwaj Pulipati**
- **Yaswanth Godavarthi**

## 12. Conclusion

This project demonstrates the application of Tabular Q-Learning to the MountainCar reinforcement learning problem.

Through environment setup, experimentation, model training and evaluation, the project explores how an intelligent agent can learn effective control strategies through repeated interaction with its environment.

The project also highlights the importance of evaluating trained models, monitoring performance and understanding the limitations of reinforcement learning systems.

---

**GitHub Repository:**  
https://github.com/pulipatibharadwaj-tech/reinforcement-learning-mountaincar
