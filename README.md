# MountainCar Energy Control Using Tabular Q-Learning

## 1. Project Overview

This project explores Reinforcement Learning (RL) using the MountainCar-v0 environment from Gymnasium.

The main objective is to train an intelligent agent using **Tabular Q-Learning** to control a car and reach the mountain's goal while considering energy efficiency.

## 2. Project Objectives

- Understand the MountainCar-v0 reinforcement learning environment.
- Implement a tabular Q-Learning agent.
- Experiment with different hyperparameters and training strategies.
- Evaluate the agent's success rate and performance.
- Analyze energy consumption and control efficiency.
- Explore risks, monitoring, and retraining strategies.

## 3. Technologies Used

- Python
- Gymnasium
- NumPy
- Pandas
- PyTorch
- Matplotlib
- Seaborn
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
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Project Workflow

1. **Problem and Environment:** Define the problem and understand the MountainCar environment.
2. **Sanity Checks:** Validate the environment, state discretization, and baseline behaviour.
3. **Q-Learning Experiments:** Train the agent and investigate hyperparameters.
4. **Final Agent and Energy Analysis:** Evaluate the final agent and analyze its energy efficiency.
5. **Risks, Monitoring and Retraining:** Investigate possible risks and strategies for monitoring and retraining.

## 6. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/pulipatibharadwaj-tech/reinforcement-learning-mountaincar.git
```

Move into the project directory:

```bash
cd reinforcement-learning-mountaincar
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory and execute them in numerical order.

## 7. Evaluation

The project evaluates the agent using measures including:

- Success rate
- Number of steps to reach the goal
- Energy consumption / number of pushes
- Comparison with baseline agents
- Performance on evaluation episodes

Refer to the experiment notebooks for the actual results, graphs, and analysis.

## 8. Team Members

1. [Your Full Name]
2. [Teammate's Full Name]

## 9. Conclusion

This project demonstrates the application of tabular Q-Learning to the MountainCar environment, with a focus on learning effective control strategies and evaluating their energy efficiency.

The experiments provide insight into reinforcement learning, agent performance, and the importance of evaluation and monitoring.
