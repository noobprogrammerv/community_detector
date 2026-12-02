# Q-LEARNING-BASED COMMUNITY DETECTION

## ABOUT

This project implements Q-Learning Community Detection (QLCD), a multi-agent reinforcement learning approach to community detection in complex networks. Each graph node acts as an agent and chooses a neighboring node or itself. The resulting communities are evaluated using Newman-Girvan modularity, which also serves as the shared reward for learning.

The project includes two variants: QLCD, which selects the best partition found during training or from the final Q-table, and QLCD2, which returns the final episode's partition as described in the original paper. It also provides a PyQt5 graphical interface for running the algorithms and visualizing communities, plus experiments on four benchmark networks using three exploration-decay schedules.

Technologies used: Python, NumPy, PyQt5, NetworkX, Matplotlib, SciPy, and Pandas.

## INSTALLATION AND USAGE

1. Install dependencies:
   pip install -r requirements.txt

2. Change to the source folder:
   cd src

3. Run experiments:
   python run_experiments.py

4. Run the graphical interface:
   python gui.py
