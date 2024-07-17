# 1. FNN with one layer

## 1.1 Tuning learning rate and $\beta$

Grid search, ASHA, min=20:
Best config: {'lr': 0.001, 'alpha1': 0.2, 'alpha2': 0.0001, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5717628705148206
Epochs: 36

Grid search, ASHA, min=40:
Best config: {'lr': 0.001, 'alpha1': 0.1, 'alpha2': 0.001, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.578003120124805
Epochs: 47

Grid search, ASHA, min=50:
Best config: {'lr': 0.001, 'alpha1': 0.001, 'alpha2': 0.01, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 50, 'checkpoint_interval': 10}
Best accuracy: 0.5756630265210608
Epochs: 62

Use min=40

ASHA and Optuna gives:
