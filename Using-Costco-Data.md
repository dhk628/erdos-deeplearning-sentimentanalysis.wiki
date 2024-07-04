# FNN with One Hidden Layer
We use a FNN with one hidden layer with 16 neurons with the following settings:
* Optimizer = Adam
* Batch size = 64
* Max number of epochs = 100

## Learning rate
We then tune the learning rate and $\beta$ using the following settings:
* 'lr': tune.grid_search([1e-4, 1e-3, 1e-2, 1e-1])
* 'beta1': tune.grid_search([0.8, 0.9, 0.99, 0.999])
* 'beta2': tune.grid_search([0.9, 0.99, 0.999, 0.9999])

We got the following result as the best config:
* lr = 0.0001
* $\beta_1$ = 0.9
* $\beta_2$ = 0.9999

with an accuracy of 53.4% after 11 epochs.

## Batch size
'batch_size': tune.grid_search([2048, 1024, 512, 256, 128, 64, 32, 16, 8])

This gives the following result:


| batch_size | acc      | loss    | iter | total time (s) |
|------------|----------|---------|------|----------------|
| 2048       | 0.528987 | 1.05703 | 11   | 87.4492        |
| 1024       | 0.532757 | 1.04647 | 11   | 89.0366        |
| 512        | 0.533147 | 1.0413  | 11   | 89.6645        |
| 256        | 0.533537 | 1.03833 | 11   | 114.916        |
| 128        | 0.532952 | 1.03378 | 11   | 161.121        |
| 64         | 0.534252 | 1.03174 | 11   | 263.36         |
| 32         | 0.535357 | 1.02818 | 11   | 469.696        |
| 16         | 0.535162 | 1.02857 | 11   | 898.994        |
| 8          | 0.535682 | 1.03114 | 11   | 1555.02        |


Batch size = 8 gives the best accuracy, but in the interest of running time, we will use batch size = 512, as there does not seem to be a meaningful difference.

## Number of neurons
We use search space 'n_neurons1': tune.lograndint(1, 2048) and Optuna (200 trials).
This gives the following results:
* Best config: {'n_neurons1': 1953}
* Accuracy: 0.5402963733264006
* Epochs: 8