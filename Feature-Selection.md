# 1. Selecting $k$ Best Features

## 1.1 Logistic regression

We use `SelectKBest` in `sklearn`.
We first use logistic regression to see how many features are sufficient, using the entire train set as training data and the dev set as the test set.

| $k$  | Accuracy |
|------|----------|
| 1024 | 52.4%    |
| 512  | 51.9%    |
| 256  | 50.7%    |
| 128  | 49.1%    |
| 64   | 45.7%    |
| 32   | 44.5%    |
| 16   | 44.0%    |
| 8    | 42.5%    |
| 4    | 42.5%    |
| 2    | 40.7%    |

There is a noticeable decrease in accuracy when going from 128 features to 64 features, so using 128 (or more) features seems like a good idea. 

## 1.2 FNN with one layer

### 1.2.1 Tuning learning rate and $beta$

```python
search_space = {'lr': tune.grid_search([1e-1, 1e-2, 1e-3, 1e-4]),
                'beta1': tune.grid_search([0.8, 0.9, 0.99, 0.999]),
                'beta2': tune.grid_search([0.9, 0.99, 0.999, 0.9999]),
                'batch_size': 32,
                'n_neurons1': 66, # mean of input and output
                'dropout_p1': 0,
                'weight_decay': 0,
                'max_num_epochs': 200,
                }
```
Best config: {'lr': 0.001, 'beta1': 0.999, 'beta2': 0.999, 'batch_size': 32, 'n_neurons1': 66, 'dropout_p1': 0, 'weight_decay': 0, 'max_num_epochs': 200}
Best accuracy: 0.5663026521060842
Epochs: 21

Narrower search with
```python
search_space = {'lr': tune.grid_search([0.001, 0.005, 0.0005]),
                'beta1': tune.grid_search([0.999, 0.9995, 0.995]),
                'beta2': tune.grid_search([0.999, 0.9995, 0.995])
                }
```
Best config: {'lr': 0.001, 'beta1': 0.995, 'beta2': 0.999, 'batch_size': 32, 'n_neurons1': 66, 'dropout_p1': 0, 'weight_decay': 0, 'max_num_epochs': 200}
Best accuracy: 0.5694227769110765
Epochs: 8

Searching only $\beta_1$
```python
search_space = {'lr': 0.001,
                'beta1': tune.grid_search([0.99, 0.9925, 0.995]),
                'beta2': 0.999
                }
```
Best config: {'lr': 0.001, 'beta1': 0.99, 'beta2': 0.999, 'batch_size': 32, 'n_neurons1': 66, 'dropout_p1': 0, 'weight_decay': 0, 'max_num_epochs': 200}
Best accuracy: 0.5647425897035881
Epochs: 4

Without Ray Tune, $\beta_1 = 0.99$ gave 57.6% after 50 epochs, whereas $\beta_1 = 0.999$ gave 57.7% after 50 epochs.

### 1.2.2 Tuning batch size
```python
'batch_size': tune.grid_search([2048, 1024, 512, 256, 128, 64, 32, 16, 8])
```