# 1. Selecting $k$ Best Features

We use `SelectKBest` in `sklearn`.
We use logistic regression to see how many features are sufficient, using the entire train set as training data and the dev set as the test set.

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

There is a noticeable decrease in accuracy when going from 128 features to 64 features, so using 128 (or more) features seems like a good idea. We will proceed with the best 128 features.

# 2. FNN with one layer

## 2.1. Tuning learning rate and $\beta$

### 2.1.1. Manual search

In a neural network with one layer with 66 neurons (the mean of the input and output layer sizes) and a batch size of 32, the following table shows the lowest training loss achieved in 10000 epochs, as well as the final training loss:

| learning rate | number of epochs for lowest training loss | lowest training loss | final training loss | number of epochs for highest validation accuracy | highest validation accuracy | final validation accuracy
|----------------|------------------|--|--|--|--|--|
| 1e-1 | 6965 | 1.010123 | 1.030493 | 535 | 0.558502 | 0.517941 |
| 1e-2 | 9869 | 0.056034 | 0.085493 | 13 | 0.578003 | 0.413417 |
| 1e-3 | 9967 | 0.064762  | 0.068022 | 52 | 0.578783 | 0.440718 |
| 1e-4 | 9999 | 0.569437 | 0.570139 | 373 | 0.578003 | 0.494540 |

A learning rate of 1e-1 is too high for the training loss to converge. Meanwhile, a learning rate of 1e-4 seems too low for the training loss to decrease quickly enough. In all three cases, the training loss at the epoch with the highest validation accuracy is around 0.99, which is quite high. The following graph, which shows the training loss and validation loss for 500 epochs when the learning rate is 1e-2, shows that we are severely overfitting. The tactic will therefore be to tune the optimizer so that the FNN can quickly increase the training accuracy, and tuning the architecture and regularization to minimize the overfitting.

![image](images/fnn_one_lr_1e-2_loss_500.png)

We also graph the training accuracy and validation accuracy.

![image](images/fnn_one_lr_1e-2_acc_500.png)

To see what a reasonable number of minimum number of epochs will be, let us see how many epochs it takes for the training accuracy to hit 70%.

| learning rate | number of epochs to reach 70% |
|---------------|------------------|
| 3e-2 | N/A
| 1e-2 | 69
| 3e-3 | 164
| 1e-3 | 447
| 3e-4 | 1550

It seems to make sense to search near 1e-2 for the learning rate.

| learning rate | number of epochs to reach 70% | training accuracy at 500 epochs
|--------|-----|--|
| 2.0e-2 | 164 | 0.737400 |
| 1.5e-2 | 85  | 0.797163 |
| 1.1e-2 | 75  | 0.827045 |
| 1.0e-2 | 69  | 0.871798 |
| 9.9e-3 | 71  | 0.866015 |
| 9.5e-3 | 79  | 0.853897 |
| 9.0e-3 | 77  | 0.861195 |

It seems like a learning rate of 1.0e-2 is the best choice.

Next, we will tune $\alpha_i = 1 - \beta_i.$

$\alpha_1$ | $\alpha_2$ | number of epochs to reach 70% | training accuracy at 500 epochs | number of epochs for highest validation accuracy | highest validation accuracy
--|--|--|--|--|--
0.2   | 0.1    | 77 | 0.806527 | 19 | 0.569423
0.2   | 0.01   | 72 | 0.849766 | 19 | 0.570983
0.2   | 0.001  | 68 | 0.853071 | 21 | 0.567083
0.2   | 0.0001 | 75 | 0.862159 | 14 | 0.570983
0.1   | 0.1    | 97 | 0.785872 | 14 | 0.570983
0.1   | 0.01   | 69 | 0.867530 | 12 | 0.571763
0.1   | 0.001  | 69 | 0.871798 | 13 | 0.578003
0.1   | 0.0001 | 74 | 0.867254 | 12 | 0.573323
0.01  | 0.1    | N/A | 0.564743 | 11 | 0.564743
0.01  | 0.01   | 145 | 0.735748 | 18 | 0.573323
0.01  | 0.001  | 141 | 0.751721 | 8  | 0.573323
0.01  | 0.0001 | 144 | 0.755577 | 17 | 0.570203

It seems like $\alpha_1 = 0.1$ and $\alpha_2 = 0.001$ is the best choice. We have the following graph for the accuracies and losses over 70 epochs:

![image](images/fnn_one_lr_1e-2_acc.png)

![image](images/fnn_one_lr_1e-2_loss.png)

### 2.1.1. ASHA and Optuna

#### Maximizing training accuracy

Let us see if ASHA and Optuna can make any improvements. We first do a random search of 100 samples in the following space:
```python
search_space = {
    'lr': tune.loguniform(1e-3, 1e-1),
    'alpha_1': tune.loguniform(1e-2, 0.2),
    'alpha_2': tune.loguniform(1e-4, 1e-2)
}
```
with Optuna using initial parameters:
```python
points_to_evaluate=[{'lr': 1e-2, 'alpha_1': 1e-1, 'alpha_2': 1e-3}]
```
We also set 60 to be the minimum number of epochs (for the training loss to be low enough) and 100 to be the maximum number of epochs (to reduce overfitting). Both ASHA and Optuna will be trying to maximize the training accuracy. The results are:

* $\gamma = 0.013976913548309735$
* $\alpha_1 = 0.1659465043551353$ 
* $\alpha_2 = 0.0003059717199206905$

$\gamma$ | $\alpha_1$ | $\alpha_2$ | number of epochs to reach 70% | training accuracy at 500 epochs | number of epochs for highest validation accuracy | highest validation accuracy
--|--|--|--|--|--|--
0.01 | 0.1   | 0.001  | 69 | 0.871798 | 13 | 0.578003
0.013976913548309735 | 0.1659465043551353 | 0.0003059717199206905 | 62 | 0.870972 | 15 | 0.572543

This configuration gives the following graphs:

![image](images/fnn_one_asha_alpha_acc.png)

![image](images/fnn_one_asha_alpha_loss.png)

#### Minimizing training loss

Let us see if minimizing the training loss, as opposed to maximizing the training accuracy, gives any improvements.

Running ASHA with the same conditions as above tells us that our initial setting of 

* $\gamma = 0.01$
* $\alpha_1 = 0.1$ 
* $\alpha_2 = 0.001$

was the best trial.