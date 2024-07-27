# 1. Feedforward Neural Network with One Layer (Regular Classification)
We use feedforward neural networks (FNN) to conduct some preliminary investigation on the SST-5 dataset.
The train set has 8.5k samples, whereas GTE produces 1024-dimensional vectors, so it is expected that a dense neural network will quickly overfit.
We use [Ray Tune](https://docs.ray.io/en/latest/tune/index.html) for hyperparameter tuning.
When needed, we also use [Asynchronous Successive Halving Algorithm](https://arxiv.org/abs/1810.05934) (ASHA) to early terminate bad trials and [Optuna](https://optuna.org/) to automate the hyperparameter search. Both of these are provided in Ray Tune  ([ASHA API](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.AsyncHyperBandScheduler.html) and [Optuna API](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.search.optuna.OptunaSearch.html)).

For hyperparameter tuning, we further split the training data into a 85/15 split for validation.

To first choose the optimizer, we use a FNN with one layer with
* learning rate = 1e-3
* batch size = 32
* 512 neurons

## 1.1. Tuning Optimizer

We only compare the Adam optimizer and the stochastic gradient descent (SGD) optimizer with Nesterov momentum = 0.9, as these are two of the most used optimizers. The Adam optimizer gave a 59.8% accuracy in 10 epochs, whereas the SGD optimizer had a 56.5% accuracy even after 200 epochs. Therefore, we will henceforth use the Adam optimizer.

## 1.2. Tuning Learning Rate

Let $\gamma$ be the learning rate. Using 100 max epochs, we get:
learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-1 | 0.562793 | 73  | 0.544462 | 2  | 0.558248 | 0.473479
1e-2 | 0.998210 | 100 | 0.571763 | 4  | 0.998210 | 0.485179
1e-3 | 1.000000 | 89  | 0.583463 | 4  | 1.000000 | 0.506240
1e-4 | 0.642523 | 100 | 0.590484 | 13 | 0.642523 | 0.556162
1e-5 | 0.558799 | 98  | 0.570203 | 98 | 0.556596 | 0.568643

When $\gamma = 10^{-1},$ the training accuracy does not converge. For the other learning rates, the model is overfitting on the training data. It may be beneficial to use a smaller learning rate, so that the overfitting does not happen too quickly.

Choosing smaller learning rates and using 500 max epochs, we get:

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy | highest validation accuracy | highest validation accuracy epoch
--|--|--|--|--|--
1e-4 | 45  | 117 | 183 | 0.590484 | 13
1e-5 | 361 | N/A | N/A | 0.590484 | 155
1e-6 | N/A | N/A | N/A | 0.549922 | 492

Let us do a narrower search for $10^{3} < \gamma < 10^{-6}.$ We terminate the training when the training accuracy reaches 70%. The coefficients below are powers of $10^{\frac{1}{5}}.$

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy | highest validation accuracy | highest validation accuracy epoch
--|--|--|--|--|--
6.31e-4 | 15  | 33  | 44  | 0.587363 | 6
3.98e-4 | 19  | 42  | 61  | 0.589704 | 6
2.51e-4 | 22  | 59  | 87  | 0.586583 | 9
1.58e-4 | 31  | 78  | 121 | 0.588924 | 13
1.00e-4 | 45  | 117 | 183 | 0.590484 | 13
6.31e-5 | 64  | 169 | 282 | 0.590484 | 23
3.98e-5 | 100 | 254 | 435 | 0.589704 | 37
2.51e-5 | 146 | 396 | N/A | 0.589704 | 86
1.58e-5 | 237 | N/A | N/A | 0.589704 | 85
1.00e-5 | 361 | N/A | N/A | 0.590484 | 155
6.31e-6 | N/A | N/A | N/A | 0.588924 | 234

The highest validation accuracies of 0.590484 are achieved when the learning rate is 1.00e-4, 6.31e-5, or 1.00e-5.

Let us use ASHA and Optuna to search for the best learning rate in the search space 
```python
tune.loguniform(6.31e-6, 1.58e-4)
```
We will try 100 samples with a minimum of 10 epochs, and both ASHA and Optuna will try to minimize the validation loss. We get a learning rate of 6.824866440447709e-05, and the highest validation accuracy is 0.595164 at 23 epochs. With this learning rate, a training accuracy of 60% is achieved at 62 epochs.

We get the following graphs for the training/validation losses/accuracies:

![image](images/original/fnn_lr_final_loss.png)

![image](images/original/fnn_lr_final_acc.png)

In all trials, the validation loss (resp. accuracy) is lower (resp. higher) than the training loss (resp. accuracy) in the early epochs. Indeed, when the validation accuracy hits its maximum value, the training accuracy is lower. This may indicate that our randomly selected validation set may be somehow "easier" compared to the entire dataset. This also complicates when the training should be stopped.

## 1.3. Tuning Betas in Adam Optimizer

Let $\alpha_i = 1 - \beta_i$ for $i = 1,2.$ The default values in PyTorch are $\alpha_1 = 0.,1$ and $\alpha_2 = 0.001$ We test out different values of $\alpha_i$ using the learning rate from above and with 100 maximum epochs.

$\alpha_1$ | $\alpha_2$ | epochs for 60% training accuracy | highest validation accuracy | highest validation accuracy epoch
--|--|--|--|--
1.58e-1 | 1e-2 | 66 | 0.588144 | 26
1.58e-1 | 1e-3 | 61 | 0.588924 | 21
1.58e-1 | 1e-4 | 54 | 0.592044 | 21
1.00e-1 | 1e-2 | 65 | 0.589704 | 23
1.00e-1 | 1e-3 | 62 | 0.595164 | 23
1.00e-1 | 1e-4 | 56 | 0.591264 | 23
1.00e-2 | 1e-2 | 71 | 0.589704 | 52
1.00e-2 | 1e-3 | 70 | 0.588924 | 49
1.00e-2 | 1e-4 | 65 | 0.591264 | 26

This simple grid search shows that the default values result in the highest validation accuracy. Let us see if ASHA and Optuna give different results. We will try 100 samples in the search space 
```python
'alpha1': tune.loguniform(1.00e-2, 1.58e-1),
'alpha2': tune.loguniform(1e-4, 1e-2)
```
It gives $\alpha_1 = 0.07344494001128585$ and $\alpha_2 = 0.000442504638714582.$ With these parameters, the highest validation accuracy is 0.592824 and a 60% training accuracy is achieved in 59 epochs. Note that the accuracy is lower than the default settings, but this is most likely caused by ASHA and Optuna trying to minimize the validation loss (as opposed to maximizing the validation accuracy).

## 1.4. Tuning Batch Size

For the batch size, we will do a grid search with ASHA using
```python
'batch_size': tune.grid_search([1024, 512, 256, 128, 64, 32, 16, 8, 4])
```
The result is a batch size of 128.

## 1.5. Tuning Number of Neurons

We will tune the number of neurons using ASHA and Optuna. We will try 100 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024)
```
We should also change the maximum number of epochs, as using fewer neurons will require more epochs. When 10 neurons are used, the lowest validation loss occurs at around 500 epochs, so we will use this as the maximum. We get 730 neurons, which has a lowest validation loss of 0.969629 at 64 epochs.

## 1.6. Tuning Dropout and Regularization

We will tune the the input layer dropout, hidden layer dropout, and regularization using ASHA and Optuna.

### 1.6.1 Tuning All Three

We will try 500 samples in the search space.
```python
'weight_decay': tune.loguniform(1e-10, 1e-1)
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
```
We will use different values for max epochs as dropout and regularization may make the model require more epochs.

Using 100 max epochs, we get:
```python
'weight_decay': 7.105399104365722e-06,
'input_dropout': 0.07982478972317777,
'dropout_p1': 0.22514805092457635,
```
Lowest validation loss @ epoch: 150, val_loss: 0.969729

Using 200 max epochs, we get:
```python
'weight_decay': 4.461930150513e-10,
'input_dropout': 0.15585825432243816,
'dropout_p1': 0.06179258545538677,
```
Lowest validation loss @ epoch: 113, val_loss: 0.970425

Using 60 min, 200 max epochs:
```python
'weight_decay': 4.418152970603916e-05,
'input_dropout': 0.01612920669501683,
'dropout_p1': 0.7234163581899548,
```
Lowest validation loss @ epoch: 364, val_loss: 0.969591

Using 60 min, 500 max epochs:
```python
'weight_decay': 7.046332113490661e-07,
'input_dropout': 0.28989678133575003,
'dropout_p1': 0.22498026201894528,
```
Lowest validation loss @ epoch: 170, val_loss: 0.970653

### 1.6.2 Tuning Hidden Layer Dropout and Regularization

Let us see what happens if we do not use any input dropout.

Using 60 min, 200 max epochs:
```python
'weight_decay': 9.759987185620835e-06,
'dropout_p1': 0.3889505741231446,
```
Lowest validation loss @ epoch: 158, val_loss: 0.968944

### 1.6.3 Tuning Hidden Layer Dropout

Let us see what happens if we do not use any input dropout or regularization.

Using 60 min, 200 max epochs:

```python
'dropout_p1': 0.3921175181941505,
```
Lowest validation loss @ epoch: 158, val_loss: 0.968946

### 1.6.4 Tuning Regularization

Let us see what happens if we do not use any dropout.

'weight_decay': 1.0191951992260768e-08, 

Lowest validation loss @ epoch: 111, val_loss: 0.970299

### 1.6.5 Best Dropout and Regularization Condiguration

After the above testing, the configuration with the lowest validation loss is
```python
'weight_decay': 9.759987185620835e-06,
'dropout_p1': 0.3889505741231446,
```

## 1.6 Final Parameters

For convenience, we list the final parameters here:

* learning rate: 6.824866440447709e-05
* $\alpha_1$: 0.07344494001128585,
* $\alpha_2$: 0.000442504638714582,
* batch size: 128,
* number of neurons: 251,
* weight decay: 9.759987185620835e-06,
* hidden layer dropout: 0.3889505741231446,

## 1.7 Result on Dev Set

We now use the entire train dataset using the hyperparameters found above and test on the dev set.

The following diagram graphs the training and validation loss over 500 epochs:

![image](images/original/dev_500_loss.png)

The lowest validation loss occurs after around 100 epochs, after which the model overtrains.

The following diagram graphs the training and validation loss over 200 epochs:

![image](images/original/dev_200_loss.png)

Lowest validation loss is 1.047818 at epoch 116. Using an early stopper with delta=0.05 and patience=2, the training stops at epoch 129, and this will be our final model. The final validation accuracy is 0.532243

On the test set, we get an accuracy of 0.558371

# 2. FNN with One Layer (Ordinal Classification with CORAL)

To use ordinal classification, we one-hot encode the ratings as follows:
* 1: [0, 0, 0, 0]
* 2: [1, 0, 0, 0]
* 3: [1, 1, 0, 0]
* 4: [1, 1, 1, 0]
* 5: [1, 1, 1, 1]

## 2.1. Loss Function

When using CORAL, we can use either mean squared error (MSE) or CORAL loss. To choose the loss function, let us first use the default settings

* learning rate = 6.824866440447709e-05
* batch size = 32
* 512 neurons

Note that here, we are using the learning rate from the above section, although we will still tune the learning rate later.

Using MSE, we get:

![image](images/original_coral/mse_initial_loss.png)

Using CORAL loss, we get:

