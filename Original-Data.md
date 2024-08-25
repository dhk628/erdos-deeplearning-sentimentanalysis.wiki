# 1. FNN with One Layer (Regular Classification)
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

Let us do a narrower search for $10^{-6} < \gamma < 10^{-3}.$ We terminate the training when the training accuracy reaches 70%. The coefficients below are powers of $10^{\frac{1}{5}}.$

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
We will try 100 samples with a minimum of 10 epochs, and both ASHA and Optuna will try to minimize the validation loss. We get a learning rate of 6.824866440447709e-05, and the highest validation accuracy is 0.595164 at 23 epochs. The lowest learning rate is 0.970712 at 47 epochs. With this learning rate, a training accuracy of 60% is achieved at 62 epochs. 

We get the following graphs for the training/validation losses/accuracies:

![image](images/original/fnn_lr_final_loss.png)

![image](images/original/fnn_lr_final_acc.png)

In all trials, the validation loss (resp. accuracy) is lower (resp. higher) than the training loss (resp. accuracy) in the early epochs. Indeed, when the validation accuracy hits its maximum value, the training accuracy is lower. This may indicate that our randomly selected validation set may be somehow "easier" compared to the entire dataset. This also complicates when the training should be stopped.

## 1.3. Tuning Betas in Adam Optimizer

Let $\alpha_i = 1 - \beta_i$ for $i = 1,2.$ The default values in PyTorch are $\alpha_1 = 0.,1$ and $\alpha_2 = 0.001$ We test out different values of $\alpha_i$ using the learning rate from above and with 100 maximum epochs.

$\alpha_1$ | $\alpha_2$ | epochs for 60% training accuracy | lowest validation loss | lowest validation loss epoch
--|--|--|--|--
1.58e-1 | 1e-2 | 66 | 0.970530 | 47
1.58e-1 | 1e-3 | 61 | 0.970729 | 47
1.58e-1 | 1e-4 | 54 | 0.970567 | 33
1.00e-1 | 1e-2 | 65 | 0.970527 | 47
1.00e-1 | 1e-3 | 62 | 0.970712 | 47
1.00e-1 | 1e-4 | 56 | 0.970835 | 33
1.00e-2 | 1e-2 | 71 | 0.970941 | 51
1.00e-2 | 1e-3 | 70 | 0.970894 | 51
1.00e-2 | 1e-4 | 65 | 0.971253 | 51

This simple grid search shows that the values $\alpha_1 = 0.1$ and $\alpha_2 = 0.01$ result in the lowest validation loss of 0.970527. Let us see if ASHA and Optuna give different results. We will try 200 samples in the search space 
```python
'alpha1': tune.loguniform(1.00e-2, 1.58e-1),
'alpha2': tune.loguniform(1e-4, 1e-2)
```
min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 50  | 0.07932030585590524 | 0.00041975144684777547 | 0.970990 | 40
10 | 100 | 0.09521925072671004 | 0.00011113600617829801 | 0.970735 | 33

We can make Optuna use the initial setting $\alpha_1 = 0.1$ and $\alpha_2 = 0.01.$

min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 50  | 0.07402311981133446 | 0.0004645611769092363 | 0.970829 | 40  
10 | 100 | 0.0992149539399679  | 0.0003489351818378063 | 0.970986 | 33

Overall, the best values are $\alpha_1 = 0.1$ and $\alpha_2 = 0.01,$ which result in the lowest validation loss of 0.970527.

## 1.4. Tuning Batch Size

For the batch size, we will do a manual grid search in the search space {1024, 512, 256, 128, 64, 32, 16}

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

On the test set, we get an accuracy of 0.558371.

# 2. FNN (Ordinal Classification and MSE)

To use ordinal classification, we one-hot encode the ratings as follows:
* 1: [0, 0, 0, 0]
* 2: [1, 0, 0, 0]
* 3: [1, 1, 0, 0]
* 4: [1, 1, 1, 0]
* 5: [1, 1, 1, 1]

## 2.1. Learning Rate

Using 200 max epochs, we get:
learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-1 | 0.548058 | 7   | 0.550702 | 7  | 0.498348 | 0.483619
1e-2 | 0.804737 | 187 | 0.577223 | 2  | 0.801708 | 0.496100
1e-3 | 1.000000 | 97  | 0.586583 | 12 | 1.000000 | 0.482839
1e-4 | 0.913798 | 200 | 0.582683 | 68 | 0.913798 | 0.553822

When $\gamma = 10^{-1}$ or $\gamma = 10^{-2},$ the training accuracy does not converge. For the other learning rates, the model is again overfitting on the training data.

Using 500 max epochs, we get:

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy | highest validation accuracy | highest validation accuracy epoch
--|--|--|--|--|--
1e-3 | 14  | 22  | 28  | 0.586583 | 12
1e-4 | 37  | 70  | 96  | 0.582683 | 68
1e-5 | 283 | N/A | N/A | 0.574883 | 391
1e-6 | N/A | N/A | N/A | 0.555382 | 499

Using ASHA and Optuna (100 samples)

```python
tune.loguniform(1e-6, 1e-4)
```
min number of epochs | max number of epochs | $\gamma$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 500 | 3.4003933256295715e-05 | 0.087252 | 93
60 | 500 | 2.9922013287804104e-05 | 0.087300 | 108

Winner: 3.4003933256295715e-05

Lowest validation loss @ epoch: 93, val_loss: 0.087252

## 2.2. Betas in Adam Optimizer

We will try 100 samples in the search space
```python
'alpha1': tune.loguniform(1.00e-2, 1.58e-1),
'alpha2': tune.loguniform(1e-4, 1e-2)
```
min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10  | 200 | 0.07344494001128585 | 0.000442504638714582 | 0.087183 | 94
100 | 200 | 0.05611061275688786 | 0.002235517644280481 | 0.087245 | 94

Winner: 'alpha1': 0.07344494001128585, 'alpha2': 0.000442504638714582

Lowest validation loss @ epoch: 94, val_loss: 0.087183

## 2.3. Batch Size

```python
'batch_size': tune.grid_search([1024, 512, 256, 128, 64, 32, 16, 8, 4])
```

Winner: 64

Lowest validation loss @ epoch: 125, val_loss: 0.087100

## 2.4. Number of Neurons

### 2.4.1. One Layer

```python
'n_neurons1': tune.lograndint(10, 1024)
```
We will try 100 samples.

min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 275 | 0.086819 | 194
10 | 500 | 580 | 0.086869 | 125

Winner: 275 (0.086819)


### 2.4.2. Two Layers

We will try 200 samples.

```python
'n_neurons1': tune.lograndint(10, 1024)
'n_neurons2': tune.lograndint(10, 1024)
```

min number of epochs | max number of epochs | neurons 1 | neurons 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 200 | 247 | 36  | 0.085231 | 188
10 | 500 | 384 | 788 | 0.085158 | 64
60 | 200 | 10  | 969 | 0.084525 | 188
60 | 500 | 160 | 122 | 0.085019 | 145

Winner: 10, 969 (0.084525)

### 2.4.3. Three Layers

We will try 400 samples.

min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 247, 36, 27    | 0.085206 | 213
10 | 500 | 905, 1006, 148 | 0.085054 | 52
50 | 200 | 121, 10, 245   | 0.084684 | 145
50 | 500 | 350, 583, 315  | 0.085582 | 52

Winner: 121, 10, 245 (0.084684)

### 2.4.4. Best Neuron Configuration

We achieve the lowest validation loss of 0.084525 when there are two layers with 10 and 969 neurons.

## 3.4. Dropout and Regularization

We will tune the input dropout layer, the two hidden layer dropouts, and regularization.

### 3.4.1. Tuning All Four

We will try 800 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```

min number of epochs | max number of epochs | regularization | input dropout | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--|--
10 | 200 | 2.1226723270072653e-10 | 0.24793818983893895 | 0.026378111443444645 | 0.11331505085244298   | 0.083271 | 345
10 | 500 | 6.904273397215365e-06 | 0.18517303659457787 | 0.028157294351291273 | 0.0019487316677857455 | 0.083605 | 343

Lowest validation loss: 0.083271

### 3.4.2. Tuning Only Regularization

We will try 100 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
```

min number of epochs | max number of epochs | regularization | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 3.760572921733356e-08 | 0.084591 | 188
10 | 500 | 6.169063238171836e-06 | 0.085015 | 167

Lowest validation loss: 0.084591

### 3.4.3. Tuning Only Dropout

We will try 400 samples in the search space
```python
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```

min number of epochs | max number of epochs | input dropout | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--
10 | 200 | 0.11410940548728382 | 0.020147440266249934 | 0.0013106515226772378 | 0.083904 | 223
10 | 500 | 0.3924090355094955 | 0.020485448920360944 | 0.047211967470351494 | 0.083202 | 429
10 | 700 | 0.42577326992061393 | 0.02274553556681143 | 0.14641502389089697  | 0.083225 | 477

Lowest validation loss: 0.083202

### 3.4.4. Tuning Only Hidden Layer Dropout

We will try 200 samples in the search space
```python
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```

min number of epochs | max number of epochs | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 200 | 0.04079526509070498 | 0.3040934780851503  | 0.084056 | 205
10 | 500 | 0.022537681739611393 | 0.6320074930035438 | 0.084863 | 213

Lowest validation loss: 0.084056

### 3.4.5. Tuning Regularization and Hidden Layer Dropout

We will try 400 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```

min number of epochs | max number of epochs | regularization | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--
10 | 200 | 0.0003947566873605048 | 0.09672540823180932 | 0.14465565219379203 | 0.085052 | 460
10 | 500 | 7.848816224059121e-09 | 0.017982190397374538 | 0.08531847450130656 | 0.084787 | 176

Lowest validation loss: 0.084787

### 3.4.6. Best Regularization and Dropout Configuration

We achieve the lowest validation loss of 0.083202 when we do not use regularization and use the following dropouts:
* input dropout: 0.3924090355094955
* dropout 1: 0.020485448920360944
* dropout 2: 0.047211967470351494

## 3.5. Final Parameters

* 'lr': 3.4003933256295715e-05,
* 'alpha1': 0.07344494001128585,
* 'alpha2': 0.000442504638714582,
* 'batch_size': 64,
* 'n_neurons1': 10,
* 'n_neurons2': 969,
* 'weight_decay': 0,
* 'input_dropout': 0.3924090355094955,
* 'dropout_p1': 0.020485448920360944,
* 'dropout_p2': 0.047211967470351494,

## 3.6. Result on Dev Set

We now use the entire train dataset using the hyperparameters found above and test on the dev set.

The following diagram graphs the training and validation loss over 500 epochs:

![image](images/original_coral/mse_dev_500_loss.png)

The lowest validation loss of 0.092018 happens at 180 epochs. The validation loss after 500 epochs is 0.092943.

The following diagram graphs the training and validation loss over 200 epochs:

![image](images/original_coral/mse_dev_200_loss.png)

Using an early stopper with delta=0.001 and patience=2, the training stops at epoch 185, and this will be our final model. The final validation accuracy is 0.525886.

On the test set, we get an accuracy of 0.558824