We first use [GTE pre-trained model](https://huggingface.co/thenlper/gte-large).

# 1. FNN (Regular Classification)
We use feedforward neural networks (FNN) to conduct some preliminary investigation on the SST-5 dataset.
The train set has 8.5k samples, whereas GTE produces 1024-dimensional vectors, so it is expected that a dense neural network will quickly overfit.
We use [Ray Tune](https://docs.ray.io/en/latest/tune/index.html) for hyperparameter tuning.
When needed, we also use [Asynchronous Successive Halving Algorithm](https://arxiv.org/abs/1810.05934) (ASHA) to early terminate bad trials and [Optuna](https://optuna.org/) to automate the hyperparameter search. Both of these are provided in Ray Tune  ([ASHA API](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.AsyncHyperBandScheduler.html) and [Optuna API](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.search.optuna.OptunaSearch.html)). When using Ray Tune, we need to specify the minimum and maximum number of epochs, so there are also hyperparameters under our control.

For hyperparameter tuning, we further split the training data into a 85/15 split for validation.

To first choose the optimizer, we use a FNN with one layer with
* learning rate = 1e-3;
* batch size = 32;
* 512 neurons.

We will use cross-entropy as the loss function.

## 1.1. Optimizer

We only compare the Adam optimizer and the stochastic gradient descent (SGD) optimizer with Nesterov momentum = 0.9, as these are two of the most used optimizers. The Adam optimizer gave a 59.8% accuracy in 10 epochs, whereas the SGD optimizer had a 56.5% accuracy even after 200 epochs. Therefore, we will henceforth use the Adam optimizer.

## 1.2. Learning Rate

Let $\gamma$ be the learning rate. Using 100 maximum epochs, we get the following table for different values of $\gamma.$
learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-1 | 0.562793 | 73  | 0.544462 | 2  | 0.558248 | 0.473479
1e-2 | 0.998210 | 100 | 0.571763 | 4  | 0.998210 | 0.485179
1e-3 | 1.000000 | 89  | 0.583463 | 4  | 1.000000 | 0.506240
1e-4 | 0.642523 | 100 | 0.590484 | 13 | 0.642523 | 0.556162
1e-5 | 0.558799 | 98  | 0.570203 | 98 | 0.556596 | 0.568643

When $\gamma = 10^{-1},$ the training accuracy does not converge. For the other learning rates, the model is overfitting on the training data. It may be beneficial to use a smaller learning rate, so that the overfitting does not happen too quickly.

Choosing smaller learning rates and using 500 maximum epochs, we get:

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
We will try 100 samples with a minimum of 10 epochs, and both ASHA and Optuna will try to minimize the validation loss. We get a learning rate of 6.824866440447709e-05, and the highest validation accuracy is 0.595164 at 23 epochs. The lowest validation loss is 0.970712 at 47 epochs. With this learning rate, a training accuracy of 60% is achieved at 62 epochs. 

We get the following graphs for the training/validation losses/accuracies:

![image](images/original/fnn_lr_final_loss.png)

![image](images/original/fnn_lr_final_acc.png)

In all trials, the validation loss (resp. accuracy) is lower (resp. higher) than the training loss (resp. accuracy) in the early epochs. Indeed, when the validation accuracy hits its maximum value, the training accuracy is lower. This may indicate that our randomly selected validation set may be somehow "easier" compared to the entire dataset. This also complicates when the training should be stopped.

## 1.3. Betas in Adam Optimizer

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
This gives:
min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 50  | 0.07932030585590524 | 0.00041975144684777547 | 0.970990 | 40
10 | 100 | 0.09521925072671004 | 0.00011113600617829801 | 0.970735 | 33

We can make Optuna use the initial setting $\alpha_1 = 0.1$ and $\alpha_2 = 0.01$ via
```python
points_to_evaluate=[{'alpha1': 1e-1, 'alpha2': 1e-2}]
```
This gives:
min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 50  | 0.07402311981133446 | 0.0004645611769092363 | 0.970829 | 40  
10 | 100 | 0.0992149539399679  | 0.0003489351818378063 | 0.970986 | 33

Overall, the best values are $\alpha_1 = 0.1$ and $\alpha_2 = 0.01,$ which result in the lowest validation loss of 0.970527.

## 1.4. Tuning Batch Size

For the batch size, we will do a manual grid search in the search space {1024, 512, 256, 128, 64, 32, 16}

batch size | lowest validation loss | lowest val loss epoch
--|--|--
1024 | 0.970598 | 327
512  | 0.970113 | 195
256  | 0.970142 | 111
128  | 0.970102 | 78
64   | 0.970387 | 54
32   | 0.970986 | 33
16   | 0.971083 | 33

The best batch size is 128, which results in the lowest validation loss of 0.970102 at 78 epochs.

## 1.5. Tuning Number of Neurons

### 1.5.1. One Layer

We will tune the number of neurons using ASHA and Optuna. We will try 100 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024)
```
This gives:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10  | 100 | 275 | 0.970074 | 103
50  | 100 | 357 | 0.969158 | 92
100 | 200 | 133 | 0.969888 | 164

The best result is 92 neurons, which has a lowest validation loss of 0.969158 at 92 epochs.

### 1.5.2. Two Layers

We will try 200 samples in the search space 
```python
'n_neurons1': tune.lograndint(10, 1024),
'n_neurons2': tune.lograndint(10, 1024)
```
This gives:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10  | 100 | 247, 36 | 0.971614 | 111
50  | 100 | 709, 35 | 0.967698 | 78
100 | 200 | 122, 39 | 0.971639 | 149

The best result is 247 and 36 neurons, which has a lowest validation loss of 0.971614 at 111 epochs.

### 1.6.3. Best Neuron Configuration

Overall, the best neuron configuration is 92 neurons, which has a lowest validation loss of 0.969158 at 92 epochs.

## 1.6. Tuning Dropout and Regularization

We will tune the the input layer dropout, hidden layer dropout, and regularization using ASHA and Optuna.

### 1.6.1. Input Dropout and Hidden Layer Dropout

We will try 200 samples in the search space
```python
'weight_decay': 0,
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | input dropout | drop 1 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10  | 100 | 0.09630719138687166  | 0.028077653519844134 | 0.969877 | 188
50  | 100 | 0.026289544581485136 | 0.006453374219829278 | 0.969352 | 188
100 | 200 | 0.025567524883525067 | 0.038714398999867    | 0.968938 | 188

The lowest validation loss achieved is 0.968938.

### 1.6.2. Hidden Layer Dropout

We will try 100 samples in the search space
```python
'weight_decay': 0,
'input_dropout': 0,
'dropout_p1': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | drop 1 | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10  | 100 | 0.02920522010344671  | 0.969095 | 213
50  | 100 | 0.029143519895261035 | 0.969003 | 223
100 | 200 | 0.05171131470285568  | 0.968674 | 223

The lowest validation loss achieved is 0.968674.

### 1.6.3. Regularization and Hidden Layer Dropout

We will try 200 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'input_dropout': 0,
'dropout_p1': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | weight decay | drop 1 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10  | 100 | 9.402132084151854e-07 | 0.0042033268181133395 | 0.969396 | 188
50  | 100 | 8.79767668843743e-07  | 0.030470236425742685  | 0.969198 | 188
100 | 200 | 3.635492029683528e-06 | 0.04924066174932384   | 0.968572 | 213

The lowest validation loss achieved is 0.968572.

### 1.6.4. Tuning Regularization, Input Dropout, and Hidden Layer Dropout

We will try 400 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | weight decay | input dropout | drop 1 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
100 | 200 | 2.0110265934663643e-05 | 1.9529269378041475e-05 | 0.0279952124346866 | 0.968790 | 213

### 1.6.5. Best Regularization and Dropout Configuration

Overall, we get the lowest validation loss of 0.968572 when the weight decay is 3.635492029683528e-06 and the hidden layer dropout is 0.04924066174932384.

## 1.7 Final Parameters

For convenience, we list the final parameters here:

* learning rate: 6.824866440447709e-05
* $\alpha_1$: 0.1
* $\alpha_2$: 0.01
* batch size: 128
* number of neurons: 92
* weight decay: 3.635492029683528e-06
* hidden layer dropout: 0.04924066174932384.

The lowest validation loss is 0.968572.

## 1.8 Result on Dev and Test Set

We now use the entire train dataset using the hyperparameters found above and test on the dev set.

The following diagram graphs the training and validation loss over 500 epochs:

![image](images/original/dev_500_loss.png)

The lowest validation loss occurs after around 100 epochs, after which the model overtrains.

The following diagram graphs the training and validation loss over 200 epochs:

![image](images/original/dev_200_loss.png)

Lowest validation loss is 1.050044 at epoch 116. Using an early stopper with delta=0.005 and patience=2, the training stops at epoch 150, and this will be our final model. The parameters for this model are stored in ``gte_regular.pt`` in the [``models``](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/tree/main/models) folder. The final validation accuracy is 0.528610.

Using this model on the test set, we get an accuracy of 0.562443. The following is the confusion matrix on the test set:

![image](images/original/test_cm.png)

# 2. FNN (Ordinal Classification and MSE)

To use ordinal classification, we one-hot encode the ratings as follows:
* 1: [0, 0, 0, 0]
* 2: [1, 0, 0, 0]
* 3: [1, 1, 0, 0]
* 4: [1, 1, 1, 0]
* 5: [1, 1, 1, 1]

The one-hot encodings can be converted back into ratings via the ``proba_to_label`` function in the ``CORAL`` package. [CORAL](https://doi.org/10.1016/j.patrec.2020.11.008) is a method for ordinal regression that addresses the rank inconsistency issue of other ordinal regression methods.

By using mean-squared error as our loss function, our model can hopefully learn that, for example, ratings 1 and 5 are "far apart." The procedure for hyperparameter tuning will be mostly identical to that from the previous section.

## 2.1. Learning Rate

Using 200 maximum epochs, we get:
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

Let us now use ASHA and Optuna with 100 samples in the search space
```python
tune.loguniform(1e-6, 1e-4)
```
We get:
min number of epochs | max number of epochs | $\gamma$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 500 | 3.4003933256295715e-05 | 0.087252 | 93
60 | 500 | 2.9922013287804104e-05 | 0.087300 | 108

The best learning rate is 3.4003933256295715e-05, which has the lowest validation loss of 0.087252 at 93 epochs.

## 2.2. Betas in Adam Optimizer

We will try 100 samples in the search space
```python
'alpha1': tune.loguniform(1.00e-2, 1.58e-1),
'alpha2': tune.loguniform(1e-4, 1e-2)
```
We get:
min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10  | 200 | 0.07344494001128585 | 0.000442504638714582 | 0.087183 | 94
100 | 200 | 0.05611061275688786 | 0.002235517644280481 | 0.087245 | 94

The best values are $\alpha_1 = 0.07344494001128585$ and $\alpha_2 = 0.000442504638714582,$ which gives the lowest validation loss of 0.087183 at 94 epochs.

## 2.3. Batch Size

For the batch size, we can again employ a grid search from {1024, 512, 256, 128, 64, 32, 16, 8}, and the best batch size is 64, which has the lowest validation loss of 0.087100 at 125 epochs.

## 2.4. Number of Neurons

### 2.4.1. One Layer

We will try 100 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024)
```
We get:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 275 | 0.086819 | 194
10 | 500 | 580 | 0.086869 | 125

Using 275 neurons gives the lowest validation loss of 0.086819.

### 2.4.2. Two Layers

We will try 200 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024),
'n_neurons2': tune.lograndint(10, 1024)
```
We get:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 247, 36  | 0.085231 | 188
10 | 500 | 384, 788 | 0.085158 | 64
60 | 200 | 10, 969  | 0.084525 | 188
60 | 500 | 160, 122 | 0.085019 | 145

Using 10 neurons in the first layer and 969 neurons in the second layer gives the lowest validation loss of 0.084525.

### 2.4.3. Three Layers

We will try 400 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024),
'n_neurons2': tune.lograndint(10, 1024),
'n_neurons3': tune.lograndint(10, 1024)
```
We get:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 247, 36, 27    | 0.085206 | 213
10 | 500 | 905, 1006, 148 | 0.085054 | 52
50 | 200 | 121, 10, 245   | 0.084684 | 145
50 | 500 | 350, 583, 315  | 0.085582 | 52

Using 121, 10, and 245 gives the lowest validation loss of 0.084684.

### 2.4.4. Best Neuron Configuration

We achieve the lowest validation loss of 0.084525 when there are two layers with 10 and 969 neurons.

## 2.4. Dropout and Regularization

We will tune the input dropout layer, the two hidden layer dropouts, and regularization.

### 2.4.1. Tuning All Four

We will try 800 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:

min number of epochs | max number of epochs | regularization | input dropout | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--|--
10 | 200 | 2.1226723270072653e-10 | 0.24793818983893895 | 0.026378111443444645 | 0.11331505085244298   | 0.083271 | 345
10 | 500 | 6.904273397215365e-06 | 0.18517303659457787 | 0.028157294351291273 | 0.0019487316677857455 | 0.083605 | 343

The lowest validation loss achieved is 0.083271.

### 2.4.2. Tuning Only Regularization

We will try 100 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
```
We get:

min number of epochs | max number of epochs | regularization | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 200 | 3.760572921733356e-08 | 0.084591 | 188
10 | 500 | 6.169063238171836e-06 | 0.085015 | 167

The lowest validation loss achieved is 0.084591.

### 2.4.3. Tuning Only Dropout

We will try 400 samples in the search space
```python
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:

min number of epochs | max number of epochs | input dropout | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--
10 | 200 | 0.11410940548728382 | 0.020147440266249934 | 0.0013106515226772378 | 0.083904 | 223
10 | 500 | 0.3924090355094955 | 0.020485448920360944 | 0.047211967470351494 | 0.083202 | 429
10 | 700 | 0.42577326992061393 | 0.02274553556681143 | 0.14641502389089697  | 0.083225 | 477

The lowest validation loss achieved is 0.083202.

### 2.4.4. Tuning Only Hidden Layer Dropout

We will try 200 samples in the search space
```python
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:

min number of epochs | max number of epochs | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 200 | 0.04079526509070498 | 0.3040934780851503  | 0.084056 | 205
10 | 500 | 0.022537681739611393 | 0.6320074930035438 | 0.084863 | 213

The lowest validation loss achieved is 0.084056.

### 2.4.5. Tuning Regularization and Hidden Layer Dropout

We will try 400 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:

min number of epochs | max number of epochs | regularization | dropout 1 | dropout 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--
10 | 200 | 0.0003947566873605048 | 0.09672540823180932 | 0.14465565219379203 | 0.085052 | 460
10 | 500 | 7.848816224059121e-09 | 0.017982190397374538 | 0.08531847450130656 | 0.084787 | 176

The lowest validation loss achieved is 0.084787.

### 2.4.6. Best Regularization and Dropout Configuration

We achieve the lowest validation loss of 0.083202 when we do not use regularization and use the following dropouts:
* input dropout: 0.3924090355094955
* dropout 1: 0.020485448920360944
* dropout 2: 0.047211967470351494
In that case, the lowest validation loss is 0.083202.

## 2.5. Final Parameters

The best hyperparameters are:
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
which gives the lowest validation loss of 0.083202.

## 2.6. Result on Dev and Test Set

We now use the entire train dataset using the hyperparameters found above and test on the dev set.

The following diagram graphs the training and validation loss over 500 epochs:

![image](images/original_coral/mse_dev_500_loss.png)

The lowest validation loss of 0.092018 happens at 180 epochs. The validation loss after 500 epochs is 0.092943.

The following diagram graphs the training and validation loss over 200 epochs:

![image](images/original_coral/mse_dev_200_loss.png)

Using an early stopper with delta=0.001 and patience=2, the training stops at epoch 185, and this will be our final model. The parameters for this model are stored in ``gte_ordinal_mse.pt`` in the [``models``](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/tree/main/models) folder. The final validation accuracy is 0.525886.

Using this model on the test set, we get an accuracy of 0.558824. The following is the confusion matrix on the test set:

![image](images/original_coral/test_cm.png)

# 3. Summary

We do not get very good results when training a FNN on the original data, possibly due to the severe overfitting. We can try to lessen the overfitting problem by feature reduction or data augmentation. We could also improve the vectorization itself by fine-tuning the sentence transformer.

Note that although ordinal regression with MSE gave a lower accuracy than regular classification, there are other frameworks that we can try in the future: we could use the CORAL loss function or the [CORN](https://arxiv.org/abs/2111.08851) framework.