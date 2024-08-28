# 1. FNN (Regular Classifcation)

We start with a network with a single layer of 512 neurons and a batch size of 32.

## 1.1. Learning Rate

Let $\gamma$ be the learning rate. Using 200 max epochs, we get:

learning rate | highest training acc | highest training acc epoch | highest val acc | highest val acc epoch | final training acc | final val acc
--|--|--|--|--|--|--
1e-2 | 1.000000 | 36  | 0.574103 | 3   | 1.000000 | 0.501560
1e-3 | 1.000000 | 47  | 0.582683 | 5   | 1.000000 | 0.501560
1e-4 | 0.867943 | 200 | 0.590484 | 18  | 0.867943 | 0.531201
1e-5 | 0.604792 | 194 | 0.585803 | 178 | 0.604654 | 0.580343
1e-6 | 0.501515 | 200 | 0.510140 | 197 | 0.501515 | 0.508580

Using 500 max epochs, we get:

learning rate | epochs for 60% training accuracy | epochs for 65% training accuracy | epochs for 70% training accuracy | highest validation accuracy | highest validation accuracy epoch
--|--|--|--|--|--
1e-3 | 5  | 10 | 15 | 0.582683 | 5
1e-4 | 20 | 53 | 93 | 0.590484 | 18
1e-5 | 170 | 472 | N/A | 0.585803 | 178
1e-6 | N/A | N/A | N/A | 0.567083 | 462

We will try 100 samples in the search space
```python
tune.loguniform(1e-5, 1e-3)
```
using ASHA and Optuna. We get:
min number of epochs | max number of epochs | $\gamma$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 100 | 0.0001461954135540104 | 0.948895 | 12

Let us try the same search space, but with 1e-4 as the initial trial for Optuna.

min number of epochs | max number of epochs | $\gamma$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--
10 | 100 | 0.0001499597117704908  | 0.948874 | 12
10 | 50  | 0.00016378414659533541 | 0.947899 | 12
10 | 20  | 9.925589298231222e-05  | 0.947962 | 23

We achieve the lowest validation loss of 0.947899 when $\gamma = 1.6378414659533541e-4.$

## 1.2. Betas

We will try 200 samples in the search space
```python
'alpha1': tune.loguniform(1.00e-2, 1.58e-1),
'alpha2': tune.loguniform(1e-4, 1.58e-2)
```
We get:
min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
10 | 20 | 0.03771138059966797 | 0.0007280009738928244 | 0.949080 | 14
10 | 50 | 0.03771138059966797 | 0.0007280009738928244 | 0.949080 | 14

With initial settings of $\alpha_1 = 10^{-1},\ \alpha_2=10^{-3},$ we get:

min number of epochs | max number of epochs | $\alpha_1$ | $\alpha_2$ | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
2  | 15 | 0.1 | 0.001                                  | 0.947899 | 12
2  | 20 | 0.09648404359008207 | 0.0001512561755725985  | 0.947973 | 12
10 | 20 | 0.06836404087378949 | 0.00042571825825050763 | 0.948756 | 12

We achieve the lowest validation loss of 0.947899 when $\alpha_1 = 0.1$ and $\alpha_2 = 0.001.$

## 1.3. Batch Size

Using a grid search, the best batch size is 32.

## 1.4. Neurons

### 1.4.1. One Layer

We will try 100 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024)
```
We get:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
2  | 15 | 275 | 0.948741 | 16
2  | 20 | 485 | 0.947427 | 12
2  | 30 | 908 | 0.948322 | 10
10 | 15 | 319 | 0.946605 | 16
10 | 20 | 223 | 0.947074 | 21

The best result is 319 neurons, which has the lowest validation loss of 0.946605.

### 1.4.2. Two Layers

We will try 200 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024),
'n_neurons2': tune.lograndint(10, 1024)
```
We get:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
2  | 80 | 391, 1017 | 0.947412
10 | 80 | 275, 69   | 0.946882
50 | 80 | 12, 10    | 0.941638 | 90

It seems like a lower validation loss is achieved with a fewer number of neurons. If we do a grid search with 5 to 20 neurons in each layer, we get that the best result is using 19 and 11 neurons, which has the lowest validation loss of 0.939912 at 78 epochs.

### 1.4.3. Three Layers

We will try 400 samples in the search space
```python
'n_neurons1': tune.lograndint(10, 1024),
'n_neurons2': tune.lograndint(10, 1024),
'n_neurons3': tune.lograndint(10, 1024)
```
We get:

min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
50 | 100 | 14, 11, 12 | 0.946344 | 76

If we restrict ourselves to a smaller number of neurons using the search space
```python
'n_neurons1': tune.randint(10, 21),
'n_neurons2': tune.randint(10, 21),
'n_neurons3': tune.randint(10, 21)
```
we get:
min number of epochs | max number of epochs | neurons | lowest validation loss | lowest val loss epoch
--|--|--|--|--
50 | 100 | 14, 12, 10 | 0.949088 | 76

The best result is using 14, 11, and 12 neurons, which has the lowest validation loss of 0.946344.

### 1.4.4. Best Neuron Configuration

Overall, the best neuron configuration is 19 and 11 neurons, which has a lowest validation loss of 0.939912 at 78 epochs.

## 1.5. Dropout and Regularization

### 1.5.1. Input Dropout and Hidden Layer Dropout

We will try 400 samples in the search space

```python
'weight_decay': 0,
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | input dropout | drop 1 | drop 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--
50 | 100 | 0.24303164896095253 | 0.01768224191826315 | 0.0005341655192253022 | 0.939270 | 78

### 1.5.2. Hidden Layer Dropout

We will try 200 samples in the search space

```python
'weight_decay': 0,
'input_dropout': 0,
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | drop 1 | drop 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--
50 | 100 | 0.11035724421151127 | 0.0011996332677249159 | 0.940961 | 78

### 1.5.3. Regularization and Hidden Layer Dropout

We will try 400 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'input_dropout': 0,
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | weight decay | drop 1 | drop 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--
50 | 100 | 1.9337013753825666e-09 | 0.10348545465357045 | 0.002161958570701503 | 0.940309 | 78

### 1.5.3. Regularization and Dropout

We will try 800 samples in the search space
```python
'weight_decay': tune.loguniform(1e-10, 1e-1),
'input_dropout': tune.uniform(0,1),
'dropout_p1': tune.uniform(0,1),
'dropout_p2': tune.uniform(0,1),
```
We get:
min number of epochs | max number of epochs | weight decay | input drop | drop 1 | drop 2 | lowest validation loss | lowest val loss epoch
--|--|--|--|--|--|--|--
50 | 100 | 3.960182618147928e-06 | 0.34377105455951146 | 0.04659125460472502 | 0.0004329360316262243 | 0.940780 | 93

### 1.5.4. Best Regularization and Dropout Config

The best regularization and dropout configuration is given by
* input dropout: 0.24303164896095253
* dropout 1: 0.01768224191826315
* dropout 2: 0.0005341655192253022
which results in the lowest validation loss of 0.939270 at 78 epochs

## 1.6. Overall Best Config

The best hyperparameters are:
* 'lr': 1.6378414659533541e-4,
* 'alpha1': 0.1,
* 'alpha2': 0.001,
* 'batch_size': 32,
* 'n_neurons1': 19,
* 'n_neurons2': 11,
* 'weight_decay': 0,
* 'input_dropout': 0.24303164896095253,
* 'dropout_p1': 0.01768224191826315,
* 'dropout_p2': 0.0005341655192253022,

## 1.7. Result on Dev and Test Set

On the dev set, the lowest validation loss of 1.026978 happens after 93 epochs.

The following diagram graphs the training and validation loss over 200 epochs:

![image](images/fine_tuned/fine_tuned_dev_200.png)

We will terminate the training after 93 epochs and this will be our final model. The parameters for this model are stored in ``finetuned_regular.pt`` in the [``models``](https://github.com/dhk628/erdos-deeplearning-sentimentanalysis/tree/main/models) folder. Using this model on the test set, we get 0.569231 accuracy. The following is the confusion matrix on the test set:

![image](images/fine_tuned/test_cm.png)