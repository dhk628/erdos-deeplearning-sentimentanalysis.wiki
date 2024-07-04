# 2.1 Feedforward Neural Network with Regular Classification
## 2.1.1 One hidden layer 
We use feedforward neural networks (FNN) to conduct some preliminary investigation on the SST-5 dataset.
The train set has 8.5k samples, whereas GTE produces 1024-dimensional vectors, so it is expected that a dense neural network will quickly overfit.
We use [Ray Tune](https://docs.ray.io/en/latest/tune/index.html) for hyperparameter tuning.
When needed, we also use [Asynchronous Successive Halving Algorithm](https://arxiv.org/abs/1810.05934) (ASHA) to early terminate bad trials and [Optuna](https://optuna.org/) to automate the hyperparameter search. Both of these are provided in Ray Tune  ([ASHA API](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.AsyncHyperBandScheduler.html) and [Optuna API](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.search.optuna.OptunaSearch.html)).

For hyperparameter tuning, we further split the training data into a 85/15 split for validation.

To first choose the optimizer, we use a FNN with one layer with
* learning rate = 0.01
* batch size = 32
* 16 neurons

We only compare the Adam optimizer and the stochastic gradient descent (SGD) optimizer with Nesterov momentum = 0.9, as these are two of the most used optimizers. The Adam optimizer gave a 58.3% accuracy in 20 epochs, whereas the SGD optimizer had a 57.8% accuracy even after 200 epochs. Therefore, we will henceforth use the Adam optimizer.

## 2.1.2 Two hidden layers

# 2.2 FNN with Ordinal Classification

To use ordinal classification, we one-hot encode the ratings as follows:
* 1: [0, 0, 0, 0]
* 2: [1, 0, 0, 0]
* 3: [1, 1, 0, 0]
* 4: [1, 1, 1, 0]
* 5: [1, 1, 1, 1]

