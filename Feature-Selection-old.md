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

There is a noticeable decrease in accuracy when going from 128 features to 64 features, so using 128 (or more) features seems like a good idea. We will proceed with the best 128 features.

# 2. FNN with one layer

## 2.1 Tuning learning rate and $\beta$

We will use two methods to choose the learning rate and $\beta$ for our Adam optimizer. One method will involve using the ASHA scheduler with Optuna searcher. The other will involve using Population Based Training (PBT). For both methods, we will also use a Trial Plateau Stopper. We use 66 neurons in the single layer (the mean of the input and output layer sizes) and a batch size of 32. The maximum number of epochs is 200. Preliminary testing with grid searches showed that a minimum number of 40 epochs (for the Trial Plateau Stopper and ASHA) performed best. We use the search space below, where $\alpha = 1 = \beta.$ We will use 200 trials for each.

```python
search_space = {'lr': tune.loguniform(1e-4, 1e-1),
                'alpha1': tune.loguniform(1e-3, 0.2),
                'alpha2': tune.loguniform(1e-5, 1e-2),
                }
```

ASHA and Optuna gives:
* learning rate: 0.0011667300285897403
* $\alpha_1$: 0.0010889159512101896
* $\alpha_2$: 7.094804335419697e-05

with accuracy 0.57800312012480 in 45 epochs.
(Best epoch: 45, val_acc: 0.578003)

Meanwhile, PBT gives:
Best config: {'lr': 0.0009304897629165769, 'alpha1': 0.01663487018012211, 'alpha2': 1.3789604475105681e-05, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.5772230889235569
Epochs: 43
(Best epoch: 68, val_acc: 0.576443)

ASHA and Optuna performs slightly better. We will run the configuration again, after giving Optuna the above best config as the starting config.
Best config: {'lr': 0.0011667300285897403, 'alpha1': 0.0010889159512101896, 'alpha2': 7.094804335419697e-05, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.578003120124805
Epochs: 45
(Best epoch: 45, val_acc: 0.578003)

Changing min epochs to 30:****
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5787831513260531
Epochs: 34
(Best epoch: 34, val_acc: 0.578783)

Changing min epochs to 20:
Best config: {'lr': 0.0034593470324855713, 'alpha1': 0.002957833330827939, 'alpha2': 0.003825982165266531, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5756630265210608
Epochs: 23
(Best epoch: 22, val_acc: 0.576443)

Not using trial stopper:
Best config: {'lr': 0.0008008715387630997, 'alpha1': 0.001251181030793111, 'alpha2': 0.0003545419723740253, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5725429017160687
Epochs: 200
(Best epoch: 50, val_acc: 0.578003)


## 2.2 Tuning batch size


```python
'batch_size': tune.grid_search([4096, 2048, 1024, 512, 256, 128, 64, 32, 16])
```

ASHA, min epochs=40:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 128, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.5717628705148206
Epochs: 40
(Best epoch: 65, val_acc: 0.577223)

ASHA, min epochs=30:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5787831513260531
Epochs: 34

ASHA, min epochs=20:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 66, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5787831513260531
Epochs: 34


## 2.3 Tuning number of neurons

```python
'n_neurons1': tune.randint(5, 256)
num_samples=200
```

ASHA, min epochs=30:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5756630265210608
Epochs: 33
(Best epoch: 32, val_acc: 0.578783)


## 2.4 Tuning regularization and dropout

'weight_decay': tune.loguniform(1e-4, 1e-1),
'dropout_p1': tune.uniform(0.2, 0.8),

ASHA, min=30:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0.00010268675565005232, 'dropout_p1': 0.2766613674607622, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5733229329173167
Epochs: 33
(Best epoch: 60, val_acc: 0.580343)

ASHA, min=20:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0.00010304294877743163, 'dropout_p1': 0.3377793713542648, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5741029641185648
Epochs: 32
(Best epoch: 145, val_acc: 0.587363)

ASHA, min=40:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0.00010034875275996682, 'dropout_p1': 0.3194684274222119, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.5748829953198128
Epochs: 40
(Best epoch: 47, val_acc: 0.578783)

ASHA, min=50:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0.00011732675873139319, 'dropout_p1': 0.20370202263279102, 'max_num_epochs': 200, 'min_num_epochs': 50, 'checkpoint_interval': 10}
Best accuracy: 0.5733229329173167
Epochs: 50
(Best epoch: 140, val_acc: 0.585803)

ASHA, no stopper:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0.000193342903416795, 'dropout_p1': 0.240158807400214, 'max_num_epochs': 200, 'min_num_epochs': 50, 'checkpoint_interval': 10}
Best accuracy: 0.5826833073322933
Epochs: 200
(Best epoch: 159, val_acc: 0.585023)

ASHA, min=60:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0.00014059293883904498, 'dropout_p1': 0.2035453615784545, 'max_num_epochs': 200, 'min_num_epochs': 60, 'checkpoint_interval': 10}
Best accuracy: 0.5764430577223089
Epochs: 120
Best epoch: 139, val_acc: 0.583463

Weight decay is all very low, so try

'weight_decay': tune.loguniform(1e-6, 1e-2),
'dropout_p1': tune.uniform(0.2, 0.8),

ASHA, min=10:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 2.969253647083459e-06, 'dropout_p1': 0.2728904021591823, 'max_num_epochs': 200, 'min_num_epochs': 10, 'checkpoint_interval': 10}
Best accuracy: 0.5826833073322933
Epochs: 23
(Best epoch: 52, val_acc: 0.586583)

ASHA, min=20:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 1.4319792382297487e-06, 'dropout_p1': 0.2723524518802324, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5842433697347894
Epochs: 23
(Best epoch: 41, val_acc: 0.586583)

ASHA, min=30:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 8.512565864581803e-06, 'dropout_p1': 0.4673578219124556, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5834633385335414
Epochs: 43
(Best epoch: 75, val_acc: 0.583463)

ASHA, min=40:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 1.2041095088581408e-05, 'dropout_p1': 0.47669078369322604, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.5826833073322933
Epochs: 46
(Best epoch: 66, val_acc: 0.587363)

Using no weight decay

ASHA, min=20:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0, 'dropout_p1': 0.36996080089641986, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5787831513260531
Epochs: 33
(Best epoch: 43, val_acc: 0.581903)

ASHA, min=30:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0, 'dropout_p1': 0.3663982656399161, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5803432137285491
Epochs: 33
(Best epoch: 109, val_acc: 0.581903)

ASHA, min=40:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0, 'dropout_p1': 0.3543595725107926, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.5787831513260531
Epochs: 46
(Best epoch: 36, val_acc: 0.579563)

ASHA, min=50:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 0, 'dropout_p1': 0.306539648255656, 'max_num_epochs': 200, 'min_num_epochs': 50, 'checkpoint_interval': 10}
Best accuracy: 0.5772230889235569
Epochs: 50
(Best epoch: 52, val_acc: 0.581123)

It seems having a small weight decay does help. Retry with

'weight_decay': tune.loguniform(1e-7, 1e-3),
'dropout_p1': tune.uniform(0.2, 0.8),

ASHA, min=10:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 1.1026822721695035e-05, 'dropout_p1': 0.2692278936720434, 'max_num_epochs': 200, 'min_num_epochs': 10, 'checkpoint_interval': 10}
Best accuracy: 0.5811232449297972
Epochs: 23
(Best epoch: 47, val_acc: 0.583463)

ASHA, min=20:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 1.0157598872870739e-05, 'dropout_p1': 0.2627898017293301, 'max_num_epochs': 200, 'min_num_epochs': 20, 'checkpoint_interval': 10}
Best accuracy: 0.5819032761310452
Epochs: 23
(Best epoch: 23, val_acc: 0.585803)

ASHA, min=30:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 3.671745573033776e-06, 'dropout_p1': 0.4805511212569009, 'max_num_epochs': 200, 'min_num_epochs': 30, 'checkpoint_interval': 10}
Best accuracy: 0.5811232449297972
Epochs: 35
(Best epoch: 68, val_acc: 0.586583)

ASHA, min=40:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 3.5164398261131375e-06, 'dropout_p1': 0.47032807893599377, 'max_num_epochs': 200, 'min_num_epochs': 40, 'checkpoint_interval': 10}
Best accuracy: 0.5826833073322933
Epochs: 77
(Best epoch: 89, val_acc: 0.587363)

ASHA, min=50:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 2.0933048278135712e-07, 'dropout_p1': 0.4042863056742328, 'max_num_epochs': 200, 'min_num_epochs': 50, 'checkpoint_interval': 10}
Best accuracy: 0.5834633385335414
Epochs: 52
(Best epoch: 75, val_acc: 0.592044)**********

ASHA, min=60:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 7.308491614347931e-06, 'dropout_p1': 0.477436509349335, 'max_num_epochs': 200, 'min_num_epochs': 60, 'checkpoint_interval': 10}
Best accuracy: 0.5795631825273011
Epochs: 67
(Best epoch: 43, val_acc: 0.587363)

ASHA, no min:
Best config: {'lr': 0.0029569524752282245, 'alpha1': 0.004336309234750578, 'alpha2': 0.0008118556936647908, 'batch_size': 32, 'n_neurons1': 79, 'weight_decay': 9.88160093352764e-05, 'dropout_p1': 0.2907661825221651, 'max_num_epochs': 200, 'min_num_epochs': 60, 'checkpoint_interval': 10}
Best accuracy: 0.5748829953198128
