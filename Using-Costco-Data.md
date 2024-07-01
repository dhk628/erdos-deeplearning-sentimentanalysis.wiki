We use a FNN with one hidden layer with 16 neurons with the following settings:
* Optimizer = Adam
* Batch size = 64
* Max number of epochs = 100

We then tune the learning rate and $\beta$ using the following settings:
* 'lr': tune.grid_search([1e-4, 1e-3, 1e-2, 1e-1])
* 'beta1': tune.grid_search([0.8, 0.9, 0.99, 0.999])
* 'beta2': tune.grid_search([0.9, 0.99, 0.999, 0.9999])

We got the following result as the best config:
* lr = 0.001
* $\beta_1$ = 0.99
* $\beta_2$ = 0.9

with an accuracy of 58.5% after 11 epochs.