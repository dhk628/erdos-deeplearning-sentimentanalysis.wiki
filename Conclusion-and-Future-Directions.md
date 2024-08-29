# Conclusion

# Future Directions

There are several directions this project can be investigated further.

Firstly, we could employ feature reduction to not only improve the training time but also possibly reduce overfitting. Indeed, it seems like using the ANOVA F-values to select only the 128 best features still leads to a good model. With a lower number of features, we may be able to use a deeper network without overfitting too quickly. Some preliminary investigation on feature selection can be found [here](Feature-Selection).

We can also use data augmentation to reduce overfitting and to make our models more robust. A common method of data augmentation in natural language processing is to replace a word by its synonym. Some preliminary investigation on data augmentation can be found [here](Data-Augmentation).