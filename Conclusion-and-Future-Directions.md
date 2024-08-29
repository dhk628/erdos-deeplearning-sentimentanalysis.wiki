# Conclusion

Using a FNN on top of the GTE pre-trained model, we were able to get an accuracy of 56.2%, which would tie us with the rank 4 model on the [leaderboard](https://paperswithcode.com/sota/sentiment-analysis-on-sst-5-fine-grained). Using a FNN on top of the GTE fine-tuned model, we were able to get an accuracy of 56.9%, which would place us 4th on the leaderboard. Using a Stella fine-tuned model, we were able to get an accuracy of 58.6%, which would place us 3rd on the leaderboard.

# Future Directions

There are several directions this project can be investigated further.

Firstly, we could employ feature reduction to not only improve the training time but also possibly reduce overfitting. Indeed, it seems like using the ANOVA F-values to select only the 128 best features still leads to a good model. With a lower number of features, we may be able to use a deeper network without overfitting too quickly. Some preliminary investigation on feature selection can be found [here](Feature-Selection).

We can also use data augmentation to reduce overfitting and to make our models more robust. A common method of data augmentation in natural language processing is to replace a word by its synonym. Some preliminary investigation on data augmentation can be found [here](Data-Augmentation).

Although we used ordinal regression with MSE for the GTE pre-trained model, we did not yet use it for the fine-tuned model or the Stella model. We could also use the CORAL loss function or the CORN framework.