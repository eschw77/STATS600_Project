# Weather modeling

Evaluation: One year held-out MSE on days 16-20 of each month given only days 1-15. (minimize e.g. upper quartile of held-out mse over a single year).


Goal 1:
Weather front modeling:
- use wind direction + speed to interpolate movement of fronts.
    - use lat/longitude coords to convert between wind directions/speeds and actual location.
    - mask or fill in values that don't make sense (I think there might be a lot of nonsensical wind directions or rounded-to-negative-one values to be ignored).
    - take average of a couple days' wind direction if necessary (if the variation day-to-day is too great)
    - 
- consider the time-delay that this would create and use short-term history data from upwind airports to improve modeling at downwind airports.
- Follow-up: Use time-delayed correlations between airport weather to update this weather interpolation slightly (now the problem is fitting the residual unexplained noise with the covariates as say linear predictors). (adjusting for better predictive power since the wind interpolation strategy is imperfect).

Goal 2:
standalone model with "nearest neighbors:" among the training set of all airports (with same masking as test data---given only days 1-15), compare current year-to-date with the training set and take the most similar accoring to the squared difference with all of the few covariates selected in Jack's or Ben's models (e.g. lasso) as the best predictors. Take average of top-K. Models should not use the future to predict the present. Also try just computing the distance with only the last 15 or so days (maybe fewer days? 5 days? or decreasing kernel tuned by CV?). These can perhaps capture yearly/seasonal/weekly trends. Also try PCA to simplify the distance metric for NN to a few dimensions.

Goal 3:
Add lat/longitude interaction terms (and maybe lat * sin(date) terms) with each of the relevant covariates in other models. Lasso to determine if they're useful.

Goal 4:
Consider shrinkage to lower variation.