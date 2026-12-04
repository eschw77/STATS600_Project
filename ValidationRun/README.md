# Validation Run on Unseen Data 

The goal of this directory is to create the code to take the data provided by Johann and run the final model on it. There are three things that need to be done to accomplish this goal:
1. Create a script to apply the same data cleaning and feature engineering steps to the new data as were applied to the training data.
2. Implement the imputation rules for the new data
3. With each model we trained on all ten years as a validity check on correctness of the training process, to analyze the hypothetical final weights, and to save the model weights. We must use the saved weights from the chosen model (98 network with 5 sources) to make a script to run the model on the new data. 


As a note, we didn't compute a hyperparameter search for each full model trained on the ten years, so we approximate the hyperparameter search by taking the hyperparameter that gave the lowest total squared error across the ten held-out LOYO runs summed across all airports. The hyperparameter is chosen for each target and each forecast horizon. We choose for all airports. Lambda_max depends only on the training data, so we can compute it once and use it for all airports.

After these steps are completed, we will compute the MSE of the predictions using the same format as in the evaluation used for models, which is shown in the beamer slides.

## Forecast-only runs (the held-out test data)

After receiving the held-out test data, we have to make a few changes. Specifically, the pipeline assumed the data would have a year and was made to compute the MSE. Since the data has no year and holds out the days 16-20, we have to change the code to just report the predictions for days 16-20. I have also added scripts to format the data for easy copy-paste into the google sheet, as well as a script to confirm the formatting actually worked. Due to how the pipeline was set up, we have to set a placeholder year to easily execute the code. The placeholder year is set to 3000 to make it obvious that it is a placeholder. The following commands will run the validation on the held-out test data, format the results, and check the formatting:
1. Rscript ValidationRun/run_validation.R ~/Downloads/weather.test.rda ValidationRun/results/val_run
2. Rscript ValidationRun/FormatValData/formatScript.R ValidationRun/results/val_run
3. Rscript ValidationRun/FormatValData/checkFormat.R ValidationRun/results/val_run

The run folder ends up with `predictions.csv` (every forecast), `run.log` (what each step printed) and `sheet_column.txt` (the column to paste into the sheet). Add `--keep` to step 1 to also keep the intermediate files and the cleaning and imputation logs. `checkFormat.R` writes `sheet_check.csv` only if the check fails.

    
