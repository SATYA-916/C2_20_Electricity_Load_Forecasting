# AI Based Multi Level Electricity Load Forecasting

TechBharat AI Centre of Excellence, Cohort 2
Team C2 20
Team Members: K. Satya Sampath Kumar and Vidhi Srivastava
Mentor: Manukonda Satya Sai Kumar

## Project

This project forecasts electricity load for the next 24 hours, hour by hour, at four levels of the distribution network:

1. Consumer
2. Distribution Transformer (DT)
3. Feeder
4. Substation

## Dataset

The UCI real household electricity data is taken as the base. One year of hourly data, 8760 rows, is used from it.

From this base, 360 consumers are created. The first consumer is the real UCI house and the remaining 359 consumers are synthetic, created with a scale change and a small per hour random change, so no consumer is an exact copy of another.

Consumers are aggregated upwards with losses at each level:

1. Consumer: 360 consumers, 3153600 rows
2. DT: 18 DTs, 157680 rows, 3 percent loss, 20 consumers per DT
3. Feeder: 6 Feeders, 52560 rows, 2 percent loss, 3 DTs per Feeder
4. Substation: 2 Substations, 17520 rows, 1.5 percent loss, 3 Feeders per Substation

The loss percentages are assumed values, taken as a reasonable assumption for a distribution network.

## Code

dataset_creation.py does the full dataset creation in order:

1. Reads the UCI hourly file and takes the first 8760 rows
2. Creates 360 consumers
3. Creates DT, Feeder and Substation data by aggregation with losses
4. Converts the timestamp into model readable features for all four levels: hour, weekday, month and is_weekend
5. Saves all four datasets as CSV files at the end, with 9 columns each

## Next Steps

1. Temperature column will be added to the consumer data to use weather in the model
2. Lag features will be created from past load
3. Models will be trained separately for all four levels to predict load for the next 24 hours
4. Models will be compared using MAE, RMSE, MAPE, WAPE and MASE
