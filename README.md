# SIH-ML-model
Dwarka Roads Potholes + Travel Time Model

Predicts:
	1.	potholes_per_km on a road segment
	2.	observed_travel_time_s using features + the predicted potholes signal


1) What this model does
	•	Two-stage pipeline (stacked):
	•	Stage 1: XGBoost Poisson regressor → predicts potholes_per_km
	•	Stage 2: XGBoost regressor → predicts observed_travel_time_s
	•	Input features + predicted_potholes_per_km from Stage 1 (OOF in train)
	•	Key engineered targets
	•	potholes_per_km = pothole_count / length_m * 1000
	•	time_per_km_s = observed_travel_time_s / length_m * 1000 (for analysis)
	•	Categoricals one-hot encoded, others passthrough



2) Training pipeline (inside sih.ipynb)
	1.	Load + basic features
	•	Create potholes_per_km, time_per_km_s
	•	Handle infs with 0 for per-km ratios
	2.	Split
	•	train_test_split on features vs. targets
	3.	Stage 1: potholes
	•	Model: xgb.XGBRegressor(objective='count:poisson')
	•	Metrics: MSE, R² on test
	•	Optional: RandomizedSearchCV for hyper-params
	4.	Stacking signal
	•	5-fold OOF predictions → predicted_potholes_per_km added to train
	•	Predict Stage-1 on test and append to test features
	5.	Stage 2: travel time
	•	Model: xgb.XGBRegressor(objective='reg:squarederror')
	•	Metrics: MAE, MSE, RMSE, R²
	•	Optional: hyper-param search



3) Evaluation

	•	Stage 1: MSE, R² for potholes_per_km
	•	Stage 2: MAE, MSE, RMSE, R² for observed_travel_time_s

