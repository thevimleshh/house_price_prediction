# House Price Prediction using Linear Regression

## Project Overview
This project predicts house prices using Machine Learning and Linear Regression.

## Dataset
The project uses a housing dataset containing information such as:
- Area
- Bedrooms
- Bathrooms
- Stories
- Main road
- Guest room
- Basement
- Hot water heating
- Air conditioning
- Parking
- Furnishing status

## Data Preprocessing
The following preprocessing steps were performed:
- Checked missing values
- Checked duplicate records
- Converted Yes/No columns into numerical values
- Applied one-hot encoding to furnishing status
- Separated features (X) and target variable (y)

## Machine Learning Model
Linear Regression was used to train the model.

### Model Evaluation
The model was evaluated using:
- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

## Result
The model achieved an R² score of approximately **0.65** on the test data.

## Prediction
The trained model was also used to predict the price of a new house based on its features.

## Visualization
The project includes an Actual vs Predicted House Prices graph.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
house_price_prediction/
│
├── house_price_prediction.py
├── Housing.csv
├── actual_vs_predicted.png
└── README.md