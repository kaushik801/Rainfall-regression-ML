# Rainfall Prediction Using Machine Learning

## Project Overview

This project presents a machine learning-based rainfall prediction system developed using **Python, Scikit-learn, and Streamlit**. The application uses historical weather data from the `Weather_Data_BD.csv` dataset to predict rainfall amount based on user-provided meteorological parameters.

A regression-based machine learning model is trained using historical weather observations and integrated into an interactive web application developed with Streamlit. The application allows users to enter weather-related parameters and obtain an estimated rainfall amount without requiring any programming knowledge.

The primary objective of this project is to demonstrate the practical application of machine learning techniques for weather data analysis and rainfall prediction through an accessible web-based interface.

## Key Features

- Machine learning-based rainfall amount prediction.
- Historical weather data analysis using `Weather_Data_BD.csv`.
- Regression model trained using meteorological parameters.
- Interactive and user-friendly Streamlit interface.
- Real-time rainfall prediction based on user inputs.
- Pre-trained model integration using Joblib.
- Web-based deployment for public accessibility.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and regression |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Matplotlib / Seaborn | Data visualization (if used) |
| Jupyter Notebook | Model development and experimentation |

## Dataset

The project uses the `Weather_Data_BD.csv` dataset, which contains historical meteorological observations.

The dataset is used for:
- Exploratory Data Analysis (EDA).
- Data preprocessing and feature selection.
- Training and evaluating the regression model.
- Developing the rainfall prediction system.

The trained model is saved as a `.joblib` file and subsequently loaded into the Streamlit application for prediction.

## Project Structure

```text
Rainfall-Regression-ML/
│
├── rainfall_amount_prediction_app.py
├── rainfall_regression_model.joblib
├── requirements_rainfall_regression.txt
├── README.md
└── Weather_Data_BD.csv
```

## Installation and Execution

To run this project locally, follow these steps.

### 1. Clone the Repository

```bash
git clone https://github.com/kaushik801/Rainfall-Regression-ML.git
```

### 2. Navigate to the Project Directory

```bash
cd Rainfall-Regression-ML
```

### 3. Install Required Dependencies

```bash
pip install -r requirements_rainfall_regression.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run rainfall_amount_prediction_app.py
```

The application will open automatically in your default web browser.

## How to Use the Application

1. Open the deployed Rainfall Prediction application.
2. Enter the required meteorological parameters.
3. Click the prediction button.
4. The application processes the inputs using the trained regression model.
5. The predicted rainfall amount is displayed on the screen.

## Model Deployment

The trained machine learning model is stored in Joblib format:

`rainfall_regression_model.joblib`

The Streamlit application loads this pre-trained model and uses it to generate rainfall predictions based on user inputs.

The application is deployed using **Streamlit Community Cloud**, making it accessible through a public web URL.

## Future Scope

The project can be extended in several directions:

- Evaluation and comparison of different regression algorithms.
- Integration of additional meteorological parameters.
- Incorporation of real-time weather data.
- Development of rainfall classification alongside regression.
- Integration of deep learning and time-series forecasting techniques.
- Development of an early warning system for extreme rainfall and associated hazards.

## Author

**Kaushik Sinha**  
Assistant Professor  
Department of Computer Science and Engineering

## Acknowledgement

This project is part of ongoing research and development activities in machine learning-based weather analysis and rainfall prediction.

## License

This project is intended for academic, educational, and research purposes. Please contact the author before using or redistributing the project for commercial purposes.
