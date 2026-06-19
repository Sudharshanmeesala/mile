# Attendance Certification System Using Machine Learning

This project automates the determination of student eligibility for certification based on attendance data from 40 days of online sessions.

## Project Structure

- `data/`: Contains the raw CSV attendance logs.
- `src/`: Modular source code for data loading, preprocessing, attendance matrix building, EDA, visualization, and machine learning.
- `outputs/`:
    - `plots/`: Visualizations of attendance data and model performance.
    - `reports/`: Detailed project reports.
    - `excel/`: Final attendance matrix and student lists.
- `models/`: Saved ML models.
- `main.py`: The entry point for the system.

## Features

- Automatic loading of session CSV files.
- Handling student reconnects and aggregating session duration.
- Rigorous data preprocessing including email validation and duration checks.
- Comprehensive Exploratory Data Analysis (EDA).
- Advanced data visualizations.
- Machine Learning models (Decision Tree and Random Forest) to predict certification status.
- Production-quality code with logging and exception handling.

## Requirements

Install dependencies using:
```bash
pip install -r requirements.txt
```

## How to Run

Execute the main script:
```bash
python main.py
```
