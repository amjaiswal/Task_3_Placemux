# Task 3 - Core Architecture

## Overview

This project implements a modular and configuration-driven Machine Learning architecture using Python and Scikit-learn. It demonstrates a clean ML workflow where data loading, preprocessing, model training, and evaluation are separated into reusable modules.

The project is developed as part of the **PlaceMux AI/ML Developer Phase 1 Industry Immersion – Task 3 (Core Architecture).**

---

## Features

* Modular project architecture
* Configuration-driven execution using YAML
* Reusable training and evaluation pipeline
* Feature preprocessing using Scikit-learn Pipeline
* Logistic Regression baseline model
* Model serialization using Joblib
* Evaluation using Accuracy Score and Classification Report
* Experiment logging

---

## Project Structure

```
Task03_Core_Architecture/
│
├── app/
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── evaluate.py
│   ├── train.py
│   └── utils.py
│
├── config/
│   └── config.yaml
│
├── data/
│   └── Iris.csv
│
├── models/
│
├── logs/
│
├── main.py
├── README.md
└── requirements.txt
```

---

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Joblib
* PyYAML

---

## Installation

Create Virtual Environment

```
python -m venv venv
```

Activate Environment

Windows

```
venv\Scripts\activate
```

Install Dependencies

```
pip install -r requirements.txt
```

---

## Run the Project

```
python main.py
```

---

## Output

The project will:

* Load the dataset
* Split training and testing data
* Apply feature scaling
* Train the Logistic Regression model
* Save the trained model
* Evaluate the model
* Save evaluation results

---

## Future Improvements

* Add multiple ML models
* Hyperparameter tuning
* Cross-validation
* Model comparison
* Deployment using FastAPI

---

## Author

Amar
