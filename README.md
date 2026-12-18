# 🌱 EcoTrack – Intelligent Carbon Footprint Prediction System

EcoTrack is a machine learning-powered web application that estimates
personal carbon footprints based on lifestyle habits and provides
personalized recommendations to promote sustainable living.

## 📌 Project Overview

EcoTrack helps users understand how their daily activities influence
their environmental footprint. The application combines machine
learning, interactive data visualization and personalized sustainability
recommendations.

## 🚀 Features

- User registration and authentication
- Machine learning-based carbon footprint prediction
- Interactive analytics dashboard
- Personalized reduction recommendations
- What-if lifestyle simulator
- Carbon reduction goal tracking
- Permanent calculation history
- Downloadable PDF reports
- CSV data export

## 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Application development |
| Streamlit | User interface |
| Scikit-learn | Machine learning |
| Pandas | Data preprocessing |
| NumPy | Numerical computation |
| Plotly | Interactive visualization |
| SQLite | Database management |
| Argon2 | Password hashing |
| ReportLab | PDF generation |
| Joblib | Model serialization |

## 📊 Dataset

- Dataset: Individual Carbon Footprint Calculation
- Total records: 10,000
- Total columns: 20
- Model input features: 17
- Target variable: CarbonEmission
- Dataset type: Synthetic

[Dataset Source – Kaggle](https://www.kaggle.com/datasets/dumanmesut/individual-carbon-footprint-calculation)

## 🤖 Machine Learning Models

Three regression algorithms were evaluated using three-fold
cross-validation.

| Algorithm | Cross-validation MAE |
|-----------|---------------------|
| Linear Regression | 278.73 |
| Random Forest | 290.29 |
| Gradient Boosting | 247.22 |

### Best Performing Model: Gradient Boosting Regressor

| Evaluation Metric | Result |
|-------------------|--------|
| R² Score | 0.9006 |
| MAE | 243.06 |
| RMSE | 321.42 |
| Training Records | 8,000 |
| Testing Records | 2,000 |

## 📂 Project Structure

```text
carbon-project/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/
│   │   └── Carbon Emission.csv
│   └── processed/
│       └── cleaned_data.csv
├── models/
│   └── carbon_model_v2.pkl
├── src/
│   ├── clean_data.py
│   ├── eda.py
│   └── train_model.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/priyanka-25-r/EcoTrack.git
cd EcoTrack
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

## 🔄 System Workflow

```mermaid
flowchart TD
    A[User Authentication] --> B[Lifestyle Inputs]
    B --> C[Data Preprocessing]
    C --> D[Gradient Boosting Model]
    D --> E[Carbon Footprint Prediction]
    E --> F[Interactive Dashboard]
    E --> G[Personalized Recommendations]
    E --> H[SQLite Database]
    F --> I[What-if Simulator]
    F --> J[Goal Tracking]
    F --> K[PDF Report Generation]
```

## 📈 Limitations

- The model is trained on synthetic lifestyle data.
- Predictions are expressed in dataset units.
- Real-world emission estimates require further validation.
- The current database is designed for local storage.

## 🔮 Future Enhancements

- Real-world carbon emission dataset integration
- Region-specific emission factors
- Cloud database integration
- AI-powered sustainability assistant
- Monthly carbon footprint forecasting
- Mobile application development

## 👩‍💻 Developer

**Priyanka R**

B.E. Computer Science and Engineering

- [GitHub](https://github.com/priyanka-25-r)
- [LinkedIn](https://www.linkedin.com/in/-priyanka-moorthy)
- [Portfolio](https://priyanka-showcase-v1.lovable.app)