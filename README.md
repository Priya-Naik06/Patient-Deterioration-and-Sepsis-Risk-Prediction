# Patient Deterioration and Sepsis Risk Prediction

## Project Overview
The **Patient Deterioration and Sepsis Risk Prediction System** is an AI-based healthcare application designed to identify patients who may be at risk of developing sepsis or experiencing clinical deterioration.

The system uses machine learning and deep learning techniques to analyze patient health data and predict potential risks at an early stage. It helps healthcare professionals monitor patients and make timely decisions.

## Objectives
- Predict the risk of sepsis at an early stage.
- Monitor patient health conditions and vital signs.
- Identify potential patient deterioration using AI models.
- Support doctors and nurses with timely risk alerts.
- Improve patient monitoring and healthcare decision-making.

## Key Features
- **Early Risk Prediction:** Predicts potential sepsis and patient deterioration.
- **Deep Learning Models:** Uses LSTM and GRU models for time-series prediction.
- **Patient Monitoring:** Analyzes patient health parameters.
- **Doctor and Nurse Dashboards:** Provides separate monitoring interfaces.
- **Risk Visualization:** Displays prediction results and performance metrics.
- **Alert Simulation:** Demonstrates SMS and email notifications for high-risk patients.

## Technologies Used

| Category | Technologies |
|---|---|
| Frontend | React.js, Vite, Tailwind CSS |
| Backend | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow / Keras |
| Models | LSTM, GRU |
| Data Processing | Pandas, NumPy |
| Visualization | Dashboard and charts |

## Project Structure

```text
Patient-Deterioration-and-Sepsis-Risk-Prediction/
│
├── backend/
│   ├── app/
│   ├── tests/
│   ├── .env.example
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── ML/
│   └── Model and dataset files
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Priya-Naik06/Patient-Deterioration-and-Sepsis-Risk-Prediction.git
```

```bash
cd Patient-Deterioration-and-Sepsis-Risk-Prediction
```

### 2. Backend Setup

```bash
cd backend
pip install -r requirements.txt
```

Configure the required environment variables using `.env.example`.

Run the backend using the startup command configured in the project.

### 3. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed in the terminal to access the application.

## Machine Learning Models

The project explores deep learning models such as:

- **LSTM (Long Short-Term Memory):** Captures temporal patterns in patient health data.
- **GRU (Gated Recurrent Unit):** Learns sequential patterns for patient risk prediction.

Model performance is evaluated using appropriate classification metrics such as accuracy, precision, recall, F1-score and confusion matrix.

## Expected Outcome

The system aims to provide early identification of patients at risk of sepsis and clinical deterioration. It supports healthcare professionals through predictive insights, patient monitoring dashboards and alert simulations.

## Future Enhancements
- Integration with real-time hospital monitoring systems.
- Real-time SMS and email notification services.
- Integration with electronic health records.
- Improved prediction accuracy using larger clinical datasets.
- Deployment for multi-hospital environments.

## Disclaimer

This project is developed for academic and educational purposes. Its predictions are not a substitute for professional medical diagnosis or clinical decision-making.
