#  Claims Fraud Detection Model

This project uses a synthetic insurance dataset to detect potentially fraudulent claims using supervised machine learning techniques. The goal is to simulate real-world fraud detection workflows often used by insurers and analysts.

# Features
- Synthetic data generation, duplicate checks and missing-value imputation
- Feature engineering, one-hot encoding and numeric scaling
- Stratified 80/20 train/test split; preprocessing fitted on training data only
- Logistic Regression and Decision Tree classifiers
- Precision, recall, F1-score and confusion matrices


#  Technologies Used
- Python
- pandas, numpy
- scikit-learn
- matplotlib

#  Project Structure

fraud_model.py # Main script for data generation, training, and evaluation
claims_data.csv # Synthetic dataset (auto-generated)
README.md # Project overview


#  How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/laibashahid24/claims-fraud-detection-model.git
   cd claims-fraud-detection-model
2. Install dependencies: pip install pandas numpy scikit-learn matplotlib
3. Run the script: python fraud_model.py

