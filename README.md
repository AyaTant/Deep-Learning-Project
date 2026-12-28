# Customer Churn Prediction with a Neural Network

A small neural network, built with TensorFlow and Keras, that predicts whether a bank customer is likely to leave. A Streamlit app lets you enter a customer's details and see the prediction.

**Result:** 86.3% accuracy on 2,000 held-out customers. Always guessing "will stay" would score 80.4%.

## Data

`Churn_Modelling.csv` has 10,000 bank customers, about 20% of whom left. The features include credit score, country, gender, age, tenure, balance, number of products and estimated salary.

## Approach

1. **Prepare the data:** drop ID columns, encode gender and country, scale the features, and split 80/20 into training and test sets.
2. **Build the model:** two hidden layers (64 and 32 units, ReLU) and a sigmoid output, 2,945 parameters in total.
3. **Train:** Adam optimiser and binary cross-entropy loss. Early stopping keeps the best weights, and training is logged to TensorBoard.
4. **Serve:** `app.py` loads the saved model, encoders and scaler, and makes predictions in a Streamlit app.

## Results

Measured with the saved `model.h5` on the 2,000 test customers, using a 0.5 threshold.

| Metric | Score |
|---|---|
| Accuracy | 86.3% |
| ROC-AUC | 0.858 |
| Precision (churners) | 72.3% |
| Recall (churners) | 49.1% |

Accuracy hides a weakness: at this threshold, the model finds only about half of the customers who leave (193 of 393).

## Limitations and next steps

- Early stopping used the test set as its validation data, so these scores may be slightly optimistic. A separate validation set would fix this.
- Lowering the 0.5 threshold, or using class weights, should catch more churners at the cost of more false alarms.
- I have not yet compared the network with simpler models such as logistic regression or XGBoost.

## Files

| File | Purpose |
|---|---|
| `experiments.ipynb` | Data preparation, model building and training |
| `predictions.ipynb` | Prediction for one example customer |
| `app.py` | Streamlit app |
| `model.h5`, `*.pkl` | Saved model, encoders and scaler |

## Running it

TensorFlow 2.15 needs Python 3.9 to 3.11.

```bash
git clone https://github.com/AyaTant/Deep-Learning-Project.git
cd Deep-Learning-Project
pip install -r requirements.txt
streamlit run app.py
```
