# Fraud-Detection-ML-Project
A machine learning project that detects fraudulent credit card transactions on a highly imbalanced real-world dataset and explicitly connects model evaluation to business tradeoffs.

Why this project matters:

Fraud detection is not a standard accuracy problem. In a dataset where fraudulent transactions are extremely rare, a model can achieve very high accuracy by predicting that every transaction is legitimate while still being useless in practice. This project focuses on the metrics and decisions that actually matter in fraud operations: precision, recall, false positives, false negatives, and threshold selection.

This project is designed to show three things:

I can build an end-to-end ML pipeline on a realistic dataset.
I understand class imbalance and why evaluation choices matter.
I can translate a technical classifier into a product and operations discussion about customer friction versus fraud losses.
Business question

Given a stream of credit card transactions, can we identify likely fraudulent transactions accurately enough to reduce financial loss without creating too much friction for legitimate customers?

In practice, this is a cost tradeoff:

False negative: a fraudulent transaction is missed and may create direct financial loss.
False positive: a legitimate customer is flagged, interrupted, or declined, which creates friction and possible churn.
The right model is therefore not just the one with the highest score. It is the one whose threshold and error profile make sense for the business.

Dataset

This project uses the commonly used Kaggle Credit Card Fraud Detection dataset.

Around 284,807 transactions
Around 492 fraud cases
Fraud rate of roughly 0.17%
Features are anonymized principal components (V1 to V28) plus Time, Amount, and target label Class
Class = 1 indicates fraud, Class = 0 indicates a legitimate transaction
Because the dataset is highly imbalanced, it is a strong test case for fraud detection modeling.

Project objective

Build a fraud classifier with a strong baseline and a business-aware evaluation framework.

Core goals

Train a fraud detection classifier on imbalanced data
Compare a baseline model and a stronger tree-based model
Handle class imbalance thoughtfully using:
class weighting
optional SMOTE on the training split only
threshold optimization rather than defaulting to 0.50
Evaluate using metrics that matter:
precision
recall
F1 score
PR AUC
ROC AUC
confusion matrix
Add a business tradeoff discussion around false positives versus missed fraud
Repo structure

text
fraud-detection-project/
├── data/
│   └── creditcard.csv
├── outputs/
│   ├── metrics_summary.csv
│   ├── best_model_results.json
│   ├── precision_recall_curve.png
│   ├── confusion_matrix.png
│   └── threshold_metrics_<model>.csv
├── README.md
├── requirements.txt
├── .gitignore
└── train.py
Methodology

1) Problem framing

This is a binary classification problem with extreme class imbalance. The positive class is rare but high-cost. That means:

Accuracy is not a useful primary metric
Precision-recall analysis is more informative than accuracy alone
Threshold selection matters as much as model selection

2) Train/validation/test split

The data is split using stratified sampling so the fraud ratio is preserved across train, validation, and test sets.

Train: fit models
Validation: choose threshold and compare models
Test: final unbiased evaluation
The test set is not used for threshold tuning.

3) Models

This project compares:

Baseline: Logistic Regression

A useful baseline with class weighting. It is simple, interpretable, and gives a reference point.

Main model: XGBoost

A strong gradient boosting model that often performs well on tabular data. It is trained with scale_pos_weight to reflect class imbalance.

Optional extension: XGBoost + SMOTE

SMOTE is applied only to the training data through a pipeline to avoid leakage. This lets us test whether synthetic minority oversampling improves recall without causing too many false positives.

4) Evaluation metrics

Precision

Of all transactions predicted as fraud, how many were actually fraud?

This matters because low precision means many legitimate customers are being incorrectly flagged.

Recall

Of all actual fraud cases, how many did the model catch?

This matters because missed fraud is expensive.

F1 score

The harmonic mean of precision and recall. Useful when both matter and the classes are imbalanced.

PR AUC

Area under the precision-recall curve. Especially informative for rare-event detection problems.

ROC AUC

Still useful as a secondary metric, but less informative than PR AUC in heavily imbalanced settings.

Confusion matrix

Shows the practical error breakdown:

true positives
false positives
true negatives
false negatives

5) Threshold selection

The default classification threshold of 0.50 is usually not optimal in fraud detection.

This project evaluates thresholds on the validation set and supports two strategies:

F1 optimization: choose the threshold that maximizes F1
Cost optimization: choose the threshold that minimizes
Expected Cost = (False Positives × CFP) + (False Negatives × CFN)
Expected Cost=(False Positives×Cfp)+(False Negatives×Cfn)
​	
Example business assumptions:

false positive cost = customer inconvenience / support / churn proxy
false negative cost = fraud loss proxy
This turns the project into more than a modeling exercise. It becomes a decision system.

Setup

1) Create environment

bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
On Windows PowerShell:

powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

2) Download the dataset

Place creditcard.csv inside a data/ folder.

If you use the Kaggle API, a common command is:

bash
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip

3) Run training

Basic run:

bash
python train.py --data_path data/creditcard.csv
Run with SMOTE candidate model enabled:

bash
python train.py --data_path data/creditcard.csv --use_smote
Run with explicit business cost assumptions:

bash
python train.py --data_path data/creditcard.csv --threshold_strategy cost --fp_cost 10 --fn_cost 500
Outputs

The training script saves:

metrics_summary.csv: model comparison on validation and test sets
best_model_results.json: selected model, threshold, and test metrics
precision_recall_curve.png: PR curve for the best model
confusion_matrix.png: confusion matrix for the best model on the test set
threshold_metrics_<model>.csv: threshold-by-threshold validation metrics
best_model.joblib: serialized best model
Results

Will be filled in once completed: 

Model	                         |Threshold|	|Precision|	|Recall|	|F1|	|PRAUC|	|ROCAUC|	| Notes   |
Logistic Regression (balanced)	   0.98	      0.5449	   0.8586	  0.67	 0.7575	 0.9662	   Chosen under business-cost threholding
XGBoost (weighted)	               0.36	      0.6364	   0.8485	  0.73	 0.8612	 0.9792	   Stronger overall predictive performance

Example interpretation:

A useful interpretation pattern for interviews:

If recall increases but precision falls sharply, the model catches more fraud but creates more customer friction.
If precision increases while recall collapses, the system becomes too conservative and misses costly fraud.
The best threshold depends on business priorities, fraud loss severity, and customer experience tolerance.
Business tradeoff discussion

A fraud model should not be deployed at a threshold chosen only because it maximizes a statistical score.

Example framing:

Suppose a missed fraud case costs about $500 on average.
Suppose a false positive costs about $10 in service, customer frustration, and operational overhead.
Then a business may accept several false positives if that helps prevent a single missed fraud.

But this still has limits:

Too many false positives can hurt trust and retention.
Some transactions may deserve a step-up verification rather than a hard decline.
High-value transactions may justify a different threshold than low-value ones.
A stronger production version of this project would move from a single classifier to a decision policy:

allow transaction
send for manual review / MFA
decline transaction
That is often closer to how real fraud systems operate.

What I learned

This project helped me understand that fraud detection is not just about building the most accurate model. The biggest lesson for me was that accuracy can be misleading when fraud cases are rare, so metrics like precision, recall, F1, and PR AUC matter much more. I also learned that threshold selection is a business decision, not just a technical default, because the cost of missing fraud is very different from the cost of incorrectly flagging a legitimate customer.

Another takeaway was that a stronger model on paper is not always the best model for the business. In my results, XGBoost performed better on several standard ML metrics, but logistic regression was selected under my cost assumptions because it missed slightly fewer fraud cases. That made the project feel much more realistic: the “best” model depends on what the business is trying to optimize.

More broadly, this project showed me that fraud detection sits at the intersection of machine learning, risk, and operations. Building the classifier was only part of the work; the more important part was learning how to interpret the outputs, explain tradeoffs clearly, and connect technical choices to real-world consequences.


Next steps

If I were extending this project, I would prioritize:

probability calibration
more systematic hyperparameter tuning
feature engineering on Amount and transaction timing
anomaly detection comparison for rare-event discovery
cost-sensitive learning with better business loss assumptions
explainability tools such as SHAP for model transparency
time-aware validation if transaction ordering is available
Interview-ready summary

This project is a fraud detection classifier built on a highly imbalanced public credit card dataset. I compared a simple weighted logistic baseline with XGBoost, handled class imbalance using class weights and optional SMOTE, and evaluated the models using precision, recall, F1, PR AUC, and threshold analysis instead of relying on accuracy. The most important part of the project was connecting the model to a business decision: choosing a threshold based on the cost of missed fraud versus the cost of inconveniencing legitimate customers.

Disclaimer

This project is for educational and portfolio purposes. It is not a production fraud detection system and does not include live monitoring, adversarial adaptation, privacy controls, model governance, or production risk review.
