# End-to-End Credit Risk Analysis & Profit-Driven Optimization

_A comprehensive machine learning project focused on building a business-driven, cost-sensitive model to predict loan default and maximize profitability._

**By Hritik Jhaveri**

---

## 🗂️ Overview

This project tackles a real-world credit risk challenge: predicting the probability of loan default. Moving beyond simple accuracy, the core focus is on an iterative, business-driven approach. The project evolves a standard predictive model into a sophisticated, cost-sensitive tool that is optimized not just for technical metrics, but for its direct impact on business profitability and risk management.

---

## 🚀 Main Results & Visualizations

The project's success is best understood through three key visuals that summarize the iterative journey from a standard machine learning model to a strategically superior, business-aligned tool.

#### 1\. The Business Value: A Story of Strategic Improvement
A `v2` model was first built by tuning a standard model for maximum profit. However, it was too conservative. A `v3` model was then engineered by training it to be *inherently aware* of the financial cost of errors. The side-by-side comparison below shows that while the `v2` model achieves a slightly higher peak profit, the `v3` model adopts a superior business strategy: it proactively identifies **93 more defaulters**, saving their loan principal for a negligible trade-off in profit.

![Profit Curve Comparison](results/comparison_profit_curves.png)

#### 2\. The Technical Evidence: Superior Recall of Defaulters
This plot provides the technical validation for our business outcome. The Precision-Recall (PR) curve is the most important metric for imbalanced data. The `v3` model consistently maintains a better precision-recall trade-off than the `v2` model, demonstrating its superior technical ability to identify the rare positive class (defaulters).

![PR Curve Comparison](results/comparison_pr_curves.png)

#### 3\. The Interpretability: Understanding the "Why"
The final model is not a "black box." SHAP analysis was used to understand the key drivers of its predictions, which is crucial for business trust. The plot clearly shows that external credit scores are the most significant factors.

![SHAP Summary Plot](results/shap_summary_plot.png)

---

## 💡 Conclusion

Building a model with an intrinsic understanding of business costs leads to a strategically superior tool. The final **v3 cost-sensitive model**, while achieving a negligibly lower peak profit than a purely profit-tuned model, provides a far more robust and valuable strategy for the business by significantly improving the detection of costly defaults. The project successfully demonstrates that aligning a model's training process with real-world financial objectives is a more effective approach than simply optimizing for technical metrics.

---

## 🗃️ Project Structure

The final repository is organized into a clean, reproducible structure. The iterative `ML_Pipeline_*` folders containing the full development history are preserved locally but excluded from the final repository via `.gitignore` for a clean presentation.

```
.
├── scripts/              # Python scripts for the entire ML pipeline.
│   ├── 02_feature_engineering.py
│   └── ...
├── models/               # Final, trained model objects.
│   ├── stacking_model.joblib (v3 Champion)
│   └── tuned_CatBoostClassifier.joblib (v2 Champion)
├── results/              # Key visual outputs.
│   ├── comparison_profit_curves.png
│   └── ...
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🏃‍♂️ How to Run the Analysis

To reproduce the analysis in this project, please follow these steps:

#### 1\. Clone the Repository and Set Up the Environment
```bash
git clone <your-repo-url>
cd Credit-Risk-Showdown
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

#### 2\. Data Access
Download the data from the [Kaggle Home Credit Default Risk Competition](https://www.kaggle.com/c/home-credit-default-risk/data) and place all `.csv` files into a `data/` directory (you will need to create this directory at the project root).

#### 3\. Execute the Pipeline
The analysis is split across several Python scripts in the `scripts/` directory. It is recommended to run them in numerical order.
```bash
python scripts/02_feature_engineering.py
python scripts/03_model_showdown.py
# ... and so on.
```

---

## 🛠️ Technologies Used

*   **Data Analysis:** Python, Pandas, NumPy
*   **Machine Learning:** Scikit-learn, LightGBM, CatBoost
*   **Visualization:** Matplotlib, Seaborn
