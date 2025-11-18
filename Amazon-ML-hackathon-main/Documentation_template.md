ML Challenge 2025: 
Team Name: 
Team Members: 

1. Executive Summary

2. Methodology Overview
2.1 Problem Analysis


Key Observations:


2.2 Solution Strategy

3. Model Architecture
3.1 Architecture Overview
text
Raw Catalog Text
       ↓
┌──────────────────────┐
│  Feature Extraction  │
├──────────────────────┤
│ • IPQ Value Parser   │
│ • Unit Type Detector │
│ • Pack Size Extractor│
│ • Keyword Matching   │
│ • Numerical Features │
└──────────────────────┘
       ↓
┌──────────────────────┐
│   TF-IDF Encoding    │
│  (Product Names)     │
└──────────────────────┘
       ↓
┌──────────────────────┐
│  Feature Engineering │
├──────────────────────┤
│ • Log Transforms     │
│ • Interactions       │
│ • Unit Encoding      │
└──────────────────────┘
       ↓
┌──────────────────────┐
│  Standard Scaling    │
└──────────────────────┘
       ↓
┌──────────────────────┐
│  LightGBM Regressor  │
│  (5-Fold Ensemble)   │
└──────────────────────┘
       ↓
   Price Prediction
3.2 Model Components
Text Processing Pipeline:

Preprocessing steps:

Regex-based extraction of structured fields (Item Name, IPQ Value, Unit, Bullet Points)

Keyword detection for product categories (organic, premium, bulk, pack)

Number extraction from text for quantity signals

Text length and word count statistics

Model type: TfidfVectorizer (500 features, 1-2 gram, min_df=2, English stop words)

Key parameters:

Applied only to product names (most informative text)

Captures product category and brand semantics

Image Processing Pipeline:

Decision: Images were not used in the final model

Reasoning: Initial multimodal experiments showed severe overfitting (train MAE of 1.67 vs validation MAE of 16.03), suggesting images added noise rather than signal. Text-only approach was more stable and generalizable.

Feature Engineering:

Structured Features: IPQ value, pack size, unit type, bullet count, text statistics

Derived Features: log(IPQ), sqrt(IPQ), value × pack_size, value × bullet_count

Categorical Encoding: Label encoding for units with "Unknown" handling for unseen values

Interaction Terms: Cross-features between IPQ, bullets, descriptions, and units

LightGBM Configuration:

Objective: Regression with MAE loss

Learning rate: 0.02 (conservative for stability)

Tree parameters: 63 leaves, max depth 8, min_child_samples 30

Regularization: L1=0.5, L2=0.5 to prevent overfitting

Ensemble: 5-fold cross-validation with predictions averaged across folds

Early stopping: 100 rounds without improvement

Target transformation: Log(price+1) during training, exponential transform for predictions

4. Model Performance
4.1 Validation Results
Cross-Validation SMAPE Score: ~58-59%

Validation MAE: ~14-15 USD

Price Prediction Range: $0.01 - $5,000 (clipped for reasonableness)

Fold-wise Performance:

Fold 1: 58.91% SMAPE

Fold 2: 56.57% SMAPE

Fold 3: 58.61% SMAPE

Fold 4: 59.90% SMAPE

Fold 5: 60.58% SMAPE

Consistency Note: The relatively stable SMAPE scores across folds (56-60%) indicate good generalization, though the absolute scores suggest room for improvement in handling extreme price ranges.

4.2 Challenges Encountered
SMAPE Sensitivity: The SMAPE metric heavily penalizes errors on low-priced items, making it difficult to optimize directly

Outlier Handling: Extreme prices ($2000+) were challenging to predict accurately with limited samples

Unit Consistency: Test set contained unseen unit types, requiring robust encoding strategies

Multimodal Trade-offs: While theoretically appealing, image features caused overfitting and didn't improve validation scores

5. Conclusion
Our text-based feature engineering approach with LightGBM achieved stable cross-validation performance by focusing on interpretable pricing signals rather than complex deep learning architectures. The key insight was that structured information (IPQ, units, pack sizes) combined with semantic representations (TF-IDF) captures the core pricing mechanisms in e-commerce better than raw multimodal data for this dataset. While the SMAPE scores indicate challenges with extreme price ranges, the model demonstrates consistent generalization and computational efficiency, making it a practical solution for the pricing prediction task.

Appendix
A. Code Artifacts
GitHub Link: https://github.com/Agasthya1210/Amazon-ML-hackathon

Key Files:

best_model.py - Main training script with feature engineering pipeline

generate_submission.py - Prediction generation for test set

model_best.pkl - Trained LightGBM ensemble (5 models)

requirements.txt - Python dependencies (LightGBM, scikit-learn, pandas, numpy)

B. Technical Implementation Details
Libraries Used:

LightGBM 4.6.0: Gradient boosting framework

scikit-learn 1.7.2: Feature scaling, encoding, TF-IDF, cross-validation

pandas 2.3.3: Data manipulation

numpy 1.26.4: Numerical operations

Computational Resources:

Training time: ~45-60 minutes on MacBook Air (M1, 8GB RAM)

Prediction time: ~5-10 minutes for 75K test samples

Model size: ~50-100MB (pickled artifacts)

Reproducibility:

All random seeds set to 42

5-fold stratified cross-validation

No external data sources used

C. Future Improvements
If given more time, we would explore:

Price-range-specific models: Separate models for low (<$10), mid ($10-50), and high (>$50) price ranges

SMAPE-aware loss function: Custom objective function for LightGBM to optimize SMAPE directly

Advanced text embeddings: Sentence-BERT or domain-specific embeddings for product names

Ensemble diversity: Combining LightGBM with XGBoost and CatBoost for improved robustness

Feature selection: Systematic removal of low-importance features to reduce noise

Declaration: This solution adheres to the competition rules. No external price data was used, and all models comply with MIT/Apache 2.0 licensing requirements.