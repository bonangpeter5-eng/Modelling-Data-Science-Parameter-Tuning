# Modelling-Data-Science-Parameter-Tuning
Hack4dev Modelling

Building Age Classification from Multi-Decade Landsat Imagery

Hack4Dev Data Science Hackathon Programme (DSHP) 2026 — University of Botswana
A machine learning pipeline for classifying urban building age into four historical eras using 42 years of summer Landsat surface reflectance (1984–2025), trained on Madrid (76,263 pixels) and evaluated on Amsterdam (25,992 pixels) under zero-shot and few-shot domain transfer regimes.

Project Overview

Fast-growing cities often lack complete building construction registers. Because construction materials and neighborhood vegetation change over time, multi-decade satellite reflectance captures structural differences across building eras:

Class	Madrid Era	Amsterdam Era	Historical Context
1
	Pre-1960	Pre-1945	Pre-modern brick and stone urban fabric
2
	1960–1984	1945–1984	Post-war reconstruction (wederopbouw) & Planes de Desarrollo concrete expansion
3
	1984–2004	1984–2004	First 20-year satellite-era construction window
4
	2004–2024	2004–2024	Second 20-year satellite-era construction window


Methodology & Pipeline

1. Data Cleaning & Atmospheric Filtering:
	• Extracted the highest-quality summer observation per pixel-year across six spectral bands (Blue, Green, Red, NIR, SWIR1, SWIR2).
	• Removed atmospheric cirrus/haze outliers (Blue > 15,000), filtering 34,845 rows in Madrid and 12,917 rows in Amsterdam while retaining ~98.9% of valid observations.
2. Temporal Feature Engineering (60 Features):
	• Collapsed each pixel's 42-year time series into per-pixel summary vectors across all 6 bands and 5 spectral indices (NDVI, NDBI, UI, MNDWI, BSI).
	• Computed full-series means, standard deviations, year-on-year differences, and period-specific statistics (1984–2003 vs. 2004+) to capture construction-year volatility.
3. Class-Balanced Modeling & Hyperparameter Tuning:
	• Replaced the baseline Random Forest with gradient-boosted decision trees (LightGBM and CatBoost) using inverse-frequency class weights (class_weight='balanced') to prevent overprediction of majority Class 2.
	• Performed a 16-combination hyperparameter grid search on LightGBM across num_leaves, max_depth, learning_rate, and colsample_bytree.
	• Optimal LightGBM Configuration: num_leaves=63, max_depth=-1, learning_rate=0.1, colsample_bytree=0.8, n_estimators=300.
4. Cross-City Transfer Evaluation:
	• Evaluated zero-shot generalization from Madrid to Amsterdam (0 target labels) and few-shot nearest-prototype adaptation across 5, 10, 25, 50, 100, and 200 labeled Amsterdam pixels per class (10 trials per budget).

Key Experimental Results


1. Source City Cross-Validation & Zero-Shot Transfer (2-Fold × 2-Repeat CV)


Model	Madrid CV Macro F1	Amsterdam Zero-Shot Macro F1	Zero-Shot Gain vs. Baseline
Random Forest (Baseline)
	0.6086 ± 0.0025	0.3399	—
CatBoost (class_weights)
	0.6026 ± 0.0026	0.4983	+0.1584 (+15.8%)
LightGBM (Default)
	0.6244 ± 0.0024	0.5010	+0.1611 (+16.1%)
LightGBM (Tuned)
	0.6295 (2×1 sweep)	0.5093	+0.1694 (+16.9%)

Note: Toggling cross-validation from 5-fold × 5-repeat (80% training split) to 2-fold × 2-repeat (50% training split) reduces available training data per fit and lowers baseline Random Forest Macro F1 from 0.6146–0.6179 to 0.6086.

2. Few-Shot Adaptation on Amsterdam


Labeled Pixels / Class (n)	Macro F1 (Mean ± Std)
0 (Tuned LightGBM Zero-Shot)
	0.5093
5 shots / class
	0.5437 ± 0.0324
10 shots / class
	0.5649 ± 0.0312
25 shots / class
	0.5986 ± 0.0176
50 shots / class
	0.6079 ± 0.0101
100 shots / class
	0.6129 ± 0.0097
200 shots / class
	0.6150 ± 0.0036


Requirements & Quick Start


Dependencies

bash
pip install numpy pandas scikit-learn lightgbm catboost matplotlib pyarrow
Use code with caution.

Running the Pipeline

1. Place madrid_train.parquet and amsterdam_data.parquet inside data/ (or preprocessed_data.pkl inside data/preprocessed/).
2. Run the preprocessing notebook/script to generate the 60 per-pixel temporal features.
3. Run the modeling notebook/script to reproduce the 2×2 CV benchmarks, LightGBM grid search, zero-shot evaluation, and few-shot transfer curves.

Author & Acknowledgments

• Author: Bonang Peter (Group Scyther — University of Botswana)
• Competition: Hack4Dev Data Science Hackathon Programme (DSHP) 2026, supported by DARA, IDIA, and the University of Botswana.
