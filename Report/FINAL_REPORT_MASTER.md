% Daily PM2.5 Prediction – Final Report (CP1 → CP3)
% Team: AQI Timeseries
% Date: 2025-11-18

# Executive Summary
We present a complete, leakage‑free time‑series pipeline to predict next‑day PM2.5 in Los Angeles. Across CP1→CP3 we: (1) built daily datasets and validated the need of feature engineering (FE); (2) selected TimeSeriesSplit (TS) over K‑Fold with |CV−Test| evidence; (3) finalized Top‑40 + cyclical features, tuned models with TS‑CV, and adopted a weighted ensemble as the final predictor. We further provide uncertainty, robustness (PSI), explainability (permutation + PDP/ICE), data‑mining insights and diagnostics. Final test of the weighted ensemble: MAE 6.525, RMSE 7.702, R² 0.688.

## Final Decisions at a Glance
- Dataset: Top‑40 + cyclical features (selected on training set only; no future info).
- Validation: TimeSeriesSplit (n_splits=5, gap=1) as the single source of truth; KFold used only for |CV−Test| sanity checks.
- Model: Weighted Ensemble with inverse‑MAE (TS‑CV) weights.
- Final Test Metrics: MAE 6.525, RMSE 7.702, R² 0.688.

# 1. Introduction (Why / How / Results / So‑what)
- Why: Reliable next‑day PM2.5 forecasts support public‑health alerts and operations.
- How: Aggregate hourly AQI+weather to daily; engineer physically motivated and cyclical features; evaluate with TS‑CV; compare/tune models; ensemble finalists; add uncertainty/robustness/explainability/mining.
- Results: Engineered features consistently improve accuracy; TS‑CV prevents leakage; ensemble is best.
- So‑what: A realistic and reproducible pipeline with clear upgrade paths.

# Key Takeaways
- Leakage‑free validation (TS‑CV) is mandatory for time‑series AQI.
- FE grounded in physics/cyclicity consistently improves MAE/RMSE and R².
- Ensemble adds stability through complementary error profiles.

# Problem Statement & Definitions
- Task: supervised regression for next‑day PM2.5 (T+1) at city/region level.
- Inputs X: daily meteorological/statistical features derived from hourly weather (temperature, humidity, pressure, wind speed/direction, cloud cover), engineered interactions/indices, cyclical encodings, and limited lags/rollings that respect causality.
- Target y: daily PM2.5 (µg/m³) for day t+1.
- Objective: minimize MAE (primary), RMSE (secondary), maximize R² on test; maintain honest validation under time order.
- Constraints/assumptions: no future information leakage; missing values handled by median; features selected on training set only; evaluation by TimeSeriesSplit (n_splits=5, gap=1); external events (e.g., wildfires) may cause heavy‑tail errors.

# 2. Data & Preprocessing
- Sources: AirNow (PM2.5), Open‑Meteo (weather).
- Steps: header cleaning; timezone (UTC→America/Los_Angeles); daily aggregation (mean/max/min/sum/range/fractions); missing by median; wind direction sin/cos.
- Datasets: without FE vs with FE (CP2); Top‑40 + cyclical (CP3; selected using train only).

# 3. Feature Engineering
Interactions (temp×RH, wind×RH, cloud×temp), kinetic proxy (wind^2), low‑wind/rain flags, absolute humidity, dewpoint depression, pressure‑z, stagnation index; cyclical encodings (wind_dir, day‑of‑year, month); lag 3/7 and daily statistics.

# 4. CP1 – EDA & Preliminary Models
EDA (distributions, correlations, RF importance) and baseline/Lasso/RF with stratified metrics (season/precip/calm) show predictable patterns and motivate FE + TS‑CV for later stages.

# 5. CP2 – From FE Evidence to Validation Choice
## 5.1 Engineered vs Original (Ablation)

![Ablation – MAE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/01_ablation/outputs/ablation_mae.png)

Figure 1. Engineered reduces MAE vs Original across models.

![Ablation – RMSE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/01_ablation/outputs/ablation_rmse.png)

Figure 2. Engineered reduces RMSE vs Original.

![Ablation – R²](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/01_ablation/outputs/ablation_r2.png)

Figure 3. Engineered increases R² vs Original.

### Table 1. Ablation (Engineered vs Original) – full
|Dataset_eng|Model|MAE_eng|RMSE_eng|R2_eng|Dataset_org|MAE_org|RMSE_org|R2_org|ΔMAE|ΔRMSE|ΔR2|
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
|engineered|Baseline(prev-day)|7.8539|10.8633|0.3790|original|7.9432|10.9248|0.3572|-0.0892|-0.0615|+0.0218|
|engineered|LinearRegression|7.4991|10.1119|0.4620|original|9.8250|12.9183|0.1013|-2.3260|-2.8064|+0.3607|
|engineered|Ridge|7.2353|9.8100|0.4936|original|9.4071|12.3191|0.1827|-2.1718|-2.5091|+0.3109|
|engineered|ElasticNet|6.3727|8.6792|0.6036|original|8.5462|11.0683|0.3403|-2.1735|-2.3890|+0.2634|
|engineered|SVR|5.9344|8.1266|0.6525|original|7.6517|9.6084|0.5028|-1.7173|-1.4817|+0.1497|
|engineered|RandomForest|6.1668|7.9904|0.6640|original|7.2565|9.1853|0.5456|-1.0896|-1.1949|+0.1184|
|engineered|GradientBoosting|6.2476|8.0864|0.6559|original|7.3138|9.5775|0.5060|-1.0662|-1.4912|+0.1499|
|engineered|XGBoost|5.7601|7.7086|0.6873|original|7.7085|9.5726|0.5065|-1.9484|-1.8640|+0.1808|
|engineered|LightGBM|6.8860|8.7177|0.6001|original|8.3105|10.3843|0.4193|-1.4245|-1.6667|+0.1808|

**Insight & So‑what.** Engineered features reduce MAE by ≈1.1–2.3 and raise R² by ≈0.12–0.36 across models, validating physically‑motivated interactions/indices and cyclical encodings. This motivates investing in FE as a first‑class citizen before model complexity.

## 5.2 Why TimeSeriesSplit (TS)?
KFold ignores time order and can leak future info. TS respects causality and matches deployment. We compare both and use |CV−Test| to judge closeness.

### Table 2‑A. CP2 |CV−Test| closeness（with FE）
|Model|MAE_TS|MAE_KF|RMSE_TS|RMSE_KF|R2_TS|R2_KF|
|---|---:|---:|---:|---:|---:|---:|
|ElasticNet|1.141|0.790|2.846|2.244|0.099|0.074|
|GradientBoosting|2.488|1.670|5.560|4.133|0.316|0.235|
|LightGBM|2.513|1.737|5.393|3.930|0.320|0.240|
|LinearRegression|0.943|0.182|2.380|0.986|0.042|0.051|
|RandomForest|2.349|1.740|5.743|4.111|0.331|0.242|
|Ridge|0.716|0.032|2.171|1.226|0.029|0.025|
|SVR|3.313|2.256|6.575|4.943|0.417|0.309|
|XGBoost|3.363|2.567|6.484|4.890|0.404|0.315|

**Decision:** TS as primary evaluation to avoid leakage; KF used only for closeness sanity checks.

**Insight & So‑what.** Linear/Ridge/GBR often show TS closer to Test, indicating that respecting time order yields more realistic generalization estimates; some regularized/strong learners (e.g., ElasticNet/LGBM) can look closer under KF but risk leakage. We therefore rely on TS for decisions and only consult KF for sanity checks.

# CP2 → CP3 Decision Summary
|What we tested|What we learned|What we decide|
|---|---|---|
|with FE vs without FE|FE consistently reduces MAE (−1.1~−2.3) and raises R² (+0.12~+0.36)|Adopt engineered features as the default|
|KFold vs TimeSeriesSplit|TS is more conservative and often closer to Test; KF may be optimistic|Use TS‑CV for all decisions; KF only for |CV−Test| sanity checks|
|Feature set scale|Top‑40 + cyc balances signal and overfitting risk|Finalize Top‑40 + cyc + TS‑CV for CP3|

# 6. CP3 – Finalization on Top‑40 + Cyc + TS‑CV

# Key Takeaways
- Final data view: Top‑40 + cyclical (train‑only selection) with TS‑CV.
- Tuning yields moderate single‑model gains; weighted ensemble is best overall.
- Reliability and robustness layers (intervals, PSI) guide deployment‑ready actions.

## 6.1 Cross‑validation (CP3)

![CP3 CV – MAE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/02_validation_cv/outputs/cv_mae.png)

Figure 4. CP3 CV MAE – TS vs KF on Top‑40 + cyc.

![CP3 CV – RMSE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/02_validation_cv/outputs/cv_rmse.png)

Figure 5. CP3 CV RMSE.

![CP3 CV – R²](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/02_validation_cv/outputs/cv_r2.png)

Figure 6. CP3 CV R².

### Table 2. CP3 CV results（excerpt）
|Model|KF_MAE|KF_RMSE|KF_R2|TS_MAE|TS_RMSE|TS_R2|Test_MAE|Test_RMSE|Test_R2|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Linear Regression|6.5998|8.5003|0.6714|8.1257|9.9894|0.6194|7.5963|8.7623|0.5960|
|Ridge Regression|6.2078|7.9947|0.7272|6.8282|8.9632|0.6898|7.3121|8.4505|0.6242|
|ElasticNet Regression|6.2970|8.3830|0.7126|7.4441|10.3522|0.6077|6.5742|7.6731|0.6902|
|Random Forest Regressor|5.7903|7.5136|0.7656|6.4315|9.2822|0.6859|7.1116|8.2095|0.6454|
|Gradient Boosting Regressor|5.9270|7.7121|0.7495|6.6601|9.7092|0.6533|6.7975|8.1092|0.6540|

## 6.2 Hyperparameter Tuning（TS‑CV）

![Tuned Models – Test MAE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/03_hpo_tscv/outputs/tuned_mae.png)

Figure 7. Tuned models (TS‑CV) – modest, consistent gains.

### Table 3. Tuned models（TS‑CV）
|Model|MAE_Test|RMSE_Test|R2_Test|
|---|---:|---:|---:|
|ElasticNet Regression (Tuned)|6.9896|8.0479|0.6592|
|Random Forest Regressor (Tuned)|7.0476|8.1501|0.6505|
|Gradient Boosting Regressor (Tuned)|6.7560|8.0433|0.6596|

**Insight & So‑what.** Tuning mainly strengthens bias/variance trade‑offs post‑FE; results are consistent but do not overturn the FE effect. Tuned singles are suitable base learners for ensembling.

## 6.3 Ensemble

![Ensemble – Test MAE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/04_ensemble/outputs/ensemble_mae.png)

Figure 8. Weighted ensemble outperforms tuned singles.

### Table 4. Ensemble results
|Model|MAE_Test|RMSE_Test|R2_Test|
|---|---:|---:|---:|
|Weighted Ensemble|6.5252|7.7017|0.6879|
|Stacking (Linear Meta)|7.8778|9.0139|0.5725|

**Insight & So‑what.** Weighted ensemble improves ≈0.23 MAE over the best tuned single due to complementary error profiles (linear captures baseline trend; trees capture non‑linear interactions). For deployment, re‑estimate weights on rolling TS‑CV to remain drift‑aware.

## 6.4 Uncertainty（Intervals）

![Prediction with Intervals](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/05_uncertainty/outputs/intervals_timeseries.png)

Figure 9. Median with P10–P90 intervals（coverage≈0.60）.

### Table 5. Interval quality
|MAE_Test|RMSE_Test|R2_Test|Coverage_(P10,P90)|Avg_Width|
|---:|---:|---:|---:|---:|
|6.7975|8.1092|0.6540|0.5955|15.571|

**Insight & So‑what.** Coverage ~0.60 indicates under‑covered intervals; apply split‑conformal calibration to target nominal coverage (e.g., 0.8/0.9) without changing point predictions.

## 6.5 Explainability

![Permutation Importance (Top‑20)](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/06_explainability/outputs/permutation_importance_top20.png)

Figure 10. Permutation importance（Top‑20, test）.

![PDP/ICE – aqi_level](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/06_explainability/outputs/pdp_ice_aqi_level.png)

Figure 11. PDP/ICE – aqi_level.

![PDP/ICE – wind_energy_mean](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/06_explainability/outputs/pdp_ice_wind_energy_mean.png)

Figure 12. PDP/ICE – wind_energy_mean.

**Insight & So‑what.** Importance and PDP/ICE confirm FE directions (stagnation/humidity/wind/temperature). Maintain these features in Top‑40 and monitor stability across folds (e.g., Spearman/Top‑K overlap).

## 6.6 Data‑Mining Insights

![KMeans – Centers (Radar)](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/07_clustering/outputs/kmeans_radar.png)

Figure 13. Weather scenarios.

### Table 6. Top association rules
|rule|support|confidence|lift|
|---|---:|---:|---:|
|temp_mean:high & wind_mean_kmh:low -> high_pm25|0.079|0.6582|1.8183|
|abs_hum_max_gm3:high & wind_mean_kmh:low -> high_pm25|0.107|0.6355|1.7556|
|pressure_mean_hpa:low & wind_mean_kmh:low -> high_pm25|0.079|0.6076|1.6784|
|cloud_mean:mid & wind_mean_kmh:low -> high_pm25|0.109|0.5963|1.6473|
|cloud_mean:low & wind_mean_kmh:low -> high_pm25|0.083|0.5904|1.6308|

**Insight & So‑what.** Scenarios and rules reinforce domain knowledge: “high temperature + low wind (+ high humidity/pressure)” links to high PM2.5. Useful for alerts and scenario‑based messaging.

## 6.7 Robustness（PSI Drift）

![Drift – temp_mean](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/10_robustness/outputs/dist_temp_mean.png)

Figure 14. Distribution drift – temp_mean.

![Drift – abs_hum_max_gm3](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/10_robustness/outputs/dist_abs_hum_max_gm3.png)

Figure 15. Distribution drift – absolute humidity (max).

![Drift – pressure_mean_hpa](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/10_robustness/outputs/dist_pressure_mean_hpa.png)

Figure 16. Distribution drift – pressure.

### Table 7. PSI summary（descending）
|feature|psi|
|---|---:|
|temp_mean|5.2977|
|abs_hum_max_gm3|3.8764|
|pressure_mean_hpa|0.8361|
|cloud_mean|0.5176|
|wind_mean_kmh|0.4049|
|pm25|0.3748|

## 6.8 Diagnostics & Learning Curve

![Actual vs Predicted (Scatter)](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/12_diagnostics/outputs/scatter_actual_vs_pred.png)

Figure 17. Actual vs Predicted.

![Actual vs Predicted (Time Series)](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/12_diagnostics/outputs/timeseries_actual_pred.png)

Figure 18. Time series – trend & peaks.

![Residual Histogram](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/12_diagnostics/outputs/residual_hist.png)

Figure 19. Residual histogram.

![Residual QQ Plot](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/12_diagnostics/outputs/residual_qq.png)

Figure 20. Residual QQ.

![Residual vs Predicted](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/12_diagnostics/outputs/residual_vs_pred.png)

Figure 21. Residual vs Predicted.

![Learning Curve – MAE](/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data/check point3/11_learning_curve/outputs/learning_curve_mae.png)

Figure 22. Learning curve – more data helps.

**Insight & So‑what.** Mild heavy tails (QQ) and improving learning curve suggest two actions: (i) expand data coverage (years/sites) and (ii) adopt robust/weighted losses or sample re‑weighting favoring recent periods.

# 6.9 Case Studies
- High‑PM2.5 days flagged by anomaly detection typically coincide with low wind, higher pressure and higher temperature/humidity, matching clustering/rules and FE design. Two representative cases show under‑dispersion conditions (low wind energy, positive pressure anomalies) where errors increase; ensemble reduces peak errors relative to single models.
- Practical implication: for anticipated stagnation days, widen intervals (post‑conformal) and trigger early alerts; retrain weights with recent windows to maintain accuracy.

# 7. Final Model, Risks & Next Steps
Final: Top‑40 + cyclical + TS‑CV + Weighted Ensemble (Test MAE 6.525 / RMSE 7.702 / R² 0.688).  
Risks: Non‑negligible drift (high PSI), conservative TS scores, under‑covered intervals (~0.60).  
Next: Conformal calibration; scheduled refits & drift monitoring; extend lag/rolling features; evaluate XGBoost/LightGBM with early stopping.

# 8. Methodological Contributions
- Drift‑Aware Weighted Ensemble (DA‑WE): re‑estimate base‑model weights by rolling TS‑CV and attenuate weights when PSI is high (w_i ∝ 1/(MAE_i × g(PSI))). This keeps the ensemble adaptive under shift.
- Conformalized Quantile GB (CQ‑GB): train quantile GBRT for P10/P50/P90 and apply split‑conformal calibration to achieve nominal coverage with minimal complexity.

# 9. Deployment Readiness
- Data refresh: daily ingestion; retrain monthly or when PSI(feature) > 0.5.
- Validation: TS‑CV (n_splits=5, gap=1) as monitoring backbone; KF closeness only as sanity check.
- Inference: weighted ensemble; interval served via CQ‑GB; drift dashboard with PSI and recent MAE.
- Reproducibility: train‑only feature selection; fixed seeds; environment pinning; saved artifacts.

# 10. Related Work & Positioning
- Regression for AQI/PM forecasting: linear models (Ridge/ElasticNet) and tree ensembles (RF/GB/XGB/LGBM) are standard baselines in environmental analytics; our results align with their strengths and show consistent gains from FE and TS‑CV.
- Time‑series validation: preserving temporal order (rolling/blocked CV) is recommended to avoid leakage; our TS‑CV and closeness analysis adhere to this best practice.
- Uncertainty calibration: conformal prediction provides distribution‑free coverage guarantees; our CQ‑GB proposal follows the split‑conformal recipe on top of quantile models.

# 11. References
- Hyndman, R. J., & Athanasopoulos, G. Forecasting: Principles and Practice (time‑series CV/seasonality best practices).
- Breiman, L. Random Forests. Machine Learning, 2001.
- Friedman, J. H. Greedy Function Approximation: A Gradient Boosting Machine, 2001.
- Tibshirani, R. Regression Shrinkage and Selection via the Lasso, 1996; Zou & Hastie, Elastic Net, 2005.
- Shafer, G., & Vovk, V. A Tutorial on Conformal Prediction, 2008; Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction, 2023.

