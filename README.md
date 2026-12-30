# heart-disease-dt-knn

Decision Tree vs KNN on the Heart Failure Prediction dataset

###################################################################

This project compares a Decision Tree classifier and a K-Nearest Neighbours classifier on the Kaggle Heart Failure Prediction dataset. The dataset contains 918 patient records with 11 input features and a binary target (HeartDisease), and it can be downloaded from https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction. The data includes numerical features such as Age, RestingBP, and Cholesterol, and categorical features such as Sex, ChestPainType, and ST_Slope. Before training, 172 Cholesterol values of 0 and 1 RestingBP value of 0 are treated as missing and imputed with the median inside a scikit-learn Pipeline, so all preprocessing is fitted on the training set only, and there is no data leakage. The script tunes both models with GridSearchCV, evaluates them using stratified 5-fold cross-validation and a held-out 80:20 test set, and reports accuracy, precision, recall and F1-score. It also saves the figures (boxplots, decision tree, confusion matrices, accuracy vs k) into an output/ folder, which is created automatically. To run it, place heart.csv in the same folder as task1_dt_knn.py and install the required libraries: pandas, numpy, scikit-learn, matplotlib and seaborn.
