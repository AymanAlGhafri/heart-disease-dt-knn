# Task 1: Decision Tree vs KNN on the Kaggle Heart Failure Prediction dataset
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, cross_val_score)
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix, accuracy_score, roc_curve)

os.makedirs('output', exist_ok=True)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# load the data and check its size, class balance and duplicates
df = pd.read_csv('heart.csv')
print("Shape:", df.shape)
print("Target distribution:\n", df['HeartDisease'].value_counts(normalize=True))
print("Duplicates:", df.duplicated().sum())

# a cholesterol or blood pressure of 0 is impossible, so treat it as missing
for col in ['Cholesterol', 'RestingBP']:
    n_zero = (df[col] == 0).sum()
    print(f"{col}: {n_zero} zero values marked as missing")
    df[col] = df[col].replace(0, np.nan)

# separate the inputs from the target, and list text and number columns
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']
cat_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
num_cols = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']

# split before any preprocessing, so the test set stays unseen (no leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# check outliers with boxplots and the IQR rule (they are kept, not deleted)
for col in num_cols:
    if col == 'FastingBS':   # only 0 or 1, so the IQR rule does not work here
        continue
    plt.figure()
    sns.boxplot(x=X_train[col].dropna())
    plt.title(f'Boxplot (training set): {col}')
    plt.tight_layout()
    plt.savefig(f'output/boxplot_{col}.png')
    plt.close()

    q1, q3 = X_train[col].dropna().quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((X_train[col] < lo) | (X_train[col] > hi)).sum()
    print(f"{col}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
          f"bounds=({lo:.2f}, {hi:.2f}), outliers in train={n_out}")

# fill missing numbers with the median, then scale them because KNN uses distances
# text columns are turned into 0/1 columns
numeric_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_pipe = Pipeline([
    ('onehot', OneHotEncoder(drop='first', sparse_output=False))
])
preprocessor = ColumnTransformer([
    ('num', numeric_pipe, num_cols),
    ('cat', categorical_pipe, cat_cols)
])

# entropy makes the tree choose splits by information gain
dt = Pipeline([
    ('pre', preprocessor),
    ('clf', DecisionTreeClassifier(criterion='entropy', random_state=RANDOM_STATE))
])
knn = Pipeline([
    ('pre', preprocessor),
    ('clf', KNeighborsClassifier())
])

# settings to try for each model
dt_grid = {'clf__max_depth': [3, 4, 5, 6, 8, 10, None],
           'clf__min_samples_split': [2, 5, 10]}
knn_grid = {'clf__n_neighbors': list(range(1, 21)),
            'clf__weights': ['uniform', 'distance']}

# 5 folds that keep the same class balance in every fold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
# GridSearchCV tries every setting and keeps the one with the best CV accuracy
dt_search = GridSearchCV(dt, dt_grid, cv=cv, scoring='accuracy', n_jobs=-1)
knn_search = GridSearchCV(knn, knn_grid, cv=cv, scoring='accuracy', n_jobs=-1)
dt_search.fit(X_train, y_train)
knn_search.fit(X_train, y_train)

print("DT best params:", dt_search.best_params_)
print("KNN best params:", knn_search.best_params_)

# 5-fold accuracy of the best models, using the training set only
dt_cv = cross_val_score(dt_search.best_estimator_, X_train, y_train,
                        cv=cv, scoring='accuracy')
knn_cv = cross_val_score(knn_search.best_estimator_, X_train, y_train,
                         cv=cv, scoring='accuracy')
print(f"DT CV: {dt_cv.mean():.4f} +/- {dt_cv.std():.4f}")
print(f"KNN CV: {knn_cv.mean():.4f} +/- {knn_cv.std():.4f}")

# paired t-test: is the difference between the fold accuracies significant?
t_stat, p_val = stats.ttest_rel(dt_cv, knn_cv)
print(f"Paired t-test: t={t_stat:.4f}, p={p_val:.4f}")

# final check on the test set: accuracy, precision, recall, F1, AUC
dt_best = dt_search.best_estimator_
knn_best = knn_search.best_estimator_
dt_best.fit(X_train, y_train)
knn_best.fit(X_train, y_train)

for name, model in [('Decision Tree', dt_best), ('KNN', knn_best)]:
    y_pred = model.predict(X_test)
    print(f"\n{name} test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))
    print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{name} - Confusion Matrix')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.savefig(f'output/confusion_matrix_{name.replace(" ", "_").lower()}.png')
    plt.close()

# McNemar compares the patients where only one of the two models was right
dt_pred = dt_best.predict(X_test)
knn_pred = knn_best.predict(X_test)
table = np.zeros((2, 2), dtype=int)
table[0, 0] = np.sum((dt_pred == y_test) & (knn_pred == y_test))
table[0, 1] = np.sum((dt_pred == y_test) & (knn_pred != y_test))
table[1, 0] = np.sum((dt_pred != y_test) & (knn_pred == y_test))
table[1, 1] = np.sum((dt_pred != y_test) & (knn_pred != y_test))
result = mcnemar(table, exact=False, correction=True)
print(f"McNemar: statistic={result.statistic:.4f}, p={result.pvalue:.4f}")

# try k = 1 to 20 on the training set only, so the test set does not affect the choice of k
ks, accs = [], []
for k in range(1, 21):
    m = Pipeline([('pre', preprocessor),
                  ('clf', KNeighborsClassifier(n_neighbors=k))])
    scores = cross_val_score(m, X_train, y_train, cv=cv, scoring='accuracy')
    ks.append(k); accs.append(scores.mean())
plt.figure()
plt.plot(ks, accs, marker='o')
plt.xlabel('k'); plt.ylabel('CV accuracy')
plt.title('KNN accuracy vs k (5-fold CV on training set)')
plt.savefig('output/knn_accuracy_vs_k.png')
plt.close()

# draw the tree and print its root node, size and rules
dt_clf = dt_best.named_steps['clf']
feature_names = (num_cols +
                 list(dt_best.named_steps['pre']
                      .named_transformers_['cat']
                      .named_steps['onehot']
                      .get_feature_names_out(cat_cols)))
plt.figure(figsize=(20, 10))
plot_tree(dt_clf, feature_names=feature_names, class_names=['No', 'Yes'],
          filled=True, rounded=True, fontsize=8)
plt.savefig('output/decision_tree.png', dpi=150, bbox_inches='tight')
plt.close()

print("Root feature:", feature_names[dt_clf.tree_.feature[0]])
print("Root impurity (entropy):", dt_clf.tree_.impurity[0])
print("Tree depth:", dt_clf.get_depth(), "Leaves:", dt_clf.get_n_leaves())
print(export_text(dt_clf, feature_names=feature_names))

# information gain = entropy before the split - weighted entropy after it
def entropy(p):
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def info_gain(x_col, y, threshold):
    parent = entropy(y.value_counts(normalize=True).values)
    left = y[x_col <= threshold]
    right = y[x_col > threshold]
    n = len(y)
    child = ((len(left) / n) * entropy(left.value_counts(normalize=True).values)
             + (len(right) / n) * entropy(right.value_counts(normalize=True).values))
    return parent - child

root_idx = dt_clf.tree_.feature[0]
root_name = feature_names[root_idx]
root_thr = dt_clf.tree_.threshold[0]
X_train_enc = dt_best.named_steps['pre'].transform(X_train)
ig = info_gain(X_train_enc[:, root_idx], y_train, root_thr)
print(f"Root feature: {root_name}")
print(f"Root threshold: {root_thr:.4f}")
print(f"Entropy before split: {entropy(y_train.value_counts(normalize=True).values):.4f}")
print(f"Information gain at root: {ig:.4f}")

# a tree with no depth limit, to see how much it overfits
dt_unpruned = Pipeline([
    ('pre', preprocessor),
    ('clf', DecisionTreeClassifier(criterion='entropy', random_state=RANDOM_STATE))
])
dt_unpruned.fit(X_train, y_train)
un_cv = cross_val_score(dt_unpruned, X_train, y_train, cv=cv, scoring='accuracy')
un_pred = dt_unpruned.predict(X_test)
un_clf = dt_unpruned.named_steps['clf']
print(f"Unpruned DT CV: {un_cv.mean():.4f} +/- {un_cv.std():.4f}")
print(f"Unpruned DT test accuracy: {accuracy_score(y_test, un_pred):.4f}")
print(f"Unpruned DT depth: {un_clf.get_depth()}, leaves: {un_clf.get_n_leaves()}")

# ROC curves of both models on the test set
plt.figure()
for name, model in [('Decision Tree', dt_best), ('KNN', knn_best)]:
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend()
plt.savefig('output/roc_curves.png')
plt.close()

# ---- extra checks (they do not change the main models) ----
from sklearn.model_selection import RepeatedStratifiedKFold

def make_model(numeric_step, clf):
    pre = ColumnTransformer([('num', numeric_step, num_cols),
                             ('cat', categorical_pipe, cat_cols)])
    return Pipeline([('pre', pre), ('clf', clf)])

# check 1: KNN with k = 9 but no scaling, to see how much scaling matters
knn_raw = make_model(SimpleImputer(strategy='median'), KNeighborsClassifier(n_neighbors=9))
raw_cv = cross_val_score(knn_raw, X_train, y_train, cv=cv, scoring='accuracy')
print(f"\nKNN without scaling, CV: {raw_cv.mean():.4f}")

# check 2: are the missing cholesterol values random, or linked to the disease?
missing = df['Cholesterol'].isna()
print(f"Disease rate, cholesterol missing: {y[missing].mean():.4f}")
print(f"Disease rate, cholesterol present: {y[~missing].mean():.4f}")
for name, clf in [('DT', DecisionTreeClassifier(criterion='entropy', max_depth=4,
                                                random_state=RANDOM_STATE)),
                  ('KNN', KNeighborsClassifier(n_neighbors=9))]:
    # add_indicator adds a 0/1 column that marks the missing values
    step = Pipeline([('imputer', SimpleImputer(strategy='median', add_indicator=True)),
                     ('scaler', StandardScaler())])
    s = cross_val_score(make_model(step, clf), X_train, y_train, cv=cv, scoring='accuracy')
    print(f"{name} with missing-value indicator, CV: {s.mean():.4f}")

# check 3: repeat the 5-fold CV 10 times, because one split can be lucky
rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
dt_rep = cross_val_score(dt_best, X_train, y_train, cv=rep, scoring='accuracy')
knn_rep = cross_val_score(knn_best, X_train, y_train, cv=rep, scoring='accuracy')
print(f"Repeated CV: DT {dt_rep.mean():.4f}, KNN {knn_rep.mean():.4f}")
print(f"KNN better in {(knn_rep > dt_rep).sum()} of 50, equal in {(knn_rep == dt_rep).sum()}")

# check 4: train the same tree without scaling, so the plot shows real units
dt_units = make_model(SimpleImputer(strategy='median'),
                      DecisionTreeClassifier(criterion='entropy', max_depth=4,
                                             random_state=RANDOM_STATE))
dt_units.fit(X_train, y_train)
print("Same test predictions as the scaled tree:",
      (dt_units.predict(X_test) == dt_pred).all())
plt.figure(figsize=(30, 12))
plot_tree(dt_units.named_steps['clf'], feature_names=feature_names, class_names=['No', 'Yes'],
          filled=True, rounded=True, fontsize=10)
plt.savefig('output/decision_tree_real_units.png', dpi=110, bbox_inches='tight')
plt.close()
