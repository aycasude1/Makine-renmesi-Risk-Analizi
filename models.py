import time
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score
from sklearn.utils.class_weight import compute_class_weight

from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


def get_model(name, class_weights):

    models = {
        "GNB": GaussianNB(),
        "SVM": SVC(kernel="linear", max_iter=1000, class_weight="balanced"),
        "AdaBoost": AdaBoostClassifier(algorithm="SAMME"),
        "DT": DecisionTreeClassifier(class_weight=class_weights),
        "KNN": KNeighborsClassifier(),
        "RF": RandomForestClassifier(class_weight=class_weights),
        "GB": GradientBoostingClassifier()
    }

    return models[name]


def train_single_model(df, model_name):

    X = df.drop("target_fuzzy", axis=1)
    y = df["target_fuzzy"].replace({0:0, 0.5:2, 1:1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))

    model = get_model(model_name, class_weights)

    start = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    end = time.time()

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "time": end - start
    }

    return model, results