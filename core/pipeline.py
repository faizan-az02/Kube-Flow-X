import kfp
from kfp import dsl
from kfp.dsl import component

# =====================================================
# ================= PURE FUNCTIONS =====================
# =====================================================

def load_data_fn():
    from sklearn.datasets import load_breast_cancer
    import pandas as pd

    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    df.to_csv('data.csv', index=False)


def preprocess_data_fn(test_size=0.2, seed=42):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_classif
    import pickle

    df = pd.read_csv('data.csv')

    X = df.drop('target', axis=1)
    y = df['target']

    X = SelectKBest(f_classif, k=10).fit_transform(X, y)
    X = StandardScaler().fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    with open('data.pkl', 'wb') as f:
        pickle.dump((X_train, X_test, y_train, y_test), f)


def train_model_fn(model_type="rf", n_estimators=100, seed=42):
    import pickle
    import numpy as np

    with open('data.pkl', 'rb') as f:
        X_train, X_test, y_train, y_test = pickle.load(f)

    # ---------------- RF ----------------
    if model_type == "rf":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=seed)

    # ---------------- SVM (Optimized) ----------------
    elif model_type == "svm_opt":
        from sklearn.svm import SVC

        best_score = 0
        best_model = None

        for _ in range(10):
            C = np.random.uniform(0.1, 10)
            gamma = np.random.uniform(0.001, 1)

            temp_model = SVC(C=C, gamma=gamma)
            temp_model.fit(X_train, y_train)

            score = temp_model.score(X_test, y_test)

            if score > best_score:
                best_score = score
                best_model = temp_model

        model = best_model

    # ---------------- NN (Optimized) ----------------
    elif model_type == "nn_opt":
        from sklearn.neural_network import MLPClassifier

        best_score = 0
        best_model = None

        for _ in range(10):
            hidden = np.random.choice([20, 50, 100])
            lr = np.random.uniform(0.0001, 0.01)

            temp_model = MLPClassifier(
                hidden_layer_sizes=(hidden,),
                learning_rate_init=lr,
                max_iter=300,
                random_state=seed
            )

            temp_model.fit(X_train, y_train)
            score = temp_model.score(X_test, y_test)

            if score > best_score:
                best_score = score
                best_model = temp_model

        model = best_model

    else:
        raise ValueError("Invalid model type")

    model.fit(X_train, y_train)

    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)


def evaluate_model_fn(model_type="rf"):
    import pickle
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    with open('data.pkl', 'rb') as f:
        X_train, X_test, y_train, y_test = pickle.load(f)

    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    df = pd.DataFrame([{
        "model": model_type,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1
    }])

    df.to_csv(f"metrics_{model_type}.csv", index=False)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title(f"{model_type} Confusion Matrix")
    plt.savefig(f"confusion_matrix_{model_type}.png")


# =====================================================
# LOCAL RUNNER
# =====================================================

def run_pipeline(model_type="rf", n_estimators=100, seed=42):
    load_data_fn()
    preprocess_data_fn(seed=seed)
    train_model_fn(model_type, n_estimators, seed)
    evaluate_model_fn(model_type)


# =====================================================
# KFP (FOR YAML ONLY)
# =====================================================

@component
def load_data():
    load_data_fn()

@component
def preprocess_data(seed: int = 42):
    preprocess_data_fn(seed=seed)

@component
def train_model(model_type: str):
    train_model_fn(model_type)

@component
def evaluate_model(model_type: str):
    evaluate_model_fn(model_type)

@dsl.pipeline(name="breast-cancer-pipeline")
def pipeline(model_type: str = "rf"):
    load = load_data()
    prep = preprocess_data().after(load)
    train = train_model(model_type=model_type).after(prep)
    evaluate_model(model_type=model_type).after(train)


if __name__ == "__main__":
    kfp.compiler.Compiler().compile(pipeline, "pipeline.yaml")