import joblib
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy en prueba: {acc:.4f}")

    artifact = {"model": clf, "target_names": iris.target_names.tolist()}
    joblib.dump(artifact, "iris_decision_tree.joblib")
    print("Modelo exportado en: iris_decision_tree.joblib")


if __name__ == "__main__":
    main()
