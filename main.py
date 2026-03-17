"""
Weather Rain Prediction - Ensemble Model Comparison
Compares Random Forest and AdaBoost with different n_estimators values.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score


def load_and_preprocess_data(filepath: str):
    """Load dataset, drop missing values, and encode categorical columns."""
    # Load the weather dataset from CSV
    df = pd.read_csv(filepath)
    # Remove rows with any missing values
    df = df.dropna()
    # Encode categorical columns using LabelEncoder
    for col in df.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    # Feature/target split: X = all except RainTomorrow, y = RainTomorrow
    X = df.drop(columns=["RainTomorrow"])
    y = df["RainTomorrow"]
    return X, y


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Create, train, and evaluate all four models."""
    models = {
        "RF (n=2)": RandomForestClassifier(n_estimators=2, max_features=2, random_state=42),
        "RF (n=200)": RandomForestClassifier(n_estimators=200, max_features=2, random_state=42),
        "AdaBoost (n=2)": AdaBoostClassifier(n_estimators=2, random_state=42),
        "AdaBoost (n=200)": AdaBoostClassifier(n_estimators=200, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        results[name] = {"model": model, "accuracy": acc}
    return results


def run_cross_validation(X, y, results, cv=5):
    """Run 5-fold cross-validation for each model."""
    cv_results = {}
    for name, data in results.items():
        scores = cross_val_score(data["model"], X, y, cv=cv)
        cv_results[name] = {"scores": scores, "mean": scores.mean()}
    return cv_results


def print_results(results, cv_results):
    """Print test accuracy, CV scores, and model comparisons."""
    print("=" * 60)
    print("TEST ACCURACY")
    print("=" * 60)
    for name, data in results.items():
        print(f"  {name}: {data['accuracy']:.4f}")
    print()
    print("=" * 60)
    print("5-FOLD CROSS-VALIDATION")
    print("=" * 60)
    for name, data in cv_results.items():
        print(f"\n  {name}:")
        print(f"    Scores: {[f'{s:.4f}' for s in data['scores']]}")
        print(f"    Mean:   {data['mean']:.4f}")
    print()
    print("=" * 60)
    print("COMPARISON")
    print("=" * 60)
    rf2 = results["RF (n=2)"]["accuracy"]
    ab2 = results["AdaBoost (n=2)"]["accuracy"]
    rf200 = results["RF (n=200)"]["accuracy"]
    ab200 = results["AdaBoost (n=200)"]["accuracy"]
    print(f"\n  a) n_estimators = 2:  RF {rf2:.4f} vs AdaBoost {ab2:.4f}")
    winner2 = "RF" if rf2 >= ab2 else "AdaBoost"
    print(f"     -> {winner2} performs better")
    print(f"\n  b) n_estimators = 200: RF {rf200:.4f} vs AdaBoost {ab200:.4f}")
    winner200 = "RF" if rf200 >= ab200 else "AdaBoost"
    print(f"     -> {winner200} performs better")
    print()


def main():
    # 1. Load and preprocess data
    X, y = load_and_preprocess_data("data/weather.csv")
    # 2. Train/test split: 80/20 with random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # 3. Train all four models and compute test accuracy
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    # 4. 5-fold cross-validation for each model
    cv_results = run_cross_validation(X, y, results, cv=5)
    # 5. Print all results and comparisons
    print_results(results, cv_results)


if __name__ == "__main__":
    main()
