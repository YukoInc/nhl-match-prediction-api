import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# -----------------------------
# Константы
# -----------------------------

DATASET_PATH = "nhl_dataset.csv"
MODEL_PATH = "model.pkl"

FEATURES = [
    "cum_wins",
    "season_win_pct",
    "rolling_shots_10",
    "rolling_faceoff_win_pct_10",
    "opp_season_win_pct",
    "opp_rolling_shots_10",
    "is_home"
]

TARGET = "won"

# -----------------------------
# Работа с данными
# -----------------------------


def load_data(path: str) -> pd.DataFrame:
    """Загружает датасет и удаляет строки с пропусками."""

    df = pd.read_csv(path)
    df = df.dropna(subset=FEATURES + [TARGET])

    return df


def prepare_data(df: pd.DataFrame):
    """Разделяет данные на обучающую и тестовую выборки."""

    X = df[FEATURES]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,      # сохраняет баланс классов
    )


# -----------------------------
# Работа с моделью
# -----------------------------


def train_model(X_train, y_train) -> RandomForestClassifier:
    """Обучает модель Random Forest."""

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth = 10,
        min_samples_split = 10,
        random_state=42,
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    """Оценивает качество модели."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy:.3f}\n")

    print(classification_report(y_test, predictions))

    print("\nFeature importance:\n")

    importance = sorted(
        zip(FEATURES, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )

    for feature, score in importance:
        print(f"{feature:<35} {score:.3f}")


def save_model(model, path: str):
    """Сохраняет модель."""

    joblib.dump(model, path)

    print(f"Model saved to '{path}'")


# -----------------------------
# Основной сценарий
# -----------------------------


def main():

    print("Loading dataset...")

    df = load_data(DATASET_PATH)

    print(f"Dataset contains {len(df)} rows.")

    X_train, X_test, y_train, y_test = prepare_data(df)

    print("Training model...")

    model = train_model(X_train, y_train)

    print("Evaluating model...")

    evaluate_model(model, X_test, y_test)

    save_model(model, MODEL_PATH)

    print("Done!")


if __name__ == "__main__":
    main()

