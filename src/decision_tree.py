from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "football_matches.csv"
PLOTS_DIR = PROJECT_ROOT / "plots"
MODELS_DIR = PROJECT_ROOT / "models"

NUMERIC_COLUMNS = [
    "Home_Shots", "Away_Shots", "Home_Shots_On_Target",
    "Away_Shots_On_Target", "Home_Possession", "Home_Corners",
    "Away_Corners", "Home_Fouls", "Away_Fouls",
    "Home_Yellow_Cards", "Away_Yellow_Cards",
]
CATEGORICAL_COLUMNS = ["League", "Match_Time", "Weather"]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Veri bulunamadı: {DATA_PATH}. "
            "Önce scripts/generate_football_data.py dosyasını çalıştırın."
        )
    return pd.read_csv(DATA_PATH)


def explore_data(df: pd.DataFrame) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("\n=== VERİ SETİ ÖZETİ ===")
    print(f"Boyut: {df.shape}")
    print(f"\nVeri tipleri:\n{df.dtypes}")
    print(f"\nEksik değer sayıları:\n{df.isna().sum()}")
    print(f"\nİstatistiksel özet:\n{df.describe(include='all').T}")
    print(f"\nSınıf dağılımı:\n{df['Result'].value_counts()}")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="Result", hue="Result", palette="Set2", ax=ax)
    ax.set_title("Maç Sonucu Sınıf Dağılımı")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_sinif_dagilimi.png", dpi=150)
    plt.close(fig)

    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    missing.plot(kind="bar", ax=ax, color="coral")
    ax.set_title("Değişkenlere Göre Eksik Değer Sayıları")
    ax.set_ylabel("Eksik değer sayısı")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_eksik_veriler.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.heatmap(df[NUMERIC_COLUMNS].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Sayısal Değişkenler Korelasyon Isı Haritası")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_korelasyon.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(data=df, x="Home_Shots_On_Target", hue="Result", kde=True, ax=axes[0])
    axes[0].set_title("Ev Sahibi İsabetli Şut Dağılımı")
    sns.histplot(data=df, x="Home_Possession", hue="Result", kde=True, ax=axes[1])
    axes[1].set_title("Ev Sahibi Topla Oynama Dağılımı")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_dagilimlar.png", dpi=150)
    plt.close(fig)


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced",
        )),
    ])


def train_and_evaluate(df: pd.DataFrame):
    X = df.drop(columns=["Result"])
    y = df["Result"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 8, None],
        "classifier__min_samples_split": [2, 4, 6, 8],
        "classifier__min_samples_leaf": [1, 2, 3, 4],
    }
    search = GridSearchCV(
        build_pipeline(),
        param_grid,
        scoring="f1_weighted",
        cv=5,
        n_jobs=-1,
        return_train_score=True,
    )
    search.fit(X_train, y_train)

    y_pred = search.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print("\n=== EĞİTİM / TEST AYRIMI ===")
    print(f"Eğitim örneği: {len(X_train)}")
    print(f"Test örneği: {len(X_test)}")
    print("\n=== EN İYİ PARAMETRELER ===")
    print(search.best_params_)
    print(f"CV En İyi Weighted F1: {search.best_score_:.4f}")
    print("\n=== TEST METRİKLERİ ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("\n" + classification_report(y_test, y_pred))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=["Ev Sahibi Kazanır", "Ev Sahibi Kazanamaz"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Karar Ağacı Karmaşıklık Matrisi")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_karmasiklik_matrisi.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(24, 10))
    classifier = search.best_estimator_.named_steps["classifier"]
    feature_names = search.best_estimator_.named_steps["preprocessor"].get_feature_names_out()
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=["Ev Sahibi Kazanamaz", "Ev Sahibi Kazanır"],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Eğitilmiş Karar Ağacı")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_karar_agaci.png", dpi=150)
    plt.close(fig)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "football_decision_tree.joblib"
    joblib.dump(search.best_estimator_, model_path)
    print(f"\nModel kaydedildi: {model_path}")
    return search, X_train, X_test, y_train, y_test, y_pred


def main() -> None:
    df = load_data()
    explore_data(df)
    train_and_evaluate(df)


if __name__ == "__main__":
    main()
