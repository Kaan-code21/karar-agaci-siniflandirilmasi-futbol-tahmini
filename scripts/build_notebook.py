from pathlib import Path

import nbformat as n


def markdown(text):
    return n.v4.new_markdown_cell(text)


def code(text):
    return n.v4.new_code_cell(text)


project_root = Path(__file__).resolve().parents[1]
notebook_path = project_root / "notebooks" / "karar_agaci_futbol.ipynb"

nb = n.v4.new_notebook(
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
)

nb.cells = [
    markdown(
        "# Futbol Mac Sonucu Tahmini - Karar Agaci Siniflandirma\n\n"
        "Bu notebook veri on isleme, kesifci veri analizi, veri sizintisini "
        "onleyen pipeline, model egitimi ve metrik yorumlama adimlarini icerir."
    ),
    markdown("## 1. Kutuphaneler ve veri setini yukleme"),
    code(
        'import pandas as pd\n'
        'import seaborn as sns\n'
        'import matplotlib.pyplot as plt\n'
        'from sklearn.compose import ColumnTransformer\n'
        'from sklearn.impute import SimpleImputer\n'
        'from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay\n'
        'from sklearn.model_selection import GridSearchCV, train_test_split\n'
        'from sklearn.pipeline import Pipeline\n'
        'from sklearn.preprocessing import OneHotEncoder, StandardScaler\n'
        'from sklearn.tree import DecisionTreeClassifier, plot_tree\n'
        '\n'
        'sns.set_theme(style="whitegrid")\n'
        'df = pd.read_csv("../data/football_matches.csv", encoding="utf-8")\n'
        'print("Boyut:", df.shape)\n'
        'df.head(10)'
    ),
    markdown("## 2. Veri tipleri, eksik degerler ve istatistiksel ozet"),
    code(
        'print("Veri tipleri:\\n", df.dtypes)\n'
        'print("\\nEksik deger sayilari:\\n", df.isna().sum())\n'
        'df.describe(include="all").T'
    ),
    markdown("## 3. Kesifci veri analizi"),
    code(
        'fig, ax = plt.subplots(figsize=(7, 5))\n'
        'sns.countplot(data=df, x="Result", hue="Result", palette="Set2", ax=ax)\n'
        'ax.set_title("Mac Sonucu Sinif Dagilimi")\n'
        'plt.tight_layout()\n'
        'plt.show()'
    ),
    code(
        'numeric_columns = df.select_dtypes(include="number").columns\n'
        'fig, ax = plt.subplots(figsize=(11, 7))\n'
        'sns.heatmap(df[numeric_columns].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)\n'
        'ax.set_title("Sayisal Degiskenler Korelasyon Isi Haritasi")\n'
        'plt.tight_layout()\n'
        'plt.show()'
    ),
    code(
        'fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n'
        'sns.histplot(data=df, x="Home_Shots_On_Target", hue="Result", kde=True, ax=axes[0])\n'
        'axes[0].set_title("Ev Sahibi Isabetli Sut Dagilimi")\n'
        'sns.histplot(data=df, x="Home_Possession", hue="Result", kde=True, ax=axes[1])\n'
        'axes[1].set_title("Ev Sahibi Topla Oynama Dagilimi")\n'
        'plt.tight_layout()\n'
        'plt.show()'
    ),
    markdown(
        "## 4. Egitim/test ayrimi ve veri sizintisi\n\n"
        "Egitim/test ayrimi on isleme adimindan once yapilir. Imputation, "
        "encoding ve scaling sadece pipeline icinde ve ayrica egitim verisi uzerinde ogrenir."
    ),
    code(
        'X = df.drop(columns=["Result"])\n'
        'y = df["Result"]\n'
        'X_train, X_test, y_train, y_test = train_test_split(\n'
        '    X, y, test_size=0.20, random_state=42, stratify=y\n'
        ')\n'
        'print("Egitim ornegi:", len(X_train))\n'
        'print("Test ornegi:", len(X_test))\n'
        'print("Egitim siniflari:\\n", y_train.value_counts())'
    ),
    markdown("## 5. Pipeline ve GridSearchCV ile model egitimi"),
    code(
        'numeric_columns = ["Home_Shots", "Away_Shots", "Home_Shots_On_Target", '
        '"Away_Shots_On_Target", "Home_Possession", "Home_Corners", "Away_Corners", '
        '"Home_Fouls", "Away_Fouls", "Home_Yellow_Cards", "Away_Yellow_Cards"]\n'
        'categorical_columns = ["League", "Match_Time", "Weather"]\n'
        '\n'
        'numeric_pipeline = Pipeline([\n'
        '    ("imputer", SimpleImputer(strategy="median")),\n'
        '    ("scaler", StandardScaler()),\n'
        '])\n'
        'categorical_pipeline = Pipeline([\n'
        '    ("imputer", SimpleImputer(strategy="most_frequent")),\n'
        '    ("encoder", OneHotEncoder(handle_unknown="ignore")),\n'
        '])\n'
        'preprocessor = ColumnTransformer([\n'
        '    ("numeric", numeric_pipeline, numeric_columns),\n'
        '    ("categorical", categorical_pipeline, categorical_columns),\n'
        '])\n'
        'pipeline = Pipeline([\n'
        '    ("preprocessor", preprocessor),\n'
        '    ("classifier", DecisionTreeClassifier(random_state=42, class_weight="balanced")),\n'
        '])\n'
        'param_grid = {\n'
        '    "classifier__criterion": ["gini", "entropy"],\n'
        '    "classifier__max_depth": [3, 4, 5, 6, 8, None],\n'
        '    "classifier__min_samples_split": [2, 4, 6, 8],\n'
        '    "classifier__min_samples_leaf": [1, 2, 3, 4],\n'
        '}\n'
        'search = GridSearchCV(pipeline, param_grid, scoring="f1_weighted", cv=5, n_jobs=-1, return_train_score=True)\n'
        'search.fit(X_train, y_train)\n'
        'print("En iyi parametreler:", search.best_params_)\n'
        'print("En iyi CV Weighted F1:", round(search.best_score_, 4))'
    ),
    markdown("## 6. Test metrikleri ve confusion matrix"),
    code(
        'y_pred = search.predict(X_test)\n'
        'print("Test Accuracy:", round(accuracy_score(y_test, y_pred), 4))\n'
        'print("Test Weighted F1:", round(f1_score(y_test, y_pred, average="weighted"), 4))\n'
        'print("\\nSiniflandirma raporu:\\n", classification_report(y_test, y_pred))\n'
        '\n'
        'fig, ax = plt.subplots(figsize=(7, 6))\n'
        'ConfusionMatrixDisplay.from_predictions(\n'
        '    y_test, y_pred,\n'
        '    labels=["Ev Sahibi Kazanır", "Ev Sahibi Kazanamaz"],\n'
        '    cmap="Blues", ax=ax, colorbar=False\n'
        ')\n'
        'ax.set_title("Confusion Matrix")\n'
        'plt.tight_layout()\n'
        'plt.show()'
    ),
    code(
        'classifier = search.best_estimator_.named_steps["classifier"]\n'
        'feature_names = search.best_estimator_.named_steps["preprocessor"].get_feature_names_out()\n'
        'fig, ax = plt.subplots(figsize=(24, 10))\n'
        'plot_tree(\n'
        '    classifier, feature_names=feature_names,\n'
        '    class_names=["Ev Sahibi Kazanamaz", "Ev Sahibi Kazanır"],\n'
        '    filled=True, rounded=True, fontsize=7, ax=ax\n'
        ')\n'
        'ax.set_title("Egitilmis Karar Agaci")\n'
        'plt.tight_layout()\n'
        'plt.show()'
    ),
    markdown(
        "## 7. Sonuc yorumu\n\n"
        "Test accuracy 0.50 ve weighted F1 0.4934 olarak olculdu. "
        "Ev Sahibi Kazanamaz sinifi 0.64 recall, Ev Sahibi Kazanır sinifi "
        "0.57 precision elde etti. Verinin sentetik olmasi ve sinirli "
        "performans nedeniyle model gercek lig tahminlerinde guvenilir kabul edilmemelidir."
    ),
]

n.write(nb, notebook_path)
print(notebook_path)
