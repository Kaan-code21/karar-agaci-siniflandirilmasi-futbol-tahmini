from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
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


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "football_matches.csv"

NUMERIC_COLUMNS = [
    "Home_Shots", "Away_Shots", "Home_Shots_On_Target",
    "Away_Shots_On_Target", "Home_Possession", "Home_Corners",
    "Away_Corners", "Home_Fouls", "Away_Fouls",
    "Home_Yellow_Cards", "Away_Yellow_Cards",
]
CATEGORICAL_COLUMNS = ["League", "Match_Time", "Weather"]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def build_pipeline():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced",
        )),
    ])


@st.cache_resource
def train_model(df):
    X = df.drop(columns=["Result"])
    y = df["Result"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 8, None],
        "classifier__min_samples_split": [2, 4, 6, 8],
        "classifier__min_samples_leaf": [1, 2, 3, 4],
    }
    search = GridSearchCV(
        build_pipeline(),
        grid,
        scoring="f1_weighted",
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)
    report = classification_report(y_test, predictions, output_dict=True)
    return search, X_train, X_test, y_train, y_test, predictions, report


st.set_page_config(
    page_title="Futbol Maç Sonucu Tahmini",
    page_icon="⚽",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem;}
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E8EDF3;
        border-radius: 12px;
        padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

df = load_data()
search, X_train, X_test, y_train, y_test, predictions, report = train_model(df)

with st.sidebar:
    st.title("⚽ Futbol Analizi")
    st.caption("Karar Ağacı Sınıflandırma")
    page = st.radio(
        "Sayfa",
        [
            "Proje Genel Bakış",
            "Veri Seti ve EDA",
            "Model Sonuçları",
            "Maç Sonucu Tahmini",
        ],
    )
    st.divider()
    st.write("**Algoritma**")
    st.write("Decision Tree Classifier")
    st.write("**Veri seti**")
    st.write("Gerçekçi sentetik maç istatistikleri")

if page == "Proje Genel Bakış":
    st.title("Futbol Maç Sonucu Tahmini")
    st.write(
        "Maç içi istatistikler ve lig bilgilerine göre ev sahibinin "
        "**kazanıp kazanamayacağını** Karar Ağacı algoritmasıyla tahmin eden makine öğrenmesi projesi."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam Maç", len(df))
    c2.metric("Özellik Sayısı", len(df.columns) - 1)
    c3.metric("Eğitim Maçı", len(X_train))
    c4.metric("Test Maçı", len(X_test))

    left, right = st.columns(2)
    with left:
        st.subheader("Problem Tanımı")
        st.markdown(
            """
            - Gözetimli ikili sınıflandırma
            - `Ev Sahibi Kazanır`
            - `Ev Sahibi Kazanamaz`
            - Sınıf oranını koruyan eğitim/test ayrımı
            """
        )
    with right:
        st.subheader("Metodoloji")
        st.markdown(
            """
            - Eksik değer doldurma
            - One-Hot Encoding
            - Sayısal ölçeklendirme
            - Pipeline ile veri sızıntısının önlenmesi
            - GridSearchCV ile hiperparametre optimizasyonu
            """
        )

elif page == "Veri Seti ve EDA":
    st.title("Veri Seti ve Keşifçi Veri Analizi")
    tab1, tab2, tab3 = st.tabs(["Veri Önizleme", "Eksik Veriler", "Grafikler"])

    with tab1:
        st.subheader("Veri Seti Boyutu")
        st.write(df.shape)
        st.subheader("İlk 10 Maç")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("İstatistiksel Özet")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    with tab2:
        missing = df.isna().sum().sort_values(ascending=False)
        st.subheader("Eksik Değer Sayıları")
        st.dataframe(missing.rename("Eksik değer"), use_container_width=True)
        fig, ax = plt.subplots(figsize=(12, 5))
        missing.plot(kind="bar", ax=ax, color="#E67E22")
        ax.set_title("Değişkenlere Göre Eksik Değerler")
        ax.set_ylabel("Eksik değer sayısı")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        st.pyplot(fig)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df, x="Result", hue="Result", palette="Set2", ax=ax)
            ax.set_title("Sınıf Dağılımı")
            ax.tick_params(axis="x", rotation=10)
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(data=df, x="Home_Shots_On_Target", hue="Result", kde=True, ax=ax)
            ax.set_title("Ev Sahibi İsabetli Şut Dağılımı")
            st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(data=df, x="Home_Possession", hue="Result", kde=True, ax=ax)
        ax.set_title("Ev Sahibi Topla Oynama Dağılımı")
        st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(11, 7))
        sns.heatmap(
            df[NUMERIC_COLUMNS].corr(),
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            ax=ax,
        )
        ax.set_title("Sayısal Değişkenler Korelasyon Isı Haritası")
        st.pyplot(fig)

elif page == "Model Sonuçları":
    st.title("Model Eğitimi ve Değerlendirme")
    accuracy = accuracy_score(y_test, predictions)
    weighted_f1 = f1_score(y_test, predictions, average="weighted")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{accuracy:.4f}")
    m2.metric("Weighted F1", f"{weighted_f1:.4f}")
    m3.metric("CV En İyi F1", f"{search.best_score_:.4f}")
    m4.metric("Çapraz Doğrulama", "5-Kat")

    st.subheader("En İyi Hiperparametreler")
    st.dataframe(pd.DataFrame([search.best_params_]), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=["Ev Sahibi Kazanır", "Ev Sahibi Kazanamaz"],
            cmap="Blues",
            ax=ax,
            colorbar=False,
        )
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
    with c2:
        st.subheader("Sınıflandırma Raporu")
        st.dataframe(
            pd.DataFrame(report).T.round(4),
            use_container_width=True,
        )

    st.subheader("Karar Ağacı Görselleştirmesi")
    fig, ax = plt.subplots(figsize=(24, 10))
    plot_tree(
        search.best_estimator_.named_steps["classifier"],
        feature_names=search.best_estimator_.named_steps["preprocessor"].get_feature_names_out(),
        class_names=["Ev Sahibi Kazanamaz", "Ev Sahibi Kazanır"],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Eğitilmiş Karar Ağacı")
    st.pyplot(fig)

else:
    st.title("Maç Sonucu Tahmini")
    st.write("Maç istatistiklerini girin; model tahmini ve güven yüzdesini hesaplasın.")

    c1, c2, c3 = st.columns(3)
    with c1:
        home_shots = st.slider("Ev Sahibi Şut", 0, 35, 14)
        away_shots = st.slider("Deplasman Şut", 0, 35, 11)
        home_on_target = st.slider("Ev Sahibi İsabetli Şut", 0, 20, 6)
    with c2:
        away_on_target = st.slider("Deplasman İsabetli Şut", 0, 20, 4)
        home_possession = st.slider("Ev Sahibi Topla Oynama (%)", 30, 70, 52)
        home_corners = st.slider("Ev Sahibi Korner", 0, 15, 5)
    with c3:
        away_corners = st.slider("Deplasman Korner", 0, 15, 4)
        home_fouls = st.slider("Ev Sahibi Faul", 0, 25, 12)
        away_fouls = st.slider("Deplasman Faul", 0, 25, 12)

    c4, c5, c6 = st.columns(3)
    with c4:
        home_yellow = st.slider("Ev Sahibi Sarı Kart", 0, 8, 2)
        away_yellow = st.slider("Deplasman Sarı Kart", 0, 8, 2)
    with c5:
        league = st.selectbox(
            "Lig",
            ["Premier League", "La Liga", "Süper Lig", "Serie A"],
        )
        match_time = st.selectbox("Maç Saati", ["Öğleden Sonra", "Akşam"])
    with c6:
        weather = st.selectbox("Hava Durumu", ["Açık", "Yağmurlu", "Bulutlu"])

    if st.button("Maç Sonucunu Tahmin Et", type="primary"):
        input_row = pd.DataFrame([{
            "Home_Shots": home_shots,
            "Away_Shots": away_shots,
            "Home_Shots_On_Target": home_on_target,
            "Away_Shots_On_Target": away_on_target,
            "Home_Possession": home_possession,
            "Home_Corners": home_corners,
            "Away_Corners": away_corners,
            "Home_Fouls": home_fouls,
            "Away_Fouls": away_fouls,
            "Home_Yellow_Cards": home_yellow,
            "Away_Yellow_Cards": away_yellow,
            "League": league,
            "Match_Time": match_time,
            "Weather": weather,
        }])
        result = search.predict(input_row)[0]
        confidence = search.predict_proba(input_row).max()
        if result == "Ev Sahibi Kazanır":
            st.success(f"**Tahmin:** Ev Sahibi Kazanır — %{confidence * 100:.1f} güven")
        else:
            st.error(f"**Tahmin:** Ev Sahibi Kazanamaz — %{confidence * 100:.1f} güven")
