from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "football_matches.csv"
MODEL_PATH = ROOT / "models" / "football_decision_tree.joblib"

NUMERIC_COLUMNS = [
    "Home_Shots",
    "Away_Shots",
    "Home_Shots_On_Target",
    "Away_Shots_On_Target",
    "Home_Possession",
    "Home_Corners",
    "Away_Corners",
    "Home_Fouls",
    "Away_Fouls",
    "Home_Yellow_Cards",
    "Away_Yellow_Cards",
]
CATEGORICAL_COLUMNS = ["League", "Match_Time", "Weather"]


@st.cache_data(show_spinner=False)
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner=False)
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    df = load_data()
    X = df.drop(columns=["Result"])
    y = df["Result"]
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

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
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            min_samples_split=4,
            min_samples_leaf=1,
            random_state=42,
            class_weight="balanced",
        )),
    ])
    model.fit(X_train, y_train)
    return model


@st.cache_data(show_spinner=False)
def evaluate_model():
    df = load_data()
    X = df.drop(columns=["Result"])
    y = df["Result"]
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    model = load_model()
    predictions = model.predict(X_test)
    report = classification_report(y_test, predictions, output_dict=True)
    return (
        X_test,
        y_test,
        predictions,
        report,
        accuracy_score(y_test, predictions),
        f1_score(y_test, predictions, average="weighted"),
    )


st.set_page_config(
    page_title="Futbol Maç Sonucu Tahmini",
    page_icon="⚽",
    layout="wide",
)

sns.set_theme(style="whitegrid")
df = load_data()
model = load_model()
X_test, y_test, predictions, report, accuracy, weighted_f1 = evaluate_model()

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px;
    }
    .small-note { color: #64748b; font-size: 0.92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚽ Futbol Analizi")
    st.caption("Karar Ağacı Sınıflandırma")
    page = st.radio(
        "Sayfa",
        [
            "Proje Genel Bakış",
            "Veri Seti ve EDA",
            "Model Sonuçları",
            "Özellik Analizi",
            "Maç Sonucu Tahmini",
        ],
    )
    st.divider()
    st.write("**Algoritma**")
    st.write("Decision Tree")
    st.write("**Veri türü**")
    st.write("Sentetik maç verisi")
    st.warning("Gerçek lig tahminlerinde kullanılmaz.")


if page == "Proje Genel Bakış":
    st.title("Futbol Maç Sonucu Tahmini")
    st.write(
        "Maç istatistikleri, lig ve hava bilgilerine göre ev sahibinin "
        "`Ev Sahibi Kazanır` veya `Ev Sahibi Kazanamaz` sonucuna sahip olup olmayacağını tahmin eden karar ağacı projesi."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam Maç", len(df))
    c2.metric("Özellik Sayısı", len(df.columns) - 1)
    c3.metric("Eğitim Maçı", 320)
    c4.metric("Test Maçı", len(X_test))

    left, right = st.columns(2)
    with left:
        st.subheader("Problem Tanımı")
        st.markdown(
            """
            - Gözetimli ikili sınıflandırma
            - Hedef değişken: `Result`
            - `Ev Sahibi Kazanır`
            - `Ev Sahibi Kazanamaz`
            - Sınıflar oranı koruyan eğitim/test ayrımı
            """
        )
    with right:
        st.subheader("Metodoloji")
        st.markdown(
            """
            - Eksik değer doldurma
            - One-Hot Encoding
            - Sayısal ölçeklendirme
            - Pipeline ile veri sızıntısını önleme
            - 5 katlı çapraz doğrulama
            """
        )

    st.subheader("Veri Seti Kaynağı")
    st.info(
        "Veri seti, `scripts/generate_football_data.py` betiği tarafından "
        "tekrarlanabilir kurallarla üretilmiş sentetik futbol verisidir."
    )

    st.subheader("Model Performans Özeti")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy", f"{accuracy:.4f}")
    m2.metric("Weighted F1", f"{weighted_f1:.4f}")
    m3.metric("Model", "Decision Tree")


elif page == "Veri Seti ve EDA":
    st.title("Veri Seti ve Keşifçi Veri Analizi")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Veri Önizleme", "Eksik Değerler", "Grafikler", "Kaynak Kod"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        c1.metric("Satır Sayısı", df.shape[0])
        c2.metric("Sütun Sayısı", df.shape[1])
        st.subheader("İlk 10 Maç")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("İstatistiksel Özet")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    with tab2:
        missing = df.isna().sum().sort_values(ascending=False)
        c1, c2 = st.columns([1, 2])
        c1.metric("Toplam Eksik Hücre", int(df.isna().sum().sum()))
        c2.metric("Eksik Hücre Oranı", f"%{df.isna().mean().mean() * 100:.2f}")
        st.dataframe(missing.rename("Eksik değer"), use_container_width=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        missing.plot(kind="bar", ax=ax, color="#e67e22")
        ax.set_title("Değişkenlere Göre Eksik Değerler")
        ax.set_ylabel("Eksik değer sayısı")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df, x="Result", hue="Result", palette="Set2", ax=ax)
            ax.set_title("Sınıf Dağılımı")
            ax.tick_params(axis="x", rotation=10)
            st.pyplot(fig, clear_figure=True)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(data=df, x="Home_Shots_On_Target", hue="Result", kde=True, ax=ax)
            ax.set_title("Ev Sahibi İsabetli Şut Dağılımı")
            st.pyplot(fig, clear_figure=True)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(data=df, x="Home_Possession", hue="Result", kde=True, ax=ax)
        ax.set_title("Ev Sahibi Topla Oynama Dağılımı")
        st.pyplot(fig, clear_figure=True)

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
        st.pyplot(fig, clear_figure=True)

    with tab4:
        st.code(DATA_PATH.read_text(encoding="utf-8")[:2500], language="csv")


elif page == "Model Sonuçları":
    st.title("Model Eğitimi ve Değerlendirme")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{accuracy:.4f}")
    m2.metric("Weighted F1", f"{weighted_f1:.4f}")
    m3.metric("Eğitim", "320 maç")
    m4.metric("Çapraz Doğrulama", "5-Kat")

    st.subheader("En İyi Hiperparametreler")
    st.code(
        """criterion = entropy
max_depth = 4
min_samples_split = 4
min_samples_leaf = 1""",
        language="text",
    )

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
        st.pyplot(fig, clear_figure=True)
    with c2:
        st.subheader("Sınıflandırma Raporu")
        st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

    st.subheader("Yorum")
    st.warning(
        "Test accuracy 0.50 ve weighted F1 0.4934'tür. Model Ev Sahibi Kazanamaz "
        "sınıfında daha yüksek recall elde etmiştir. Sentetik veri üzerindeki "
        "performans gerçek lig tahminleri için düşük ve güvenilmezdir."
    )

    st.subheader("Karar Ağacı Görselleştirmesi")
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(
        model.named_steps["classifier"],
        feature_names=model.named_steps["preprocessor"].get_feature_names_out(),
        class_names=["Ev Sahibi Kazanamaz", "Ev Sahibi Kazanır"],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Eğitilmiş Karar Ağacı")
    st.pyplot(fig, clear_figure=True)


elif page == "Özellik Analizi":
    st.title("Özellik Önemleri")
    st.write(
        "Karar ağacının tahminde kullandığı özelliklerin göreli önem derecelerini gösterir."
    )

    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.Series(
        classifier.feature_importances_,
        index=[name.split("__")[-1] for name in feature_names],
    ).sort_values(ascending=False)

    top = importance.head(12)
    fig, ax = plt.subplots(figsize=(9, 6))
    top.sort_values().plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title("En Önemli 12 Özellik")
    ax.set_xlabel("Önem")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

    st.subheader("Özellik Önem Tablosu")
    st.dataframe(
        top.rename("Önem").to_frame().reset_index(names="Özellik").round(4),
        use_container_width=True,
    )


else:
    st.title("Maç Sonucu Tahmini")
    st.info(
        "Bu tahmin sentetik veriyle eğitilmiş demo modelinden gelir. "
        "Gerçek maç analizi veya bahis amaçlı kullanılmamalıdır."
    )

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
        league = st.selectbox("Lig", ["Premier League", "La Liga", "Süper Lig", "Serie A"])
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
        probabilities = model.predict_proba(input_row)[0]
        confidence = probabilities.max()
        result = model.predict(input_row)[0]

        st.subheader("Tahmin Sonucu")
        if result == "Ev Sahibi Kazanır":
            st.success(f"**Ev Sahibi Kazanır** — %{confidence * 100:.1f} model güveni")
        else:
            st.error(f"**Ev Sahibi Kazanamaz** — %{confidence * 100:.1f} model güveni")

        probability_frame = pd.DataFrame({
            "Sınıf": model.classes_,
            "Olasılık": probabilities,
        }).sort_values("Olasılık", ascending=False)
        st.bar_chart(probability_frame.set_index("Sınıf"))

        st.caption(
            "Model güveni tahmin doğruluğu yerine modelin sınıf olasılıklarının "
            "göreli dağılımını gösterir."
        )
