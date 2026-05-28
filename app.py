import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from PIL import Image
import datetime
import re
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import seaborn as sns

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="YouTube Sentiment Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
div.block-container{
    padding-top:1rem;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA
# ==========================================
df = pd.read_csv("hasil_sentimen.csv")

# ==========================================
# CLEANING
# ==========================================
df.columns = df.columns.str.strip()

# Pastikan kolom comment ada
df["comment"] = df["comment"].astype(str)

# ==========================================
# UBAH LABEL AGAR RAPI
# ==========================================
df["label"] = df["label"].astype(str)

df["label"] = df["label"].str.lower()

df["label"] = df["label"].replace({
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral"
})

# ==========================================
# TITLE + IMAGE
# ==========================================

col1, col2 = st.columns([0.12, 0.88])

with col1:
    st.image(
        "youtube.png",
        width=120
    )

html_title = """
<style>
.title-test {
    font-weight:bold;
    padding-top:20px;
}
</style>

<center>
<h1 class="title-test">
📊 YouTube Comment Sentiment Dashboard
</h1>

<h4>
Sentiment Analysis on Ferry Irwandi Video about Rupiah Weakening
</h4>
</center>
"""

with col2:
    st.markdown(html_title, unsafe_allow_html=True)

# ==========================================
# LAST UPDATE
# ==========================================
col3, col4, col5 = st.columns([0.2,0.4,0.4])

with col3:

    box_date = str(datetime.datetime.now().strftime("%d %B %Y"))

    st.write("### Last Updated")

    st.write(box_date)

# ==========================================
# SENTIMENT DISTRIBUTION
# ==========================================
sentiment_count = df["label"].value_counts().reset_index()

sentiment_count.columns = ["Sentiment", "Total Comments"]

with col4:

    fig = px.bar(
        sentiment_count,
        x="Sentiment",
        y="Total Comments",
        color="Sentiment",
        title="Sentiment Distribution",
        template="gridon",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# SENTIMENT PIE CHART
# ==========================================
with col5:

    fig2 = px.pie(
        sentiment_count,
        values="Total Comments",
        names="Sentiment",
        title="Percentage of Sentiment"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ==========================================
# EXPANDER
# ==========================================
_, view1, dwn1, view2, dwn2 = st.columns([0.15,0.20,0.20,0.20,0.20])

with view1:

    expander = st.expander("View Sentiment Data")

    expander.write(sentiment_count)

with dwn1:

    st.download_button(
        "Get Data",
        data=sentiment_count.to_csv(index=False).encode("utf-8"),
        file_name="Sentiment_Distribution.csv",
        mime="text/csv"
    )

with view2:

    expander = st.expander("View Dataset")

    expander.write(df.head(20))

with dwn2:

    st.download_button(
        "Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="YouTube_Comments.csv",
        mime="text/csv"
    )

st.divider()

# ==========================================
# TOP WORDS
# ==========================================

# Pakai processed_text dari notebook
all_text = " ".join(df["processed_text"].astype(str))

words = all_text.split()

word_freq = Counter(words)

top_words = word_freq.most_common(10)

top_df = pd.DataFrame(
    top_words,
    columns=["Word", "Frequency"]
)

fig3 = px.bar(
    top_df,
    x="Word",
    y="Frequency",
    color="Word",
    title="Top 10 Most Frequent Words",
    template="gridon"
)

st.plotly_chart(fig3, use_container_width=True)

# ==========================================
# WORDCLOUD
# ==========================================

st.subheader("☁️ Wordcloud Visualization")

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(all_text)

fig4, ax = plt.subplots(figsize=(15,7))

ax.imshow(wordcloud, interpolation="bilinear")

ax.axis("off")

st.pyplot(fig4)

# ==========================================
# COMMENT LENGTH DISTRIBUTION
# ==========================================
df["Comment Length"] = df["comment"].apply(len)

fig5 = px.histogram(
    df,
    x="Comment Length",
    nbins=30,
    title="Comment Length Distribution",
    template="gridon"
)

st.plotly_chart(fig5, use_container_width=True)

st.divider()

# ==========================================
# SAMPLE COMMENTS
# ==========================================
col6, col7, col8 = st.columns(3)

# POSITIVE
with col6:

    st.subheader("😊 Positive Comments")

    positive_comments = df[
        df["label"] == "Positive"
    ]["comment"].head(5)

    for comment in positive_comments:
        st.success(comment)

# NEUTRAL
with col7:

    st.subheader("😐 Neutral Comments")

    neutral_comments = df[
        df["label"] == "Neutral"
    ]["comment"].head(5)

    for comment in neutral_comments:
        st.info(comment)

# NEGATIVE
with col8:

    st.subheader("😡 Negative Comments")

    negative_comments = df[
        df["label"] == "Negative"
    ]["comment"].head(5)

    for comment in negative_comments:
        st.error(comment)

st.divider()

# ==========================================
# MODEL EVALUATION
# ==========================================

st.divider()

st.header("🤖 Model Evaluation")

model_df = pd.read_csv("hasil_model.csv")

# ==========================================
# ACCURACY
# ==========================================

nb_acc = accuracy_score(
    model_df["actual"],
    model_df["nb_pred"]
)

lr_acc = accuracy_score(
    model_df["actual"],
    model_df["lr_pred"]
)

# ==========================================
# MODEL COMPARISON
# ==========================================

comparison_df = pd.DataFrame({
    "Model": ["Naive Bayes", "Logistic Regression"],
    "Accuracy": [nb_acc, lr_acc]
})

fig_compare = px.bar(
    comparison_df,
    x="Model",
    y="Accuracy",
    color="Model",
    text="Accuracy",
    title="Comparison of Model Accuracy",
    template="gridon"
)

fig_compare.update_traces(
    texttemplate='%{text:.2f}',
    textposition='outside'
)

fig_compare.update_layout(yaxis_range=[0,1])

st.plotly_chart(fig_compare, use_container_width=True)

# ==========================================
# CONFUSION MATRIX
# ==========================================

col1, col2 = st.columns(2)

# ---------- NAIVE BAYES ----------
with col1:

    st.subheader("Naive Bayes")

    cm_nb = confusion_matrix(
        model_df["actual"],
        model_df["nb_pred"]
    )

    fig_nb, ax = plt.subplots(figsize=(4,3))

    sns.heatmap(
        cm_nb,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax
    )

    ax.set_title("Naive Bayes")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig_nb)
st.write(f"### Accuracy: {nb_acc:.4f}")

report_nb = classification_report(
    model_df["actual"],
    model_df["nb_pred"],
    output_dict=True
)

report_nb_df = pd.DataFrame(report_nb).transpose()

st.dataframe(
    report_nb_df.style.format("{:.2f}"),
    use_container_width=True
)


# ---------- LOGISTIC REGRESSION ----------
with col2:

    st.subheader("Logistic Regression")

    cm_lr = confusion_matrix(
        model_df["actual"],
        model_df["lr_pred"]
    )

    fig_lr, ax = plt.subplots(figsize=(4,3))

    sns.heatmap(
        cm_lr,
        annot=True,
        fmt='d',
        cmap='Greens',
        ax=ax
    )

    ax.set_title("Logistic Regression")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig_lr)
st.write(f"### Accuracy: {lr_acc:.4f}")

report_lr = classification_report(
    model_df["actual"],
    model_df["lr_pred"],
    output_dict=True
)

report_lr_df = pd.DataFrame(report_lr).transpose()

st.dataframe(
    report_lr_df.style.format("{:.2f}"),
    use_container_width=True
)

# ==========================================
# RAW DATA
# ==========================================
with st.expander("View Raw Data"):

    st.write(df)