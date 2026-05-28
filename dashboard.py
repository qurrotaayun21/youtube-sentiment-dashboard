import streamlit as st
import pandas as pd
import plotly.express as px
from collections import Counter
import re

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Interactive Sentiment Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Interactive YouTube Sentiment Dashboard")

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
df = pd.read_csv("koment.csv")

df.columns = df.columns.str.strip()

df["comment"] = df["comment"].astype(str)

# ==========================================
# SENTIMENT ANALYSIS
# ==========================================
positive_words = [
    "bagus", "mantap", "keren", "cerdas",
    "hebat", "jelas", "setuju", "apresiasi",
    "terimakasih", "makasih", "pintar"
]

negative_words = [
    "jelek", "buruk", "korupsi", "gagal",
    "hancur", "anjlok", "susah", "parah",
    "tolol", "marah", "kecewa"
]

def classify_sentiment(text):

    text = text.lower()

    positive_score = sum(word in text for word in positive_words)

    negative_score = sum(word in text for word in negative_words)

    if positive_score > negative_score:
        return "Positive"

    elif negative_score > positive_score:
        return "Negative"

    else:
        return "Neutral"

df["Sentiment"] = df["comment"].apply(classify_sentiment)

# ==========================================
# SIDEBAR FILTER
# ==========================================
st.sidebar.header("Choose Filter")

sentiment_filter = st.sidebar.multiselect(
    "Select Sentiment",
    df["Sentiment"].unique(),
    default=df["Sentiment"].unique()
)

filtered_df = df[
    df["Sentiment"].isin(sentiment_filter)
]

# ==========================================
# SENTIMENT DISTRIBUTION
# ==========================================
sentiment_data = filtered_df["Sentiment"].value_counts().reset_index()

sentiment_data.columns = ["Sentiment", "Total"]

col1, col2 = st.columns(2)

with col1:

    fig = px.bar(
        sentiment_data,
        x="Sentiment",
        y="Total",
        color="Sentiment",
        title="Sentiment Distribution",
        template="gridon"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:

    fig2 = px.pie(
        sentiment_data,
        values="Total",
        names="Sentiment",
        title="Sentiment Percentage"
    )

    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ==========================================
# TOP WORDS
# ==========================================
all_text = " ".join(filtered_df["comment"]).lower()

all_text = re.sub(r'[^a-zA-Z\s]', '', all_text)

words = all_text.split()

word_freq = Counter(words)

top_words = word_freq.most_common(15)

top_df = pd.DataFrame(
    top_words,
    columns=["Word", "Frequency"]
)

fig3 = px.bar(
    top_df,
    x="Word",
    y="Frequency",
    color="Frequency",
    title="Top Words in Comments",
    template="gridon"
)

st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ==========================================
# COMMENT LENGTH
# ==========================================
filtered_df["Comment Length"] = filtered_df["comment"].apply(len)

fig4 = px.histogram(
    filtered_df,
    x="Comment Length",
    nbins=25,
    title="Comment Length Distribution",
    template="gridon"
)

st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ==========================================
# VIEW DATA
# ==========================================
with st.expander("View Dataset"):
    st.write(filtered_df)

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Filtered Data",
    data=csv,
    file_name="Filtered_Comments.csv",
    mime="text/csv"
)
