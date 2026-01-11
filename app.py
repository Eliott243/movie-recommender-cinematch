import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.recommender_system import RecommenderSystem
import os

# Page config
st.set_page_config(page_title="CinéMatch", page_icon="🎬", layout="wide")

# Custom CSS for "Netflix-like" feel
st.markdown("""
<style>
    .stApp {
        background-color: #141414;
        color: #ffffff;
    }
    .stButton>button {
        background-color: #e50914;
        color: white;
        border-radius: 4px;
        border: none;
    }
    h1, h2, h3 {
        color: #e50914;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_recommender():
    data_path = "data/ml-latest-small/ratings.csv"
    if not os.path.exists(data_path):
        st.error(f"Data file not found at {data_path}. Please run download_data.py first.")
        return None
    
    rec = RecommenderSystem(data_path)
    rec.load_data()
    rec.train_model("SVD") # Default to best model
    return rec

def load_movies_meta():
    movies_path = "data/ml-latest-small/movies.csv"
    if os.path.exists(movies_path):
        return pd.read_csv(movies_path).set_index('movieId')
    return None

st.title("🎬 CinéMatch")
st.write("### Your Personal Movie Recommender")

# Sidebar
st.sidebar.header("User Controls")
user_id = st.sidebar.number_input("User ID", min_value=1, max_value=610, value=1)
model_choice = st.sidebar.selectbox("Model", ["SVD", "KNNBasic", "BaselineOnly"])
btn_recommend = st.sidebar.button("Get Recommendations")

# Load System
with st.spinner("Loading Recommendation Engine..."):
    rec = load_recommender()
    meta = load_movies_meta()

if rec:
    # Model switching logic (simple override for demo)
    if rec.model_name != model_choice:
        rec.train_model(model_choice)

    # Tabs
    tab1, tab2, tab3 = st.tabs(["🎥 Recommend", "📊 Analysis", "⚙️ How it works"])

    with tab1:
        if btn_recommend:
            st.subheader(f"Top 10 Picks for User {user_id}")
            recommendations = rec.get_top_n_recommendations(user_id, n=10)
            
            # Display as a grid
            cols = st.columns(2)
            for idx, (movie_id, rating) in enumerate(recommendations):
                col = cols[idx % 2]
                title = f"Movie ID {movie_id}"
                if meta is not None and movie_id in meta.index:
                    title = meta.loc[movie_id, 'title']
                    genres = meta.loc[movie_id, 'genres']
                else:
                    genres = "Unknown"

                with col:
                    st.info(f"**{title}**\n\n⭐ Predicted Rating: {rating:.2f}/5\n\n_{genres}_")

    with tab2:
        st.header("Exploratory Data Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Rating Distribution")
            if os.path.exists("rating_distribution.png"):
                st.image("rating_distribution.png", caption="All Ratings")
            else:
                st.warning("Run 'python main.py --visualize' to generate plots.")

        with col2:
            st.subheader("Long Tail Effect")
            if os.path.exists("long_tail.png"):
                st.image("long_tail.png", caption="Movie Popularity")

    with tab3:
        st.markdown(open("HOW_IT_WORKS_FR.md", "r", encoding='utf-8').read())

else:
    st.error("Could not initialize Recommender System.")
