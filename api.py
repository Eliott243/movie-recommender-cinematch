from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from src.recommender_system import RecommenderSystem
import pandas as pd
import os

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Recommender
DATA_PATH = "data/ml-latest-small/ratings.csv"
MOVIES_PATH = "data/ml-latest-small/movies.csv"

rec_sys = None
movies_meta = None

def get_recommender():
    global rec_sys
    if rec_sys is None:
        print("Initializing Recommender System...")
        if not os.path.exists(DATA_PATH):
            raise RuntimeError("Data not found. Run download_data.py first.")
        rec_sys = RecommenderSystem(DATA_PATH)
        rec_sys.load_data()
        rec_sys.train_model("SVD") # Default to SVD
    return rec_sys

def get_movies_meta():
    global movies_meta
    if movies_meta is None:
        if os.path.exists(MOVIES_PATH):
            movies_meta = pd.read_csv(MOVIES_PATH).set_index('movieId')
    return movies_meta

@app.on_event("startup")
async def startup_event():
    get_recommender()
    get_movies_meta()

@app.get("/recommend/{user_id}")
async def recommend(user_id: int):
    rec = get_recommender()
    meta = get_movies_meta()
    
    try:
        recommendations = rec.get_top_n_recommendations(user_id, n=12)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    results = []
    for movie_id, score in recommendations:
        title = "Unknown Title"
        genres = "Unknown Genre"
        if meta is not None and movie_id in meta.index:
            title = meta.loc[movie_id, 'title']
            genres = meta.loc[movie_id, 'genres']
            
        results.append({
            "id": int(movie_id),
            "title": title,
            "genres": genres,
            "score": round(score, 2),
             # Placeholder image service based on generic keywords or ID
            "image": f"https://picsum.photos/seed/{movie_id}/300/450" 
        })
        
    return {"user_id": user_id, "recommendations": results}

@app.get("/trending")
async def trending_movies():
    rec = get_recommender()
    meta = get_movies_meta()
    
    try:
        trending_ids = rec.get_trending_movies(n=10)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    results = []
    for movie_id in trending_ids:
        title = "Unknown Title"
        genres = "Unknown Genre"
        if meta is not None and movie_id in meta.index:
            title = meta.loc[movie_id, 'title']
            genres = meta.loc[movie_id, 'genres']
            
        results.append({
            "id": int(movie_id),
            "title": title,
            "genres": genres,
            # We don't have a specific user score for trending, so maybe avg? 
            # Or just omit. For UI consistency we might want a placeholder or fetch actual avg.
            # For now, let's omit score or put a dummy "High"
            "score": "Top Rated", 
            "image": f"https://picsum.photos/seed/{movie_id}/300/450" 
        })
        
    return {"trending": results}

# Serve static files (Frontend)
if os.path.exists("web"):
    app.mount("/", StaticFiles(directory="web", html=True), name="static")
