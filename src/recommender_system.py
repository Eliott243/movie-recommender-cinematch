import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import math

class RecommenderSystem:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.train_df = None
        self.test_df = None
        self.model_name = None
        # Model artifacts
        self.global_mean = None
        self.user_bias = None
        self.item_bias = None
        self.user_similarity = None
        self.user_item_matrix = None
        self.svd_u = None
        self.svd_sigma = None
        self.svd_vt = None
        self.svd_preds = None

    def load_data(self):
        """Loads data and splits into train/test."""
        print(f"Loading data from {self.data_path}...")
        self.df = pd.read_csv(self.data_path)
        # Use a small sample for speed if needed, but MovieLens small is okay
        self.train_df, self.test_df = train_test_split(self.df, test_size=0.25, random_state=42)
        print("Data loaded and split.")

    def train_model(self, algorithm_name='BaselineOnly'):
        """Trains the specified algorithm."""
        self.model_name = algorithm_name
        print(f"Training {algorithm_name}...")
        
        if algorithm_name == 'BaselineOnly':
            self._train_baseline()
        elif algorithm_name == 'KNNBasic':
            self._train_knn()
        elif algorithm_name == 'SVD':
            self._train_svd()
        else:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")
        print("Training complete.")

    def _train_baseline(self):
        """Calculates global mean, user bias, and item bias."""
        self.global_mean = self.train_df['rating'].mean()
        # User Bias: Average deviation of user's ratings from global mean
        user_means = self.train_df.groupby('userId')['rating'].mean()
        self.user_bias = user_means - self.global_mean
        # Item Bias: Average deviation of item's ratings from global mean
        item_means = self.train_df.groupby('movieId')['rating'].mean()
        self.item_bias = item_means - self.global_mean

    def _train_knn(self):
        """Computes User-User Cosine Similarity."""
        # Create User-Item Matrix
        self.user_item_matrix = self.train_df.pivot(index='userId', columns='movieId', values='rating').fillna(0)
        # Compute Similarity
        print("Computing similarity matrix...")
        self.user_similarity = cosine_similarity(self.user_item_matrix)
        self.user_similarity = pd.DataFrame(self.user_similarity, index=self.user_item_matrix.index, columns=self.user_item_matrix.index)

    def _train_svd(self, n_components=20):
        """Performs Matrix Factorization using Truncated SVD."""
        self.user_item_matrix = self.train_df.pivot(index='userId', columns='movieId', values='rating').fillna(0)
        X = self.user_item_matrix.values
        
        # Decompose
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        matrix_reduced = svd.fit_transform(X)
        
        # reconstruct for prediction convenience (approximation)
        self.svd_preds = svd.inverse_transform(matrix_reduced)
        self.svd_preds = pd.DataFrame(self.svd_preds, index=self.user_item_matrix.index, columns=self.user_item_matrix.columns)

    def predict(self, user_id, movie_id):
        """Predicts rating for a single user-item pair."""
        if self.model_name == 'BaselineOnly':
            pred = self.global_mean
            if user_id in self.user_bias:
                pred += self.user_bias[user_id]
            if movie_id in self.item_bias:
                pred += self.item_bias[movie_id]
            return max(0.5, min(5.0, pred))
            
        elif self.model_name == 'KNNBasic':
            if user_id not in self.user_item_matrix.index or movie_id not in self.user_item_matrix.columns:
                return self.global_mean if self.global_mean else 3.0
            
            # Simple weighted average of top K similar users who rated this movie
            # Get similar users
            sim_scores = self.user_similarity[user_id]
            # Filter those who rated the movie
            users_who_rated = self.user_item_matrix[movie_id]
            users_who_rated = users_who_rated[users_who_rated > 0].index
            
            relevant_scores = sim_scores[users_who_rated]
            if relevant_scores.empty:
                return self.df['rating'].mean()
            
            # Top 20 neighbors
            top_neighbors = relevant_scores.nlargest(20)
            neighbor_ratings = self.user_item_matrix.loc[top_neighbors.index, movie_id]
            
            weighted_sum = sum(top_neighbors * neighbor_ratings)
            sum_of_weights = sum(top_neighbors)
            
            if sum_of_weights == 0:
                return self.df['rating'].mean()
                
            pred = weighted_sum / sum_of_weights
            return max(0.5, min(5.0, pred))

        elif self.model_name == 'SVD':
            if user_id not in self.svd_preds.index or movie_id not in self.svd_preds.columns:
                 # Fallback for cold start
                 return self.train_df['rating'].mean()
            return self.svd_preds.loc[user_id, movie_id]
        
        return 3.0

    def evaluate(self):
        """Calculates RMSE and MAE on the test set."""
        print("Evaluating...")
        y_true = []
        y_pred = []
        
        # Optimization: Loop is slow, but acceptable for filtered portfolio project
        # For huge datasets, vectorization is needed.
        for _, row in self.test_df.iterrows():
            uid, mid, true_r = row['userId'], row['movieId'], row['rating']
            pred = self.predict(uid, mid)
            y_true.append(true_r)
            y_pred.append(pred)
            
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        print(f"[{self.model_name}] RMSE: {rmse:.4f} | MAE: {mae:.4f}")
        return {"RMSE": rmse, "MAE": mae}

    def get_top_n_recommendations(self, user_id, n=10):
        """Generates recommendations."""
        # Get all unique movies
        all_movies = self.df['movieId'].unique()
        # Get movies user rated
        user_movies = self.df[self.df['userId'] == user_id]['movieId'].unique()
        
        candidates = [m for m in all_movies if m not in user_movies]
        
        predictions = []
        # Heuristic: only score popular movies to save time if candidate list is huge, 
        # but for small dataset we score all.
        for mid in candidates:
            score = self.predict(user_id, mid)
            predictions.append((mid, score))
            
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    def get_trending_movies(self, n=10):
        """Returns top n movies based on average rating (min 50 ratings)."""
        # Calculate mean rating and count
        movie_stats = self.df.groupby('movieId')['rating'].agg(['mean', 'count'])
        # Filter for popular enough movies
        popular_movies = movie_stats[movie_stats['count'] >= 50]
        
        # If too strict, lower threshold
        if len(popular_movies) < n:
             popular_movies = movie_stats[movie_stats['count'] >= 10]
             
        # Sort by mean rating
        trending = popular_movies.sort_values(by='mean', ascending=False).head(n)
        
        return trending.index.tolist()
