import matplotlib.pyplot as plt
import pandas as pd

def plot_rating_distribution(data_path):
    """Plots the distribution of ratings."""
    df = pd.read_csv(data_path)
    plt.figure(figsize=(10, 6))
    counts = df['rating'].value_counts().sort_index()
    plt.bar(counts.index, counts.values, width=0.4)
    plt.title('Distribution of Movie Ratings')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.grid(axis='y', alpha=0.5)
    plt.show()

def plot_long_tail(data_path):
    """Plots the long tail of movie popularity."""
    df = pd.read_csv(data_path)
    movie_counts = df.groupby('movieId').size().sort_values(ascending=False).reset_index(drop=True)
    plt.figure(figsize=(10, 6))
    plt.plot(movie_counts.index, movie_counts.values)
    plt.title('Long Tail of Movie Popularity')
    plt.xlabel('Movie Rank')
    plt.ylabel('Number of Ratings')
    plt.grid(True, alpha=0.3)
    plt.show()
