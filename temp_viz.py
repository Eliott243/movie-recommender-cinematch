import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    data_path = "data/ml-latest-small/ratings.csv"
    if not os.path.exists(data_path):
        print("Data not found.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)
    
    print("Generating Rating Distribution plot...")
    plt.figure(figsize=(10, 6))
    # Replace seaborn countplot with matplotlib bar
    counts = df['rating'].value_counts().sort_index()
    plt.bar(counts.index, counts.values, width=0.4)
    plt.title('Distribution of Movie Ratings')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.grid(axis='y', alpha=0.5)
    plt.savefig('rating_distribution.png')
    print("Saved rating_distribution.png")
    
    print("Generating Long Tail plot...")
    movie_counts = df.groupby('movieId').size().sort_values(ascending=False).reset_index(drop=True)
    plt.figure(figsize=(10, 6))
    plt.plot(movie_counts.index, movie_counts.values)
    plt.title('Long Tail of Movie Popularity')
    plt.xlabel('Movie Rank')
    plt.ylabel('Number of Ratings')
    plt.grid(True, alpha=0.3)
    plt.savefig('long_tail.png')
    print("Saved long_tail.png")

if __name__ == "__main__":
    main()
