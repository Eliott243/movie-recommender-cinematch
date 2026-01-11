import os
import argparse
from download_data import download_movielens_data
from src.recommender_system import RecommenderSystem
from src.visualization import plot_rating_distribution, plot_long_tail

def main():
    parser = argparse.ArgumentParser(description="MovieLens Recommender System")
    parser.add_argument("--download", action="store_true", help="Download data")
    parser.add_argument("--visualize", action="store_true", help="Show EDA plots")
    parser.add_argument("--compare", action="store_true", help="Compare models")
    parser.add_argument("--recommend", type=int, help="Get recommendations for User ID")
    parser.add_argument("--algo", type=str, default="SVD", help="Algorithm to use (SVD, KNNBasic, BaselineOnly)")
    
    args = parser.parse_args()
    data_path = "data/ml-latest-small/ratings.csv"

    if args.download or not os.path.exists(data_path):
        download_movielens_data()
    
    if args.visualize:
        print("Displaying plots...")
        plot_rating_distribution(data_path)
        plot_long_tail(data_path)
        
    if args.compare:
        print("Comparing models...")
        recommender = RecommenderSystem(data_path)
        recommender.load_data()
        
        for algo in ['BaselineOnly', 'KNNBasic', 'SVD']:
            print(f"\n--- Evaluating {algo} ---")
            recommender.train_model(algo)
            recommender.evaluate()

    if args.recommend:
        print(f"Generating recommendations for User {args.recommend} using {args.algo}...")
        recommender = RecommenderSystem(data_path)
        recommender.load_data()
        recommender.train_model(args.algo)
        recs = recommender.get_top_n_recommendations(args.recommend)
        print("\nTop 10 Recommendations:")
        for movie_id, est_rating in recs:
            print(f"MovieID: {movie_id}, Predicted Rating: {est_rating:.2f}")

    if not any([args.download, args.visualize, args.compare, args.recommend]):
        print("No action specified. Use --help for options.")
        # Default action: run a quick SVD eval
        print("Running default SVD evaluation...")
        recommender = RecommenderSystem(data_path)
        recommender.load_data()
        recommender.train_model('SVD')
        recommender.evaluate()

if __name__ == "__main__":
    main()
