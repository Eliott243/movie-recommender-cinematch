# Recommendation System Project

## Overview
A movie recommendation system based on the MovieLens dataset, implementing:
- Baseline models
- Collaborative Filtering (KNN)
- Matrix Factorization (SVD)

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download data (if not done automatically):
   ```bash
   python download_data.py
   ```

## Usage
Run the main script to train models and get recommendations:

```bash
# Compare all models
python main.py --compare

# Visualize data
python main.py --visualize

# Get recommendations for a user (e.g., User 1)
python main.py --recommend 1 --algo SVD
```

## Structure
- `data/`: Dataset files.
- `src/`: Source code for recommender logic and visualization.
- `notebooks/`: Jupyter notebooks for analysis.
