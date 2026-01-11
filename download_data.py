import os
import requests
import zipfile
import io

def download_movielens_data(url="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip", output_dir="data"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Check if data already exists
    if os.path.exists(os.path.join(output_dir, "ml-latest-small")):
        print("Data already exists.")
        return

    print(f"Downloading data from {url}...")
    r = requests.get(url)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall(output_dir)
    print("Download and extraction complete.")

if __name__ == "__main__":
    download_movielens_data()
