import os
import requests
import zipfile
import tarfile
from tqdm import tqdm

def download_food101(data_dir='../data'):
    url = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
    os.makedirs(data_dir, exist_ok=True)
    tar_path = os.path.join(data_dir, 'food-101.tar.gz')

    print("Downloading Food-101 dataset (~5GB)... This will take a while!")
    response = requests.get(url, stream=True)
    total = int(response.headers.get('content-length', 0))

    with open(tar_path, 'wb') as f, tqdm(
        desc="Downloading",
        total=total,
        unit='B',
        unit_scale=True
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    print("Extracting...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(data_dir)
    print(f"Dataset ready at {data_dir}/food-101/")

if __name__ == '__main__':
    download_food101()