import os
import urllib.request
import traceback

# The file name without ".csv" is the name that run_sandbox_dataset_test asks for.
# Always download: the data_splits/ copies are cleaned splits, so a local run
# would test other data than CI.
DATASETS = {
    'insurance.csv': 'https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv',
    'Titanic.csv': 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
}


def main(sandbox_dir=None):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if sandbox_dir is None:
        sandbox_dir = os.path.join(base_dir, 'test_data', 'sandbox_datasets')
    
    os.makedirs(sandbox_dir, exist_ok=True)
    
    for filename, url in DATASETS.items():
        dest_path = os.path.join(sandbox_dir, filename)
        if os.path.exists(dest_path):
            print(f"Skipping {filename}, already exists")
            continue
            
        print(f"Downloading {filename} from {url}...")
        try:
            urllib.request.urlretrieve(url, dest_path)
        except Exception as e:
            print(f"Failed to download {filename}: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    main()
