import os
import urllib.request
import traceback
import zipfile

# The file name without ".csv" is the name that run_sandbox_dataset_test asks for.
# Always download: the data_splits/ copies are cleaned splits, so a local run
# would test other data than CI.
DATASETS = {
    'insurance.csv': 'https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv',
    'Titanic.csv': 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv',
    # Dry Bean, UCI dataset 602: 13,611 rows, 16 numeric features, 7 classes.
    'Bean.csv': 'https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip',
}

# For a dataset that comes as a zip: the ARFF file in the zip to convert to CSV.
ARFF_IN_ZIP = {
    'Bean.csv': 'DryBeanDataset/Dry_Bean_Dataset.arff',
}


# German credit data, OpenML dataset 31: 1,000 rows, a class target and rare labels. Only
# test_quality_metrics.py uses it. It has its own folder, because some sandbox tests read each CSV there.
CREDIT_URL = 'https://www.openml.org/data/download/31/dataset_31_credit-g.arff'


def arff_to_csv(text):
    """Convert ARFF text with plain comma-separated data lines to CSV text."""
    columns, rows, in_data = [], [], False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('%'):
            continue
        if in_data:
            rows.append(line)
        elif line.upper().startswith('@ATTRIBUTE'):
            columns.append(line.split()[1])
        elif line.upper() == '@DATA':
            in_data = True
    return '\n'.join([','.join(columns), *rows]) + '\n'


def _download(filename, url, dest_path):
    if filename not in ARFF_IN_ZIP:
        urllib.request.urlretrieve(url, dest_path)
        return
    zip_path, part_path = dest_path + '.zip', dest_path + '.part'
    try:
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            text = archive.read(ARFF_IN_ZIP[filename]).decode('utf-8')
        with open(part_path, 'w') as f:
            f.write(arff_to_csv(text))
        # Rename last: a failed download leaves no CSV that a later setup skips.
        os.replace(part_path, dest_path)
    finally:
        for path in (zip_path, part_path):
            if os.path.exists(path):
                os.remove(path)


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
            _download(filename, url, dest_path)
        except Exception as e:
            print(f"Failed to download {filename}: {e}")
            traceback.print_exc()

def quality_data(folder=None):
    folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_data', 'quality_datasets')
    path = os.path.join(folder, 'credit-g.csv')
    if os.path.exists(path):
        print("Skipping credit-g.csv, already exists")
        return
    os.makedirs(folder, exist_ok=True)
    print(f"Downloading credit-g.csv from {CREDIT_URL}...")
    try:
        with urllib.request.urlopen(CREDIT_URL, timeout=60) as response:
            text = arff_to_csv(response.read().decode('utf-8'))
        with open(path + '.part', 'w') as f:
            f.write(text)
        # Rename last: a failed download leaves no CSV that a later setup skips.
        os.replace(path + '.part', path)
    except Exception as e:
        print(f"Failed to download credit-g.csv: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()
    quality_data()
