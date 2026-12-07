"""Loading raw datasets: extract from a Kaggle zip, convert to Parquet once, then load.

Paths are relative to the project root, so run from there (the notebooks chdir to it).
"""

import os
import zipfile
from dataclasses import dataclass

import pandas as pd


@dataclass
class DataSource:
    name: str
    zip_path: str
    members: list[str]      # files to extract from the zip
    main_csv: str           # the CSV to convert to Parquet
    raw_dir: str
    parquet_path: str

    @property
    def csv_path(self):
        return os.path.join(self.raw_dir, self.main_csv)

    def extract(self):
        if os.path.exists(self.csv_path):
            print(f'{self.name}: already extracted')
            return
        os.makedirs(self.raw_dir, exist_ok=True)
        with zipfile.ZipFile(self.zip_path) as z:
            z.extractall(self.raw_dir, members=self.members)
        print(f'{self.name}: extracted {len(self.members)} files to {self.raw_dir}')

    def to_parquet(self):
        if os.path.exists(self.parquet_path):
            print(f'{self.name}: already converted to parquet')
            return
        os.makedirs(os.path.dirname(self.parquet_path), exist_ok=True)
        pd.read_csv(self.csv_path).to_parquet(self.parquet_path)

    def load(self):
        if not os.path.exists(self.parquet_path):
            self.extract()
            self.to_parquet()
        return pd.read_parquet(self.parquet_path)
