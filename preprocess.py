import os
import numpy as np
import multiprocessing
from tqdm import tqdm
from netCDF4 import Dataset
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

InDir = 'downloads/cams'
OutDir = 'data'
year = 2024

xvar = {'forecast_period', 'forecast_reference_time', 'pressure_level', 'latitude', 'longitude', 'valid_time'}
lat_min, lat_max, lon_min, lon_max = 41, 297, 80, 336

def process_zip(path):
    with TemporaryDirectory() as tmpdir:
        try:
            with ZipFile(path, 'r') as zip_ref:
                zip_ref.extractall(tmpdir)
        except:
            print(path)
            return

        file = Dataset(os.path.join(tmpdir, 'data_sfc.nc'), 'r')
        variables = sorted(list(set(file.variables.keys()) - xvar))
        for i, t in enumerate(file.variables['valid_time'][:]):
            t = datetime.fromtimestamp(t[0], tz=timezone.utc).strftime('%Y-%m-%d_%H')
            temp = {}
            for v in variables:
                temp[v] = file.variables[v][0, i, lat_min:lat_max, lon_min:lon_max]
            np.savez_compressed(os.path.join(OutDir, f'{t}_0.npz'), **temp)

paths = [os.path.join(InDir, p) for p in os.listdir(InDir) if p.startswith(f'{year}-') and p.endswith('.zip')]

with multiprocessing.Pool() as pool:
    list(tqdm(pool.imap_unordered(process_zip, paths), total=len(paths))) 
