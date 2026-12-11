from pathlib import Path
from enum import IntEnum

class USE(IntEnum):  # Enumerates the supported model input representations.
    IN   = 0
    D1   = 1
    D2   = 2
    GA20 = 3  # MERGE = False, TILE = True
    GA21 = 4  # MERGE = True,  TILE = True
    GA30 = 5  # MERGE = False, TILE = False
    GA31 = 6  # MERGE = True,  TILE = False

valid_norm   = [None, 'batch', 'layer', 'instance', 'group', 'rms']  # Normalization modes accepted by the model-building pipeline.
valid_mode   = ['XGB','CAT','LGB','RFT','ADA','DTR','cDTR','LVQ','RBF','DEEP','GRU','LSTM','TCN','TRANS','CNN','RES']  # Complete registry of supported model families.
interval     = '30m'  # Global market-data interval used to build dataset paths.
#base_path    = Path(f'../TRN_DATA_{interval}')
base_path    = Path(f'../Datasets/TRN_DATA_{interval}')   # Root directory for the selected interval-specific dataset.
data_path    = base_path / 'DATA'  # Stores raw data, engineered features, labels, and split indices.
mode_path    = base_path / 'MODE'  # Stores trained model files.
metr_path    = base_path / 'METRICS'  # Stores model and trading performance metrics.
prob_path    = base_path / 'PROB'  # Stores probability outputs produced by trained models.
pred_path    = base_path / 'PRED'  # Stores discrete prediction outputs.
out_RAW_path = prob_path / 'AGGREGATED_RAW_PROBS'
out_OPT_path = prob_path / 'AGGREGATED_OPT_PROBS'
trn_idx_name = data_path / 'trn_idx.csv'
val_idx_name = data_path / 'val_idx.csv'
D_file       = data_path / f'DATA_TIME.csv'
X_file       = data_path / f'TI.csv'  # Canonical engineered-feature file used by the main pipeline.
Y_file       = data_path / f'BEST_POS.csv'  # Canonical binary target-label file.
B_file       = data_path / f'BEST_POS_ALL.csv'

dir_paths = [base_path,
            data_path,
            mode_path,
            metr_path,
            prob_path,
#            pred_path,
            out_RAW_path,
            out_OPT_path,]

def ensure_dirs():  # Creates all required dataset and output directories before the pipeline runs.
    for path in dir_paths: path.mkdir(parents=True, exist_ok=True)