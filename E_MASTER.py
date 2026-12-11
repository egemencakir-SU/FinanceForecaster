globals().clear()  # Clears residual global state before starting a new experiment run.
import builtins
if '__builtins__' not in globals() or not hasattr(globals()['__builtins__'], 'print'): globals()['__builtins__'] = builtins
    
import E_CONFIG
E_CONFIG.START_UP()  # Initializes terminal and Matplotlib runtime settings.
E_CONFIG.CONFIG_THREAD()  # Configures CPU thread counts for numerical libraries and Numba.
SEED = E_CONFIG.CONFIG_RANDOM()  # Sets the global reproducibility seed used by supported libraries.

import E_CONSTANTS as C
C.ensure_dirs()  # Creates all required dataset, model, probability, and metric directories.
import E_MASTER_AUX
import E_DATA
import E_FILE
import E_PERF
import E_SPLIT
import CLASSIFIER_AUX

import sys
import os
import numpy             as np
import matplotlib.pyplot as plt
from pathlib      import Path
from rich.console import Console
from rich.text    import Text

style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
style4  = 'underline bold rgb(255,0,0) on rgb(255,255,0)'
console = Console()
plt.ion()
console.print(Text('\nE_MASTER.py is running ...',style=style2))
##################################################################################
# TIP == 1 -> minmax_rowwise                    TIP == 2 -> minmax_colwise(TMP)
# TIP == 3 -> normalize_rowwise(TMP)            TIP == 4 -> normalize_colwise(TMP)
# TIP == 5 -> normalize_rowwise_centered(TMP)   TIP == 6 -> normalize_colwise_centered(TMP)
nBATCH     = 512  # Base block size used for dataset splitting and training batches.
nTST       =  4 * nBATCH      #  2048  2048
nVAL       = 24 * nBATCH // 2 # 12288  6144
nTRN       = 64 * nBATCH // 2 # 32768 16384
nRUN       = nVAL + nTRN      # 45056 22528
NUM_ROWS   = nRUN + nTST      # 47104 24576
PAR        = E_PERF.get_par(interval = C.interval)  # Loads trading-cost and annualization parameters for the selected candle interval.
CONTINUE   = False  # Controls whether an interrupted training run should resume from saved state.
TRAIN      = True  # Controls whether model training is executed before probability generation.
TIP        = 0  # Selects the rolling-window normalization or preprocessing mode.
USE        = C.USE.GA20        # 0-IN    1-D1    2-D2    3-GA20     4-GA21   5-GA30 6-GA31
NORM       = C.valid_norm[2]  # 0-None  1-batch 2-layer 3-instance 4-group  5-rms
MODE       = C.valid_mode[9]  # 0-XGB   1-CAT   2-LGB   3-RFT      4-ADA    5-DTR  6-cDTR 7-LVQ 8-RBF
                               # 9-DEEP 10-GRU  11-LSTM 12-TCN     13-TRANS 14-CNN 15-RES
##################################################################################
X_name, ext, ARGS = E_MASTER_AUX.PAR_CONTROL(NORM,MODE,USE,TIP)  # Validates configuration compatibility and derives input-generation parameters.
conf_name  = f'_U{int(USE)}_TIP{int(TIP)}_{NORM}'
Fname      = C.data_path / f'{X_name}{conf_name}.h5'
iname      = C.data_path / f'{X_name}{conf_name}.png'
PRED_NAME  = C.pred_path / f'{MODE}{conf_name}_PRED.csv'
PROB_NAME  = C.prob_path / f'{MODE}{conf_name}_PROB.csv'
LAST_NAME  = C.mode_path / f'{MODE}{conf_name}_LAST{ext}'
MODEL_NAME = C.mode_path / f'{MODE}{conf_name}{ext}'
MODEL_BASE = C.mode_path / f'CNN{conf_name}.keras'

# ['XGB','CAT','LGB','RFT','ADA','DTR','cDTR','LVQ','RBF','DEEP','GRU','LSTM','TCN','TRANS','CNN','RES']
# [None, 'batch', 'layer', 'instance', 'group', 'rms']
TYPES = ['_lvq1', '_lvq21', '_lvq3', '_glvq', '_grlvq', '_gmlvq', '_lgmlvq', '_rslvq']
_TIP = 0

model_names = []  # Collects every model file targeted by the current experiment sweep.
for _USE in range(7):
    for _MODE in C.valid_mode:
        for _NORM in C.valid_norm:
            if _MODE in{'XGB','CAT','LGB','RFT','ADA','DTR','cDTR','LVQ','RBF'}: continue
            if _MODE not in{'TCN'}: continue
                        
#            if _NORM != None: continue
            if _USE  < 1  : continue
            if _MODE == 'cDTR': continue
            if _NORM not in{None,'layer'}: continue
            
            if _MODE == 'DEEP' and _NORM == 'instance': continue
            if _MODE in{'DEEP','GRU','LSTM','TCN'} and _USE  > C.USE.GA21: continue # TILE=False
            if _MODE in{'XGB' ,'CAT','LGB' ,'RFT' ,'ADA','DTR','cDTR','LVQ','RBF'} and _USE   > 1   : continue
            if _MODE in{'XGB' ,'CAT','LGB' ,'RFT' ,'ADA','DTR','cDTR','LVQ','RBF'} and _NORM != None: continue
        
            _X_name, _ext, _ARGS = E_MASTER_AUX.PAR_CONTROL(_NORM,_MODE,_USE,_TIP,verbose=0)  # Validates each candidate model and input configuration before adding it to the sweep.
            if _X_name == -1: continue
            if _MODE == 'LVQ':
                for SUB in TYPES:
                    _conf_name  = f'_U{int(_USE)}_TIP{int(_TIP)}_{_NORM}{SUB}'
                    _MODEL_NAME = C.mode_path / f'{_MODE}{_conf_name}{_ext}'
                    model_names.append(_MODEL_NAME)
            
            else:
                _conf_name  = f'_U{int(_USE)}_TIP{int(_TIP)}_{_NORM}'
                _MODEL_NAME = C.mode_path / f'{_MODE}{_conf_name}{_ext}'
                model_names.append(_MODEL_NAME)
#model_names.sort(key=lambda p: p.name.casefold())
#model_names = [MODEL_NAME]
#model_names = []
for name in model_names: print(name)
##########################################
if not Path(C.X_file).exists():  # Downloads and engineers market features only when the canonical feature file is absent.
    import E_TI
    row_count = NUM_ROWS+nBATCH*2  # Downloads extra warm-up rows required by rolling technical indicators.
    E_DATA.GET_DATA        (DATA_FILE = C.D_file, SYMBOL = 'BTCUSDT', INTERVAL = C.interval, NUM_ROWS = row_count)
#   E_DATA.CALC_TI         (DATA_FILE = C.D_file, TI_FILE = C.data_path / 'TI.csv', WIN=512)
    E_TI.CALC_TI           (DATA_FILE = C.D_file, TI_FILE = C.data_path / 'TI.csv', WIN=512)
    E_DATA.CALC_TI_MOMENTUM(DATA_FILE = C.D_file, TI_FILE = C.data_path / 'TI_MOMENT.csv')
    E_DATA.CALC_TI_OVERLAP (DATA_FILE = C.D_file, TI_FILE = C.data_path / 'TI_OVERLAP.csv')
    E_DATA.CALC_TI_REST    (DATA_FILE = C.D_file, TI_FILE = C.data_path / 'TI_REST.csv')

ASSET = E_DATA.LOAD_ASSET(C.D_file)  # Loads the OHLCV series used for labels, weighting, and trading evaluation.
y     = E_DATA.GET_BEST(D_file=C.D_file, out_file=C.Y_file, txn_fees=PAR['TxnFees'], min_gain=0.02)

if len(y) < NUM_ROWS:
    msg = f'Not enough rows: got {len(y)}, expected at least {NUM_ROWS}'
    console.print(Text(msg,style=style1))
    sys.exit()

R_DATA = None
W_DATA = None
WITH_WEIGHT = True #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
if WITH_WEIGHT:
    Y_DATA   = y * 2 - 1  # Converts binary 0/1 labels back to -1/+1 for the weighting functions.
    R_NAME   = os.path.join(C.data_path, 'RET_DATA.csv')
    SIM_NAME = os.path.join(C.data_path, 'SIM.csv')
    W_DATA, R_DATA = CLASSIFIER_AUX.GET_WR_DATA(Y_DATA, ASSET, R_NAME, SIM_NAME)  # Builds the sample-weight vector and return-derived auxiliary targets.
    R_DATA   = R_DATA[-NUM_ROWS:]
    W_DATA   = W_DATA[-NUM_ROWS:]
    
y     = y[-NUM_ROWS:]  # Keeps only the most recent experiment window.
ASSET = ASSET.tail(NUM_ROWS) # # ASSET.tail(nTST) = ASSET.iloc[-N:]
##################################################################################
# DATA SPLITTING MASKS for TRAINING, VALIDATION, and TEST SETS
# num_chunks = nRUN // nBATCH                                               # 88 = 45056 / 512
# n_trn_chunks = int(num_chunks * trn_val_ratio / (1.0 + trn_val_ratio))    # 64 = 80 * 4 / 5
# n_val_chunks = num_chunks - n_trn_chunks                                  # 16 = 80 - 64
if not Path(C.trn_idx_name).exists() or not Path(C.val_idx_name).exists():
    E_SPLIT.write_idx(C.data_path, y, nBATCH=nBATCH, nRUN=nRUN, filter=False, trn_val_ratio=nTRN / nVAL)  # Creates block-based training and validation indices when split files are absent.
#   E_SPLIT.write_split_indices_csv(NUM_ROWS, tst_size=nTST, val_size=nVAL, out_trn=C.trn_idx_name, out_val=C.val_idx_name)
trn_idx = np.loadtxt(C.trn_idx_name, delimiter=',',dtype=int)
val_idx = np.loadtxt(C.val_idx_name, delimiter=',',dtype=int)
tst_idx = range(nRUN,NUM_ROWS)  # Reserves the latest contiguous block as the out-of-sample test set.
nTRN    = len(trn_idx)
nVAL    = len(val_idx)
nTST    = len(tst_idx)
nRUN    = nTRN + nVAL
E_SPLIT.label_statistics(y,trn_idx,val_idx,tst_idx)  # Reports class distributions for training, validation, and test sets.
# input('Press Enter to continue...')
##################################################################################
if TRAIN:
    E_MASTER_AUX.WRITE_MODE(y, NUM_ROWS, trn_idx, val_idx, model_names, ASSET, W_DATA, R_DATA, nBATCH, CONTINUE)  # Trains every selected model configuration.
E_MASTER_AUX.WRITE_PROB(y, NUM_ROWS, trn_idx)  # Generates probability files for all trained models.

NAME_PROB = list(E_MASTER_AUX.iter_PROB_files([C.prob_path,]))
E_MASTER_AUX.WRITE_PERF(y, trn_idx, val_idx, tst_idx, ASSET, NAME_PROB, '_PROB')
E_MASTER_AUX.WRITE_AGG (y, trn_idx )  # Creates ensemble probability aggregations and threshold-adjusted variants.

NAME_OPT  = list(E_MASTER_AUX.iter_PROB_files([C.out_OPT_path,]))
E_MASTER_AUX.WRITE_PERF(y, trn_idx, val_idx, tst_idx, ASSET, NAME_OPT , '_OPT')

NAME_ALL  = list(E_MASTER_AUX.iter_PROB_files([C.prob_path, C.out_OPT_path,]))
E_MASTER_AUX.WRITE_PERF(y, trn_idx, val_idx, tst_idx, ASSET, NAME_ALL , '')
#E_MASTER_AUX.WRITE_PRED(y, NUM_ROWS, trn_idx, val_idx, ASSET)
sys.exit()
##################################################################################
cFILE_NAME_prb  = C.metr_path / f'Cmetric_PROB.csv'
cFILE_NAME_opt  = C.metr_path / f'Cmetric_OPT.csv'
cFILE_NAME_all  = C.metr_path / f'Cmetric.csv'

tFILE_NAME_prb  = C.metr_path / f'Tmetric_PROB.csv'
tFILE_NAME_opt  = C.metr_path / f'Tmetric_OPT.csv'
tFILE_NAME_all  = C.metr_path / f'Tmetric.csv'

Cres_prb = E_FILE.read_metrics_csv(cFILE_NAME_prb)
Cres_opt = E_FILE.read_metrics_csv(cFILE_NAME_opt)
Cres_all = E_FILE.read_metrics_csv(cFILE_NAME_all)

Tres_prb = E_FILE.read_metrics_csv(tFILE_NAME_prb)
Tres_opt = E_FILE.read_metrics_csv(tFILE_NAME_opt)
Tres_all = E_FILE.read_metrics_csv(tFILE_NAME_all)

#E_FILE.print_metrics_table(Cres,transpose=False)
#E_FILE.print_metrics_table(Tres,transpose=True)

SPEC_marker = {1 : ('circle',    550),
               2 : ('rectangle', 550),
               3 : ('star',      550),}

E_FILE.plot_cls_vs_trading(Cres_all, Tres_all,
    x_metric      = 'acc',
    y_metric      = 'Ann_Return',
    locate_split  = 'VAL',
    marker_split  = 'TST',
    marker_metric = 'Ann_Return',
    color_metric  = 'Ann_Return',
    marker_size   = 180,
    neg_cmap      = 'Reds_r',
    pos_cmap      = 'Greens',
    SPEC_marker   = SPEC_marker,)

E_FILE.plot_cls_vs_trading(Cres_prb, Tres_prb,
    x_metric      = 'acc',
    y_metric      = 'Ann_Return',
    locate_split  = 'VAL',
    marker_split  = 'TST',
    marker_metric = 'Ann_Return',
    color_metric  = 'Ann_Return',
    marker_size   = 180,
    neg_cmap      = 'Reds_r',
    pos_cmap      = 'Greens',
    SPEC_marker   = SPEC_marker,)

E_FILE.plot_cls_vs_trading(Cres_opt, Tres_opt,
    x_metric      = 'acc',
    y_metric      = 'Ann_Return',
    locate_split  = 'VAL',
    marker_split  = 'TST',
    marker_metric = 'Ann_Return',
    color_metric  = 'Ann_Return',
    marker_size   = 180,
    neg_cmap      = 'Reds_r',
    pos_cmap      = 'Greens',
    SPEC_marker   = SPEC_marker,)
    
while plt.get_fignums(): plt.pause(0.1)
sys.exit()
# GRAPHICS on FULL TIME SCALE
trn_y_order = np.zeros_like(PREDICT)
val_y_order = np.zeros_like(PREDICT)
tst_y_order = np.zeros_like(PREDICT)

trn_y_order[trn_idx] = PREDICT[trn_idx]
val_y_order[val_idx] = PREDICT[val_idx]
tst_y_order[tst_idx] = PREDICT[tst_idx]

E_PERF.trade_performance_calculations(ASSET, trn_y_order, PAR, DRAW=True, title=f'{MODEL_NAME} TRN')
E_PERF.trade_performance_calculations(ASSET, val_y_order, PAR, DRAW=True, title=f'{MODEL_NAME} VAL')
E_PERF.trade_performance_calculations(ASSET, tst_y_order, PAR, DRAW=True, title=f'{MODEL_NAME} TST')

while plt.get_fignums(): plt.pause(0.1)
sys.exit()
#y = y * 2 - 1
#preds  = E_NUMBA_NORM.hysteresis(np.asarray(probs), lo=0.40, hi=0.60, init=0)
#import EVO_FUNC
#EVO_FUNC.INFO_HISTOGRAM(probs,y,PREDICT,name='ALL')
#EVO_FUNC.INFO_HISTOGRAM(probs[trn_idx],y[trn_idx],PREDICT[trn_idx],name='TRN')
#EVO_FUNC.INFO_HISTOGRAM(probs[val_idx],y[val_idx],PREDICT[val_idx],name='VAL')
#EVO_FUNC.INFO_HISTOGRAM(probs[ -nTST:],y[ -nTST:],PREDICT[ -nTST:],name='TST')
