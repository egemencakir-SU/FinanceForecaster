##################################################################################
def die(msg: str):  # Terminates execution immediately with a consistent error prefix.
    import sys
    sys.exit(f'[ERROR] {msg}')
##################################################################################
def read_pred_csv(pred_path):  # Loads RAW probabilities, true labels, and discrete predictions from a prediction CSV.
    import numpy as np
    import csv
    if not pred_path.exists(): die(f'Missing PRED file: {pred_path}')
    rows = []
    with pred_path.open('r', newline='') as f:
        reader = csv.reader(f, delimiter=',')
        header = next(reader)
        for r in reader:
            if r: rows.append(r)

    col_idx = {name: i for i, name in enumerate(header)}  # Maps column names to positions for robust field extraction.
    for k in ('RAW', 'TRUE', 'PREDICT'):
        if k not in col_idx: die(f'PRED header missing {k}')

    RAW = np.asarray([float(r[col_idx['RAW']]) for r in rows])
    TRUE = np.asarray([ int(r[col_idx['TRUE']]) for r in rows])
    PRED = np.asarray([ int(r[col_idx['PREDICT']]) for r in rows])

    return header, rows, RAW, TRUE, PRED, len(rows)
##################################################################################
def read_file_with_control(file_path, HEADER=True):  # Loads an aligned tab-separated supporting file with optional header parsing.
    import csv
    if not file_path.exists(): die(f'Missing tab file: {path}')
    header = []
    with file_path.open('r', newline='') as f:
        reader = csv.reader(f, delimiter='\t')
        if HEADER == True: header = next(reader)
        rows = [r for r in reader if r]
    return header, rows
##################################################################################
def class_label(t: int, p: int) -> str:  # Maps a binary true/predicted pair to TP, TN, FP, or FN.
    t = 1 if t > 0 else 0
    p = 1 if p > 0 else 0

    if t == 1 and p == 1: return 'TP'
    if t == 0 and p == 0: return 'TN'
    if t == 0 and p == 1: return 'FP'
    return 'FN'
##################################################################################
def accuracy_from_raw(filename, high_thr=0.7, low_thr=0.0, thr_pred=0.5):  # Evaluates accuracy and MCC only on predictions outside the selected RAW confidence interval.
    '''
| MCC     | Interp.    | Acc.(%)| Performance label    | Typical interpretation                 |
| ------- | ---------- |------- | -------------------- | -------------------------------------- |
| < 0.0   | Worse      | < 50   | Worse than random    | Model is misleading or labels inverted |
| 0.0–0.2 | Very weak  | 50–60  | Random/very weak     | No practical value                     |
| 0.2–0.4 | Weak       | 60–70  | Weak                 | Marginal signal                        |
| 0.4–0.6 | Moderate   | 70–80  | Fair                 | Usable only with support metrics       |
| 0.6–0.8 | Strong     | 80–90  | Good                 | Solid baseline                         |
| > 0.8   | Excellent  | 90–95  | Very good            | Strong classifier                      |
|         |            | > 95   | Excellent/suspicious | Verify overfitting, leakage, imbalance |
    '''
    import numpy as np
    import csv
    correct = 0.0
    total   = 0.0

    TP   = TN = FP = FN = 0.0
    raw  = []
    true = []

    with open(filename, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw.append(float(row['RAW']))
            true.append(int(row['TRUE']))

    raw  = np.array(raw , dtype=float)
    true = np.array(true, dtype=float)

    for i in range(len(raw)-10000, len(raw)):
 #   for i in range(0, len(raw)-10000):
        if not (raw[i] > high_thr or raw[i] < low_thr): continue  # Ignores predictions that do not satisfy the confidence filter.

        pred = 1.0 if raw[i] > thr_pred else -1.0
        total += 1.0
        if pred == true[i]:
            correct += 1.0
            if pred == 1.0: TP += 1.0
            else: TN += 1.0
        else:
            if pred == 1.0: FP += 1.0
            else: FN += 1.0

    if total == 0: return 0.0, 0.0

    acc  = correct / total
    denom = float(TP+FP) * float(TP+FN) * float(TN+FP) * float(TN+FN)
    mcc   = 0.0 if denom == 0 else (TP*TN - FP*FN) / np.sqrt(denom)  # Computes Matthews correlation coefficient directly from the confusion-matrix counts.

    print(
        f'acc {acc:.3f} mcc {mcc:.3f} '
        f'high_thr {high_thr:.2f} low_thr {low_thr:.2f} total {int(total)} '
        f'TP {int(TP)} TN {int(TN)} FP {int(FP)} FN {int(FN)}'
    )
    return acc, mcc
##################################################################################
def plot_hist(ax, bin_edges, data,title, xlim=None, ylim=None):
    ax.hist(data, bins=bin_edges)
    ax.set_title(title)
    ax.set_xlabel('RAW')
    ax.set_ylabel('Count')
    if xlim is not None: ax.set_xlim(xlim)
    if ylim is not None: ax.set_ylim(ylim)
##################################################################################
def apply_grid(ax):
    ax.minorticks_on()
    ax.grid(True, which='major', linestyle='-', alpha=0.6)
    ax.grid(True, which='minor', linestyle=':', alpha=0.4)
##################################################################################
def INFO_HISTOGRAM(RAW,TRUE,PRED,name=None,outlier=1):  # Plots probability distributions separated by confusion-matrix outcome.
    import numpy as np
    import matplotlib.pyplot as plt
    if name is None: name = 'Histogram'
    
    BINS    = 100
    XRANGE  = (0.0, 1.0) #(RAW_LO, RAW_HI)
    YRANGE  = (0, 2500)
    XRANGE  = None
    YRANGE  = None
    n       = min(outlier, len(RAW))
    RAW     = RAW[:-n]
    TRUE    = TRUE[:-n]>0
    PRED    = PRED[:-n]>0

    tp = (TRUE == 1) & (PRED == 1)  # Builds the true-positive mask.
    tn = (TRUE == 0) & (PRED == 0)  # Builds the true-negative mask.
    fp = (TRUE == 0) & (PRED == 1)  # Builds the false-positive mask.
    fn = (TRUE == 1) & (PRED == 0)  # Builds the false-negative mask.

    RAW_TP = RAW[tp]
    RAW_TN = RAW[tn]
    RAW_FP = RAW[fp]
    RAW_FN = RAW[fn]
    RAW_CO = RAW[tp | tn]  # Collects correctly classified samples: TP + TN.
    RAW_ER = np.concatenate((RAW_FP, RAW_FN))  # Collects classification errors: FP + FN.
    
    bin_edges   = np.histogram_bin_edges(RAW, bins=BINS)  # Uses one shared bin definition across all histogram panels.

    plt.ion()
#   fig, axes = plt.subplots(4, 4, figsize=(20, 6), constrained_layout=True)
    fig, axes = plt.subplots(4, 4, figsize=(20, 6), layout='constrained')
    ax_all = axes[0, 1]
    ax_TFPN= axes[0, 3]
    ax_T   = axes[0, 0]
    ax_TPN = axes[1, 0]
    ax_co  = axes[1, 1]
    ax_F   = axes[0, 2]
    ax_FPN = axes[1, 2]
    ax_er  = axes[1, 3]
    ax_tp  = axes[2, 0]
    ax_tn  = axes[2, 1]
    ax_fp  = axes[2, 2]
    ax_fn  = axes[2, 3]
    ax_TR  = axes[3, 0]
    ax_FA  = axes[3, 1]
    axes[3, 2].axis('off')
    axes[3, 3].axis('off')
    #axes[1, 3].axis('off')
    def decor(ax, xlabel, ylabel, xrange, yrange, title):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.set_xlim(xrange)
        ax.set_ylim(yrange)
    
    lab = ['TP','TN','FP','FN']
    ax_all.hist([RAW_TP, RAW_TN, RAW_FP, RAW_FN], bins=bin_edges, stacked=True, label= lab)
    decor(ax_all,'RAW','Count',XRANGE,YRANGE, name+' stacked by TP/TN/FP/FN')

    lab = ['TP','TN']
    ax_T.hist([RAW_TP, RAW_TN], bins=bin_edges, stacked=True, label= lab)
    decor(ax_T, 'RAW','Count',XRANGE,YRANGE, name+' stacked by TP/TN')

    lab = ['FP','FN']
    ax_F.hist([RAW_FP, RAW_FN], bins=bin_edges, stacked=True, label= lab)
    decor(ax_F, 'RAW','Count',XRANGE,YRANGE, name+' stacked by FP/FN')

    ax_TFPN.hist(RAW_TP, bins=bin_edges, alpha=0.4, label='TP')
    ax_TFPN.hist(RAW_TN, bins=bin_edges, alpha=0.4, label='TN')
    ax_TFPN.hist(RAW_FP, bins=bin_edges, alpha=0.4, label='FP')
    ax_TFPN.hist(RAW_FN, bins=bin_edges, alpha=0.4, label='FN')
    decor(ax_TFPN, 'RAW','Count',XRANGE,YRANGE, name+' TP vs TN vs FP vs FN')

    ax_TPN.hist(RAW_TP, bins=bin_edges, alpha=0.4, label='TP')
    ax_TPN.hist(RAW_TN, bins=bin_edges, alpha=0.4, label='TN')
    decor(ax_TPN, 'RAW','Count',XRANGE,YRANGE, name+' TP vs TN')

    ax_FPN.hist(RAW_FP, bins=bin_edges, alpha=0.4, label='FP')
    ax_FPN.hist(RAW_FN, bins=bin_edges, alpha=0.4, label='FN')
    decor(ax_FPN, 'RAW','Count',XRANGE,YRANGE, name+' FP vs FN')

    plot_hist(ax_co,bin_edges, RAW_CO, name + ' TP + TN',xlim=XRANGE,ylim=YRANGE)
    plot_hist(ax_er,bin_edges, RAW_ER, name + ' FP + FN',xlim=XRANGE,ylim=YRANGE)
    plot_hist(ax_tp,bin_edges, RAW_TP, name + ' TP',xlim=XRANGE,ylim=YRANGE)
    plot_hist(ax_tn,bin_edges, RAW_TN, name + ' TN',xlim=XRANGE,ylim=YRANGE)
    plot_hist(ax_fp,bin_edges, RAW_FP, name + ' FP',xlim=XRANGE,ylim=YRANGE)
    plot_hist(ax_fn,bin_edges, RAW_FN, name + ' FN',xlim=XRANGE,ylim=YRANGE)

    lab = ['TP','FN']
    ax_TR.hist([RAW_TP, RAW_FN], bins=bin_edges, stacked=True, label= lab)
    decor(ax_TR, 'RAW','Count',XRANGE,YRANGE, name + ' stacked by TP/FN')
    
    lab = ['TN','FP']
    ax_FA.hist([RAW_TN, RAW_FP], bins=bin_edges, stacked=True, label= lab)
    decor(ax_FA, 'RAW','Count',XRANGE,YRANGE, name + ' stacked by TN/FP')
    
    # Apply major and minor grids to every active diagnostic subplot.
    for ax in (ax_all, ax_T, ax_TPN, ax_F, ax_FPN, ax_TFPN, ax_co, ax_er, ax_tp, ax_tn, ax_fp, ax_fn, ax_TR, ax_FA): apply_grid(ax)

#   fig.tight_layout()
#   fig.savefig(fname, dpi=150, bbox_inches='tight')
#   plt.close(fig)
    fig.show()
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    '''
    fig, axes = plt.subplots(1, 1, figsize=(20, 8), constrained_layout=True)
    ax_TFPN = axes
    ax_TFPN.hist(RAW_TP, bins=bin_edges, alpha=0.2, label='TP')
    ax_TFPN.hist(RAW_TN, bins=bin_edges, alpha=0.2, label='TN')
    ax_TFPN.hist(RAW_FP, bins=bin_edges, alpha=0.2, label='FP')
    ax_TFPN.hist(RAW_FN, bins=bin_edges, alpha=0.2, label='FN')
    ax_TFPN.set_title('RAW (ALL) — TP vs TN vs FP vs FN')
    ax_TFPN.set_xlabel('RAW')
    ax_TFPN.set_ylabel('Count')
    ax_TFPN.legend()
    apply_grid(ax_TFPN)
    fig.show()
    plt.pause(0.5)
    '''
##################################################################################
def FILTER_DATA(pred_file,OUT_DIR,  RAW_LO = 0.10,RAW_HI = 0.90):  # Filters aligned datasets according to model RAW probability confidence.
    import numpy as np
    import csv
    
    base_path = pred_file.parent
#    OUT_DIR = base_path / '_FILTER_OUT'
    OUT_DIR.mkdir(parents=True, exist_ok=True)  # Creates the output directory before writing filtered datasets.
    
    WRITE_PRED_FILTERED = True
    WRITE_PRED_REMOVED  = True
    WRITE_PER_CLASS     = False # Controls whether separate TP/TN/FP/FN/ERR files are also written.
    WRITE_FILTER_ALL    = True  # Writes one filtered copy of every aligned input file.
    
    TAB_FILES = [
        base_path / 'SIM.csv',
        base_path / 'RET_DATA.csv',
        base_path / 'DATA_TIME.csv',
        base_path / 'TI_ALL.csv',
        base_path / 'TI_MOMENT.csv',
        base_path / 'TI_OVERLAP.csv',
        base_path / 'TI_REST.csv',
        base_path / 'BEST_pos_org.csv'
    ]
    #########################################################
    PRED_HDR, PRED_ROWS, RAW, TRUE, PREDICT, n_pred = read_pred_csv(pred_file)  # Loads the reference prediction file that defines filtering and row alignment.
 #   print(f'{n_pred} Rows in {pred_file}')

    tab_data = []  # Stores aligned (path, header, rows) tuples for every supporting tab-separated file.
    for p in TAB_FILES:
        if   p.stem == 'BEST_pos_org': HEADER = False
        elif p.stem == 'RET_DATA'    : HEADER = False
        else: HEADER=True
        hdr, rows = read_file_with_control(p,HEADER)
        n = len(rows)
#       print(f'{n} Rows in {p.name}')
        tab_data.append((p, hdr, rows))

    for p, hdr, rows in tab_data:
        if len(rows) != n_pred:  # Verifies that every supporting dataset has exactly the same number of rows as predictions.
            die(f'Length mismatch: {p.name} has {len(rows)} rows, but PRED has {n_pred} rows.')
#   print('[OK] All files have matching lengths.\n')
    #########################################################
    # Build the retention mask from the configured RAW probability thresholds.
    mask = (RAW > RAW_LO) & (RAW < RAW_HI)  # Retains samples whose RAW values lie inside the configured interval.
    mask[max(0, mask.size - 10_000):] = True # Always retain the final 10,000 test samples regardless of the RAW filter.
    idx = np.nonzero(mask)[0]  # Converts the Boolean retention mask into explicit row indices.

    from rich.console import Console
    from rich.text import Text
    console = Console()
    style1='underline bold rgb(255,0,0) on rgb(255,255,255)'
    msg = (f'Filter: RAW < {RAW_LO} OR RAW > {RAW_HI} -> selected {len(idx)} / {n_pred} deleted {n_pred-len(idx)}')
    msg = Text(msg,style=style1)
    console.print(msg)
    '''
    trn_idx = np.loadtxt(str(base_path / 'trn_idx.csv'), delimiter=',', dtype=int)
    val_idx = np.loadtxt(str(base_path / 'val_idx.csv'), delimiter=',', dtype=int)
    trn_idx_filt = trn_idx[mask[trn_idx]]
    val_idx_filt = val_idx[mask[val_idx]]
    np.savetxt(str(OUT_DIR / 'trn_idx.csv'), trn_idx_filt, fmt='%d', delimiter=',')
    np.savetxt(str(OUT_DIR / 'val_idx.csv'), val_idx_filt, fmt='%d', delimiter=',')
    N1 = len(trn_idx)+len(val_idx)
    N2 = len(trn_idx_filt)+len(val_idx_filt)
    
    if len(idx) != N2+10_000 or n_pred != N1+10_000:
        print(n_pred,N1+10_000)
        print(len(idx),N2)
        die(f'Length mismatch')
    '''
    #########################################################
    if WRITE_PRED_FILTERED:
        out_f = OUT_DIR / (pred_file.stem + '__FILTERED.csv')
        with out_f.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(PRED_HDR)
            for i in idx: w.writerow(PRED_ROWS[i])  # Writes only retained prediction rows to the filtered output.
#       print(f'[OK] wrote {out_f}')

    if WRITE_PRED_REMOVED:
        out_r = OUT_DIR / (pred_file.stem + '__REMOVED.csv')
        with out_r.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(PRED_HDR)
            for i in range(n_pred):
                if not mask[i]: w.writerow(PRED_ROWS[i])
#       print(f'[OK] wrote {out_r}')
    #########################################################
    for in_path, hdr, rows in tab_data:
        stem    = in_path.stem
    #   out_hdr = list(hdr) + ['RAW', 'TRUE', 'PREDICT', 'CLS']
        out_hdr = list(hdr)
        outputs = {}

        if WRITE_FILTER_ALL:
            outputs['FILTER'] = OUT_DIR / f'{stem}.csv'
        if WRITE_PER_CLASS:
            outputs['TP']  = OUT_DIR / f'{stem}_TP.csv'
            outputs['TN']  = OUT_DIR / f'{stem}_TN.csv'
            outputs['FP']  = OUT_DIR / f'{stem}_FP.csv'
            outputs['FN']  = OUT_DIR / f'{stem}_FN.csv'
            outputs['ERR'] = OUT_DIR / f'{stem}_ERR.csv'  # FP+FN

        handles = {}
        writers = {}
        try:
            for k, outp in outputs.items():
                h = outp.open('w', newline='')
                handles[k] = h
                w = csv.writer(h, delimiter='\t')
                writers[k] = w
                w.writerow(out_hdr)
            for i in idx:
                t   = int(TRUE[i])
                p   = int(PREDICT[i])
                cls = class_label(t, p)  # Classifies each retained sample as TP, TN, FP, or FN for optional per-class outputs.
    #           out = list(rows[i]) + [f'{RAW[i]:.18g}', str(t), str(p), cls]
                out = list(rows[i])

                if WRITE_FILTER_ALL: writers['FILTER'].writerow(out)
                if WRITE_PER_CLASS:
                    writers[cls].writerow(out)
                    if cls in ('FP', 'FN'): writers['ERR'].writerow(out)
#           print(f'[OK] Wrote filtered outputs for {in_path.name}')

        finally:
            for h in handles.values():
                try: h.close()
                except Exception: pass

#   print(f'[DONE] Outputs in: {OUT_DIR}')
##################################################################################
