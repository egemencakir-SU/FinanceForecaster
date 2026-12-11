style1='underline bold rgb(255,0,0) on rgb(0,0,255)'
style2='rgb(0,255,0) on rgb(0,0,255)'
style3='underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def write_split_indices_csv(N, tst_size=1000, val_size=3000, out_trn='trn_idx.csv', out_val = 'val_idx.csv'):
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom write_split_indices_csv function in E_SPLIT.py:'
    console.print(Text(msg0,style=style3))
    
    min_trn = 1000
    if N <= (min_trn + tst_size + val_size + 1):
        msg1 = f'\t ValueError: ' + f'{N} is too small for requested {tst_size} + {val_size} + {min_trn}'
        console.print(Text(msg1,style=style1))
        sys.exit()

    trn_size    = N - (val_size + tst_size)  # Assigns all rows before validation and test windows to training.
    trn_start   = 0
    val_start   = trn_size
    tst_start   = N - tst_size
    trn_end     = trn_start + trn_size
    val_end     = val_start + val_size
    tst_end     = tst_start + tst_size
    trn_idx     = np.arange(trn_start, trn_end, dtype=np.int64)  # Creates the contiguous training index range.
    val_idx     = np.arange(val_start, val_end, dtype=np.int64)  # Creates the contiguous validation index range immediately after training.

    np.savetxt(out_trn, trn_idx, fmt='%d', delimiter=',')
    np.savetxt(out_val, val_idx, fmt='%d', delimiter=',')
##################################################################################
def write_idx(base_path,Y_DATA,nBATCH,nRUN,filter = False, trn_val_ratio  = 8):  # Creates block-based training and validation splits within the run window.
    import time
    import numpy as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0 = '\nfrom write_idx function in E_SPLIT.py:'
    console.print(Text(msg0,style=style3))
    
    if False:
        from sklearn.model_selection import StratifiedShuffleSplit
        nDATA      = len(Y_DATA)
        nTST       = nDATA - RUN
        idx_all    = np.arange(nDATA)
        tst_idx    = idx_all[-nTST:]
        run_idx    = idx_all[:-nTST]
        Y_run      = y[run_idx]
        iRUN       = StratifiedShuffleSplit(n_splits=1, test_size=nVAL, random_state=123)
        iTRN, iVAL = next(iRUN.split(run_idx, Y_run))

        trn_idx    = run_idx[iTRN]
        val_idx    = run_idx[iVAL]
        trn_idx    = np.sort(trn_idx)
        val_idx    = np.sort(val_idx)
        tst_idx    = np.sort(tst_idx)

        base = Path(base_path)
        base.mkdir(parents=True, exist_ok=True)
        np.savetxt(str(base / 'trn_idx.csv'), trn_idx, delimiter=',', fmt='%d')
        np.savetxt(str(base / 'val_idx.csv'), val_idx, delimiter=',', fmt='%d')
        return

    
# nTRN:125952 nVAL:41648 nTST:10000 nDATA:177600
# num_chunks:32 min_block:1047 max_block:1571
    num_chunks = nRUN // nBATCH             # 72 = 36864 / 512
    rem        = nRUN - num_chunks * nBATCH
    msg2       = f'\t num_chunks  : {num_chunks}'
    console.print(Text(msg2,style=style2))
    if True:
        if nBATCH <= 0 or nRUN <= 0:
            msg1 = f'\t ValueError: nBATCH and nRUN must be > 0'
            console.print(Text(msg1,style=style1))
            sys.exit()
            
        rng = np.random.default_rng(int(time.time_ns() & 0xFFFFFFFFFFFF))  # Seeds chunk selection from the current high-resolution system time.

        if num_chunks == 0:
            trn_idx = np.array([], dtype=np.int64)
            val_idx = np.arange(0, nRUN, dtype=np.int64)
        else:
            n_trn_chunks = int(num_chunks * trn_val_ratio / (1.0 + trn_val_ratio)) # 64 = 72 * 8 / 9
            n_val_chunks = num_chunks - n_trn_chunks
            trn_chunks   = rng.choice(num_chunks, size=n_trn_chunks, replace=False) # # choose size unique integers from range(num_chunks)
            trn_chunks = np.sort(trn_chunks)

            trn_mask   = np.zeros(num_chunks, dtype=bool)
            trn_mask[trn_chunks] = True  # Marks selected chunks as training chunks.
            val_chunks = np.nonzero(~trn_mask)[0]  # Assigns every remaining complete chunk to validation.

            msg3       = f'\t n_trn_chunks  : {n_trn_chunks}'
            msg4       = f'\t n_val_chunks  : {n_val_chunks}'
            console.print(Text(msg3,style=style2))
            console.print(Text(msg4,style=style2))
            def expand_chunks(chunk_ids):
                # shape: (len(chunk_ids), nBATCH) then flatten
                starts = (chunk_ids.astype(np.int64) * nBATCH)[:, None]
                offs   = np.arange(nBATCH, dtype=np.int64)[None, :]
                return (starts + offs).ravel()  # Expands chunk identifiers into their individual sample indices.

            trn_idx = expand_chunks(trn_chunks)
            val_idx = expand_chunks(val_chunks)

            if rem > 0:
                tail    = np.arange(num_chunks * nBATCH, nRUN, dtype=np.int64)
                val_idx = np.concatenate([val_idx, tail], axis=0)  # Assigns any incomplete remainder at the end of the run window to validation.

        base = Path(base_path)
        base.mkdir(parents=True, exist_ok=True)
        np.savetxt(str(base / 'trn_idx.csv'), trn_idx, delimiter=',', fmt='%d')
        np.savetxt(str(base / 'val_idx.csv'), val_idx, delimiter=',', fmt='%d')
        return

    
    MN_BLCK_SIZE = int(np.floor(nRUN*0.20/num_chunks)) # 65 (15m nDATA=207360 nTest=10000 nRUn=197360)
    MX_BLCK_SIZE = int(np.floor(nRUN*0.30/num_chunks)) # 261

    trn_idx, val_idx = chunkwise_random_blocks(nRUN,nBATCH,
            min_block=MN_BLCK_SIZE,
            max_block=MX_BLCK_SIZE,
            num_chunks=num_chunks)
    if filter == True:
        Y_DATA = Y_DATA[:nRUN]
        Y_DATA = Y_DATA.astype(np.int32)
        Y_DATA = Y_DATA.reshape(nRUN)
        labels = np.zeros((nRUN, 2), dtype=np.int32)
        labels[:, 0]  = np.arange(nRUN)
        labels[:, 1]  = Y_DATA
        forced_values = extract_transition_windows(labels[:,1], pre=2, post=2)
        forced_values = forced_values[(forced_values < nRUN) & (forced_values >= 1000)]

        trn_idx = balance_train_only(labels, trn_idx)
        trn_idx = np.unique(np.concatenate((trn_idx, forced_values)))

    nTRN    = (len(trn_idx) // nBATCH) * nBATCH  # floor to batch-multiple
    trn_idx = np.sort(trn_idx)
    trn_idx = trn_idx[:nTRN]

    trn_mask = np.zeros(nRUN, dtype=bool)
    trn_mask[trn_idx] = True

    all_indices = np.arange(nRUN)
    val_idx     = all_indices[~trn_mask]
    val_idx     = np.sort(val_idx)
    val_idx     = np.array(val_idx)

#    np.random.shuffle(trn_idx)
    trn_idx = np.array(trn_idx)
    
    np.savetxt(base_path + '/trn_idx.csv', trn_idx, delimiter=',', fmt='%d')
    np.savetxt(base_path + '/val_idx.csv', val_idx, delimiter=',', fmt='%d')

    msg3 = f'\t MN_BLCK_SIZE: {MN_BLCK_SIZE}'
    msg4 = f'\t MX_BLCK_SIZE: {MX_BLCK_SIZE}'
    console.print(Text(msg3,style=style2))
    console.print(Text(msg4,style=style2))
##################################################################################
def chunkwise_random_blocks(N, nBATCH,min_block=10, max_block=15, num_chunks=20):  # Alternative splitter that samples one random validation block from each larger temporal chunk.
    import numpy as np
 #  rng = np.random.default_rng(100)
    rng = np.random.default_rng()   # Uses nondeterministic sampling for random validation blocks.
    chunk_size  = N // num_chunks # 197360/1024 = 192
    chunk_starts = np.arange(num_chunks) * chunk_size  # (num_chunks,)
    block_sizes = rng.integers(min_block, max_block + 1, size=num_chunks)  # Draws an independent validation-block length for each temporal chunk.
    max_offsets = np.maximum(chunk_size - block_sizes, 0)
    randF       = rng.random(num_chunks)
    offsets     = np.floor(randF * max_offsets).astype(np.int32)
    offsets     = offsets % (max_offsets + 1)
    val_starts  = chunk_starts + offsets
    val_ends    = val_starts + block_sizes
    val_indices = np.concatenate([np.arange(start, end) for start, end in zip(val_starts, val_ends)])  # Collects all sampled validation blocks into one index vector.
#   val_indices   = val_indices[val_indices <= (N-30000)] # Last 30K values are reserved for training
    forced_values = np.arange(0, 1024) # Reserves the first 1024 samples because the initial rolling context is not fully settled.
    val_indices   = np.unique(np.concatenate((val_indices, forced_values)))
    
    nTRN    = ((N-len(val_indices)) // nBATCH) * nBATCH
    EK      = nBATCH-(N-len(val_indices)-nTRN)
    alt = 1024-EK
    if(alt < 1023 and alt > 100):
        val_indices   = np.concatenate((val_indices[:alt], val_indices[1024:]))
  
    val_indices = np.sort(val_indices)
    all_indices = np.arange(N)
    val_mask    = np.zeros(N, dtype=bool)
    val_mask[val_indices] = True
    train_indices = all_indices[~val_mask]
    
    train_indices = np.array(train_indices)
    val_indices   = np.array(val_indices)
    '''
    nTRN          = int(np.floor(N*0.9))
    nVAL          = nRUN-nTRN
    indices       = np.random.shuffle(np.range(nRUN))
    train_indices = indices[nVAL:]
    val_indices   = indices[:nVAL]
    '''
    return train_indices, val_indices
##################################################################################
def balance_train_only(labels, trn_idx):  # Balances only the training subset by random undersampling of the majority class.
    import numpy as np

    y_train = labels[trn_idx,1]
    pos_idx = trn_idx[y_train == 1]
    neg_idx = trn_idx[y_train == 0]

    n_keep  = min(len(pos_idx), len(neg_idx))  # Uses the minority-class count as the retained size for each class.
    neg_bal = np.random.choice(neg_idx, size=n_keep, replace=False)
    pos_bal = np.random.choice(pos_idx, size=n_keep, replace=False)

    trn_balanced = np.concatenate([neg_bal, pos_bal])
    return np.array(sorted(trn_balanced), dtype=int)
##################################################################################
def extract_transition_windows(labels, pre, post):  # Returns sample indices surrounding label transitions for optional split enrichment.
    import numpy as np
    labels = np.asarray(labels)
    change_indices = np.where(labels[1:] != labels[:-1])[0] + 1  # Finds every point where the class label changes.
    centers = change_indices - 1
    result_indices = set()
    for c in centers:
        start = max(c - pre + 1, 0)
        end = min(c + post + 1, len(labels))
        result_indices.update(range(start, end))

    return np.array(sorted(result_indices), dtype=int)
##################################################################################
def label_statistics(y,trn_idx,val_idx,tst_idx):  # Reports sample proportions and binary class distributions for train, validation, and test splits.
    import numpy as np
    from tabulate     import tabulate
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0 = '\nfrom label_statistics function in E_SPLIT.py:'
    console.print(Text(msg0,style=style3))
    
    nTRN    = len(trn_idx)
    nVAL    = len(val_idx)
    nTST    = len(tst_idx)
    nRUN    = nTRN + nVAL
    nDATA   = nTRN + nVAL + nTST

    # Calculate split sizes and class-distribution statistics.
    r0_trn = np.round(100*np.sum(y[trn_idx] == 0)/nTRN , 2)  # Computes the percentage of class 0 in the training split.
    r0_val = np.round(100*np.sum(y[val_idx] == 0)/nVAL , 2)
    r0_tst = np.round(100*np.sum(y[ -nTST:] == 0)/nTST , 2)
    r0_all = np.round(100*np.sum(y          == 0)/nDATA, 2)
    rn_trn = np.round(100*nTRN/nDATA, 2)
    rn_val = np.round(100*nVAL/nDATA, 2)
    rn_tst = np.round(100*nTST/nDATA, 2)

    msg1 = f'\t Y_DATA shape: {y.shape}'
    msg2 = f'\t nTRN:{nTRN} nVAL:{nVAL} nTST:{nTST} nDATA:{nDATA}'
    msg3 = f'\t %TRN:{rn_trn} %VAL:{rn_val} %TST:{rn_tst}'
    msg4 = f'\t Class distribution trn:({r0_trn}, {100.0-r0_trn})'
    msg5 = f'\t Class distribution val:({r0_val}, {100.0-r0_val})'
    msg6 = f'\t Class distribution tst:({r0_tst}, {100.0-r0_tst})'
    msg7 = f'\t Class distribution all:({r0_all}, {100.0-r0_all})'
    
    console.print(Text(msg1,style=style2))
    console.print(Text(msg2,style=style2))
    console.print(Text(msg3,style=style2))
    console.print(Text(msg4,style=style2))
    console.print(Text(msg5,style=style2))
    console.print(Text(msg6,style=style2))
    console.print(Text(msg7,style=style2))

    cols = ['TRN', 'VAL', 'TST', 'ALL']
    table_data = [
        ['n_sample', nTRN, nVAL, nTST, nDATA],
        ['ratio',    rn_trn,  rn_val, rn_tst,  ],
        ['class',f'({r0_trn}, {100-r0_trn})',
                 f'({r0_val}, {100-r0_val})',
                 f'({r0_tst}, {100-r0_tst})',
                 f'({r0_all}, {100-r0_all})']]
#    print(tabulate(table_data, headers=[''] + cols, tablefmt='github'))
    print()
    msg8 = tabulate(table_data, headers=[''] + cols, tablefmt='github')
    console.print(Text(msg8,style=style2))
    print()

