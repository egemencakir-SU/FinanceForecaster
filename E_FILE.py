style1='underline bold rgb(255,0,0) on rgb(0,0,255)'
style2='rgb(0,255,0) on rgb(0,0,255)'
style3='underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def make_name(base, params, ext):  # Builds a deterministic filename from a base name, parameter dictionary, and extension.
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom make_name function in E_FILE.py:'
    console.print(Text(msg0,style=style3))
    
    parts = [base]
    for k, v in params.items(): parts.append(f'{k}_{v}')
    ext = str(ext).lstrip('.')
    return f"{'_'.join(parts)}.{ext}"
##################################################################################
def should_Write(file1='TI.csv', file2='B.csv', recent_sec=60):  # Returns whether a derived file should be regenerated from its source file timestamp.
    import sys
    import time
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom should_Write function in E_FILE.py:'
    console.print(Text(msg0,style=style3))
    
    p1 = Path(file1)
    p2 = Path(file2)
    
    if not p1.exists():
        msg1 = f'\t FileNotFoundError: Support file not found: {file1}'
        console.print(Text(msg1,style=style1))
        sys.exit()

    if p2.exists():
        msg2 = f'\t {file2} exists'
        console.print(Text(msg2,style=style2))
        mtime2 = p2.stat().st_mtime
        if p1.stat().st_mtime > mtime2:  # Regenerates the output whenever the supporting input file is newer.
            msg3 = f'\t {file2} will be re-written ({file1} is newer)'
            console.print(Text(msg3,style=style2))
            return True
#        if (time.time()-mtime2) > recent_sec:
#            msg4 = f'\t It  will be re-written (was NOT modified within last {recent_sec} sec)'
#            console.print(Text(msg4,style=style2))
#            return True
    else:
        msg5 = f'\t {file2} is missing, it  will be written'
        console.print(Text(msg5,style=style2))
        return True
    msg6 = f'\t {file2} is up to date, will not be written'
    console.print(Text(msg6,style=style2))
    return False
##################################################################################
def write_metrics_csv(filename, met):  # Appends one metric dictionary to a CSV file while serializing structured values as JSON.
    import csv
    import json
    from pathlib import Path
    from rich.console import Console
    from rich.text    import Text
#   console = Console()
#   msg0    = f'\nfrom write_metrics_csv function in E_FILE.py:'
#   console.print(Text(msg0,style=style3))
    
    filename = Path(filename)
    row = {}
    for key, value in met.items():
        if isinstance(value, (list, dict, tuple)): row[key] = json.dumps(value)
        else: row[key] = value
    write_header = not filename.exists() or filename.stat().st_size == 0  # Writes the CSV header only for a new or empty metrics file.
    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:  writer.writeheader()
        writer.writerow(row)
##################################################################################
def read_metrics_csv(filename):  # Restores metric rows from CSV and decodes numeric and JSON-encoded values.
    import csv
    import json
    from rich.console import Console
    from rich.text    import Text
#   console = Console()
#   msg0    = f'\nfrom read_metrics_csv function in E_FILE.py:'
#   console.print(Text(msg0,style=style3))
    
    rows = []
    with open(filename, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, value in row.items():
                if value is None or value == '':
                    row[key] = None
                    continue
                try:
                    decoded = json.loads(value)
                    if isinstance(decoded, (list, dict)):
                        row[key] = decoded
                        continue
                except Exception: pass
                try:
                    row[key] = float(value)
                    continue
                except ValueError: pass
                row[key] = value
            rows.append(row)
    return rows
##################################################################################
def plot_cls_vs_trading_OLD(cls_rows,trd_rows, x_metric='acc', y_metric='Cum_Return', locate_split='VAL', marker_split='TST', marker_metric=None, color_metric=None, marker_size=120, neg_cmap='Reds_r', pos_cmap='Greens', split_names=('TRN', 'VAL', 'TST'), figsize=(9, 6), annotate=True, show_index=True, show_model_name=False, debug=False,):

    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from rich.console import Console
    from rich.text import Text

    console = Console()
    msg0 = f'\nfrom plot_cls_vs_trading function in E_FILE.py:'
    console.print(Text(msg0, style=style3))

    if marker_metric is None: marker_metric = y_metric
    if color_metric  is None: color_metric = marker_metric

    locate_split = locate_split.upper()
    marker_split = marker_split.upper()
    split_names = tuple(sp.upper() for sp in split_names)

    def split_model_name(name):
        name = str(name)
        for sp in split_names:
            suffix = "_" + sp
            if name.endswith(suffix):
                base = name[:-len(suffix)]
                return base, sp
        return name, None

    def make_groups(rows):
        groups = []
        current = {}
        first_split = split_names[0]
        for row_index, row in enumerate(rows):
            if 'model' not in row: continue
            base, split = split_model_name(row['model'])
            if split is None: continue
            if split == first_split and current:
                groups.append(current)
                current = {}
            current.setdefault('base', base)
            current.setdefault('row_index', row_index)
            current[split] = row
        if current: groups.append(current)
        return groups

    cls_groups = make_groups(cls_rows)  # Groups classification rows by base model and dataset split.
    trd_groups = make_groups(trd_rows)  # Groups trading rows by base model and dataset split.

    n = min(len(cls_groups), len(trd_groups))

    xs = []
    ys = []
    labels = []
    model_indices = []
    marker_values = []
    color_values = []

    for i in range(n):
        cls_group = cls_groups[i]
        trd_group = trd_groups[i]

        if locate_split not in cls_group: continue
        if locate_split not in trd_group: continue
        if marker_split not in trd_group: continue

        cls_row = cls_group[locate_split]
        trd_row = trd_group[locate_split]
        marker_row = trd_group[marker_split]

        if x_metric not in cls_row: continue
        if y_metric not in trd_row: continue
        if marker_metric not in marker_row: continue
        if color_metric not in marker_row: continue

        x = cls_row[x_metric]
        y = trd_row[y_metric]
        marker_value = marker_row[marker_metric]
        color_value = marker_row[color_metric]

        if not isinstance(x, (int, float)): continue
        if not isinstance(y, (int, float)): continue
        if not isinstance(marker_value, (int, float)): continue
        if not isinstance(color_value, (int, float)): continue

        xs.append(x)
        ys.append(y)
        labels.append(cls_group.get('base', f'model_{i}'))
        model_indices.append(i)
        marker_values.append(marker_value)
        color_values.append(color_value)

    if not xs:
        print('No plottable values found')
        return

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    color_arr = np.array(color_values)

    neg_mask = color_arr < 0
    pos_mask = color_arr >= 0

    if debug:
        print("Number of classification groups:", len(cls_groups))
        print("Number of trading groups:", len(trd_groups))
        print("Number of plotted points:", len(xs))
        print("XS =", xs)
        print("YS =", ys)
        print("Model indices =", model_indices)
        print("Marker values =", marker_values)
        print("Color values =", color_values)
        print("Negative values =", color_arr[neg_mask])
        print("Positive values =", color_arr[pos_mask])

    plt.figure(figsize=figsize)

    sc_neg = None
    sc_pos = None

    if neg_mask.any():
        neg_norm = mcolors.Normalize(
            vmin=color_arr[neg_mask].min(),
            vmax=0
        )
        sc_neg = plt.scatter(
            xs_arr[neg_mask],
            ys_arr[neg_mask],
            s=marker_size,
            c=color_arr[neg_mask],
            cmap=neg_cmap,
            norm=neg_norm,
            edgecolors="black",
            linewidths=0.6,
            label="negative",
        )
        plt.colorbar(sc_neg, label=f"negative {marker_split} {color_metric}")

    if pos_mask.any():
        pos_norm = mcolors.Normalize(vmin=0, vmax=color_arr[pos_mask].max())

        sc_pos = plt.scatter(
            xs_arr[pos_mask],
            ys_arr[pos_mask],
            s=marker_size,
            c=color_arr[pos_mask],
            cmap=pos_cmap,
            norm=pos_norm,
            edgecolors="black",
            linewidths=0.6,
            label="positive",
        )
        plt.colorbar(sc_pos, label=f"positive {marker_split} {color_metric}")

    if annotate:
        for x, y, label, model_index, val in zip(
            xs,
            ys,
            labels,
            model_indices,
            marker_values,
        ):
            if show_model_name:
                if show_index: text = f"{model_index}: {label}\n{marker_split} {marker_metric}={val:.3f}"
                else: text = f"{label}\n{marker_split} {marker_metric}={val:.3f}"
            else:
                if show_index: text = f"{model_index}: {val:.3f}"
                else: text = f"{val:.3f}"

            plt.annotate(
                text,
                xy=(x, y),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
            )

    plt.xlabel(f"{locate_split} classification metric: {x_metric}")
    plt.ylabel(f"{locate_split} trading metric: {y_metric}")

    plt.title(
        f"{x_metric} vs {y_metric} using {locate_split}; "
        f"marker text = {marker_split} {marker_metric}"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
##################################################################################
def plot_cls_vs_trading(  # Plots classification performance against trading performance for aligned model/split groups.
    cls_rows,
    trd_rows,
    x_metric="acc",
    y_metric="Cum_Return",
    locate_split="VAL",
    marker_split="TST",
    marker_metric=None,
    color_metric=None,
    marker_size=120,
    neg_cmap="Reds_r",
    pos_cmap="Greens",
    split_names=("TRN", "VAL", "TST"),
    figsize=(9, 6),
    annotate=True,
    show_index=True,
    show_model_name=False,
    debug=False,
    SPEC_marker=None,
):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from rich.console import Console
    from rich.text import Text

    console = Console()
    msg0    = f"\nfrom plot_cls_vs_trading function in E_FILE.py:"
    console.print(Text(msg0, style=style3))

    if marker_metric is None: marker_metric = y_metric
    if color_metric  is None: color_metric  = marker_metric

    locate_split = locate_split.upper()
    marker_split = marker_split.upper()
    split_names  = tuple(sp.upper() for sp in split_names)

    def split_model_name(name):
        name = str(name)
        for sp in split_names:
            suffix = "_" + sp
            if name.endswith(suffix):
                base = name[:-len(suffix)]
                return base, sp
        return name, None

    def make_groups(rows):
        groups      = []
        current     = {}
        first_split = split_names[0]

        for row_index, row in enumerate(rows):
            if "model" not in row: continue
            base, split = split_model_name(row["model"])
            if split is None: continue
            if split == first_split and current:
                groups.append(current)
                current = {}
            current.setdefault("base", base)
            current.setdefault("row_index", row_index)
            current[split] = row
        if current: groups.append(current)
        return groups

    def make_SPEC_marker(SPEC_marker):
        if SPEC_marker is None: return {}
        marker_map = {"circle"    : "o",
                      "rectangle" : "s",
                      "square"    : "s",
                      "star"      : "*",
                      "diamond"   : "D",
                      "triangle"  : "^",
                      "cross"     : "X",
                      "plus"      : "P",}
        SPEC_final = {}
        for model_index, marker_info in SPEC_marker.items():
            spec_type = marker_info[0]
            spec_size = marker_info[1]
            SPEC_final[model_index] = {
                "marker" : marker_map.get(spec_type, spec_type),
                "size"   : spec_size,}
        return SPEC_final

    cls_groups = make_groups(cls_rows)  # Groups classification rows by base model and dataset split.
    trd_groups = make_groups(trd_rows)  # Groups trading rows by base model and dataset split.

    n = min(len(cls_groups), len(trd_groups))

    xs            = []
    ys            = []
    labels        = []
    model_indices = []
    marker_values = []
    color_values  = []

    for i in range(n):
        cls_group = cls_groups[i]
        trd_group = trd_groups[i]

        if locate_split not in cls_group: continue
        if locate_split not in trd_group: continue
        if marker_split not in trd_group: continue

        cls_row    = cls_group[locate_split]
        trd_row    = trd_group[locate_split]
        marker_row = trd_group[marker_split]

        if x_metric      not in cls_row:    continue
        if y_metric      not in trd_row:    continue
        if marker_metric not in marker_row: continue
        if color_metric  not in marker_row: continue

        x            = cls_row[x_metric]
        y            = trd_row[y_metric]
        marker_value = marker_row[marker_metric]
        color_value  = marker_row[color_metric]

        if not isinstance(x,            (int, float)): continue
        if not isinstance(y,            (int, float)): continue
        if not isinstance(marker_value, (int, float)): continue
        if not isinstance(color_value,  (int, float)): continue

        xs.append(x)
        ys.append(y)
        labels.append(cls_group.get("base", f"model_{i}"))
        model_indices.append(i)
        marker_values.append(marker_value)
        color_values.append(color_value)

    if not xs:
        print("No plottable values found")
        return

    xs_arr    = np.array(xs)
    ys_arr    = np.array(ys)
    color_arr = np.array(color_values)
    neg_mask  = color_arr <  0
    pos_mask  = color_arr >= 0

    SPEC_marker = make_SPEC_marker(SPEC_marker)

    if debug:
        print("Number of classification groups:", len(cls_groups))
        print("Number of trading groups:", len(trd_groups))
        print("Number of plotted points:", len(xs))
        print("XS =", xs)
        print("YS =", ys)
        print("Model indices =", model_indices)
        print("Marker values =", marker_values)
        print("Color values =", color_values)
        print("Negative values =", color_arr[neg_mask])
        print("Positive values =", color_arr[pos_mask])
        print("SPEC_marker =", SPEC_marker)

    plt.figure(figsize=figsize)

    sc_neg = None
    sc_pos = None

    if neg_mask.any():
        neg_norm = mcolors.Normalize(
            vmin=color_arr[neg_mask].min(),
            vmax=0,
        )

        sc_neg = plt.scatter(xs_arr[neg_mask], ys_arr[neg_mask],
            s=marker_size, c=color_arr[neg_mask],
            cmap=neg_cmap, norm=neg_norm,
            edgecolors="black", linewidths=0.6, label="negative",)

        plt.colorbar(sc_neg, label=f"negative {marker_split} {color_metric}")

    if pos_mask.any():
        pos_norm = mcolors.Normalize(
            vmin=0,
            vmax=color_arr[pos_mask].max(),
        )

        sc_pos = plt.scatter(xs_arr[pos_mask], ys_arr[pos_mask],
            s=marker_size, c=color_arr[pos_mask],
            cmap=pos_cmap, norm=pos_norm,
            edgecolors="black", linewidths=0.6, label="positive",)

        plt.colorbar(sc_pos, label=f"positive {marker_split} {color_metric}")

    if SPEC_marker:
        for point_index, model_index in enumerate(model_indices):
            if model_index not in SPEC_marker: continue

            spec_marker = SPEC_marker[model_index]["marker"]
            spec_size   = SPEC_marker[model_index]["size"]

            plt.scatter(
                xs_arr[point_index],
                ys_arr[point_index],
                s=spec_size,
                marker=spec_marker,
                facecolors="none",
                edgecolors="black",
                linewidths=2.0,
                zorder=5,
            )

    if annotate:
        for x, y, label, model_index, val in zip(xs, ys, labels, model_indices, marker_values,):
            if show_model_name:
                if show_index: text = f"{model_index}: {label}\n{marker_split} {marker_metric}={val:.3f}"
                else:          text = f"{label}\n{marker_split} {marker_metric}={val:.3f}"
            else:
                if show_index: text = f"{model_index}: {val:.3f}"
                else:          text = f"{val:.3f}"

            plt.annotate(text, xy=(x, y), xytext=(6, 6), textcoords="offset points", fontsize=9,)

    plt.xlabel(f"{locate_split} classification metric: {x_metric}")
    plt.ylabel(f"{locate_split} trading metric: {y_metric}")

    plt.title(f"{x_metric} vs {y_metric} using {locate_split}; "
              f"marker text = {marker_split} {marker_metric}")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
##################################################################################
def print_metrics_table(rows, transpose=False):  # Prints metric dictionaries as a readable aligned table.
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom print_metrics_table function in E_FILE.py:'
    console.print(Text(msg0,style=style3))
    
    if not rows:
        print("No rows")
        return

    cols = list(rows[0].keys())
    def fmt_value(value):
        if isinstance(value, float): return f"{value:.3f}"
        return str(value)

    if not transpose:
        widths = {
            col: max(len(col), max(len(fmt_value(row.get(col, ""))) for row in rows))
            for col in cols
        }
        header = "  ".join(
            f"{col:<{widths[col]}}" if col == "model"
            else f"{col:>{widths[col]}}"
            for col in cols
        )
        print(header)
        print("-" * len(header))
        for row in rows:
            line = "  ".join(
                f"{fmt_value(row.get(col, '')):<{widths[col]}}" if col == "model"
                else f"{fmt_value(row.get(col, '')):>{widths[col]}}"
                for col in cols
            )
            print(line)
    else:
        row_names = [
            str(row.get("model", f"row_{i}"))
            for i, row in enumerate(rows)
        ]

        name_width = max(len("metric"), max(len(col) for col in cols))
        value_widths = {
            name: max(
                len(name),
                max(len(fmt_value(row.get(col, ""))) for col in cols)
            )
            for name, row in zip(row_names, rows)
        }
        header = f"{'metric':<{name_width}}  " + "  ".join(
            f"{name:>{value_widths[name]}}"
            for name in row_names
        )
        print(header)
        print("-" * len(header))
        for col in cols:
            line = f"{col:<{name_width}}  " + "  ".join(
                f"{fmt_value(row.get(col, '')):>{value_widths[name]}}"
                for name, row in zip(row_names, rows)
            )
            print(line)
##################################################################################
def save_png(img, out_png_name, normalize_float=True):  # Saves a 1D or 2D numeric array as an image for visual inspection.
    import sys
    import numpy as np
    import matplotlib.pyplot as plt
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom save_png function in E_FILE.py:'
    console.print(Text(msg0,style=style3))
    
    img = np.asarray(img)
    DIM = img.ndim

    if DIM == 1:
        n = int(np.ceil(np.sqrt(img.shape[0])))
        padded = np.zeros(n * n, dtype=img.dtype)
        padded[:img.shape[0]] = img
        img = padded.reshape(n, n)

    elif DIM != 2:
        msg0 = '\nfrom save_png function:'
        msg1 = f'\t ValueError: img must be 1D or 2D, got ndim={DIM}'
        console.print(Text(msg0,style=style3))
        console.print(Text(msg1,style=style1))
        sys.exit()

    if img.dtype != np.uint8 and normalize_float:
        img = img.astype(np.float32, copy=False)
        imin = float(np.min(img))
        imax = float(np.max(img))
        if imax > imin:
            img = (img - imin) / (imax - imin)
        else:
            img = np.zeros_like(img, dtype=np.float32)

    plt.imsave(out_png_name, img, cmap='jet')
    return out_png_name
##################################################################################
def read1_h5(path,verbose=True):  # Loads a single feature tensor from the standard HDF5 dataset structure.
    import tables
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom read1_h5 function in E_FILE.py:'
    console.print(Text(msg0,style=style3))
    
    if verbose:
        msg1 = f'\t Reading existing file: {path}'
        console.print(Text(msg1,style=style2))
    with tables.open_file(path, mode='r') as h5file:
        ds = h5file.root.dataset.features
        arr = ds.read()  # Materializes the complete feature dataset into memory.
    if verbose:
        msg2 = f'\t Read shape: {arr.shape}, dtype: {arr.dtype} \n'
        console.print(Text(msg2,style=style2))
    return arr
##################################################################################
def read2_h5(path,verbose=True):  # Loads paired feature and label arrays from HDF5.
    import tables
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom read2_h5 function in E_FILE.py:'
    console.print(Text(msg0,style=style3))

    tables.parameters.MAX_BLOSC_THREADS = 14
    if verbose:
        msg1 = f'\t Reading...'
        console.print(Text(msg1,style=style2))

    h5file = tables.open_file(path, mode='r')
    try:
        ds_X = h5file.root.dataset.features
        ds_Y = h5file.root.dataset.labels
        X_ARR_np = ds_X.read()
        Y_ARR_np = ds_Y.read()
    finally: h5file.close()
    if verbose:
        msg2 = f'\t Finished reading. Shapes -> X: {X_ARR_np.shape}, Y: {Y_ARR_np.shape}'
        console.print(Text(msg2,style=style2))
    return X_ARR_np, Y_ARR_np
##################################################################################
def write1_h5(filepath, In_ARR, verbose=1, chunk_size=2048, force_dtype=None):  # Writes one array to compressed HDF5 in chunks to control memory usage.
    import time
    import tables
    import numpy as np
    from tqdm         import tqdm
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom write1_h5 function in E_FILE.py:'
    console.print(Text(msg0,style=style3))
    
#    In_ARR = np.round(In_ARR,5)
    if force_dtype is None: In_ARR = np.asarray(In_ARR)
    else:  In_ARR = np.asarray(In_ARR, dtype=force_dtype)
    n_samples = In_ARR.shape[0]

    if verbose:
        msg1 = f'\t Saving to: {filepath}'
        msg2 = f'\t Shape: In_ARR = {In_ARR.shape}'
        msg3 = f'\t Dtype: {In_ARR.dtype}'
        msg4 = f'\t Chunk size: {chunk_size}, Total samples: {n_samples}'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        console.print(Text(msg3,style=style2))
        console.print(Text(msg4,style=style2))
        start = time.time()

    filters = tables.Filters(complevel=5, complib='blosc:zstd')  # Uses Zstandard compression through Blosc for compact HDF5 storage.
    with tables.open_file(filepath, mode='w') as h5file:
        group = h5file.create_group('/', 'dataset')
        ds_X = h5file.create_carray(
            group, 'features',
            atom=tables.Atom.from_dtype(In_ARR.dtype),
            shape=In_ARR.shape,
            filters=filters
        )
        chunk_iter = range(0, n_samples, chunk_size)
        if verbose:
            total_chunks = (n_samples + chunk_size - 1) // chunk_size
            chunk_iter = tqdm(chunk_iter, total=total_chunks,
                              desc='Writing chunks', unit='chunk')

        for start_idx in chunk_iter:
            end_idx = min(start_idx + chunk_size, n_samples)
            ds_X[start_idx:end_idx] = In_ARR[start_idx:end_idx]  # Writes one chunk of samples at a time.

    if verbose:
        elapsed = time.time() - start
        msg5 = f'\t Finished writing {filepath}'
        msg6 = f'\t Elapsed time: {elapsed:.2f} seconds \n'
        console.print(Text(msg5,style=style2))
        console.print(Text(msg6,style=style2))
##################################################################################
def write2_h5(filepath, X_ARR, Y_ARR, verbose=1, chunk_size=2048):  # Writes aligned feature and label tensors to compressed HDF5.
    import time
    import tables
    import numpy as np
    from tqdm         import tqdm
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom write2_h5 function in E_FILE.py:'
    console.print(Text(msg0,style=style3))

    X_ARR     = np.round(X_ARR,5)
    n_samples = X_ARR.shape[0]
    if verbose:
        msg1 = f'\t Saving to: {filepath}'
        msg2 = f'\t Shape: X={X_ARR.shape}, Y={Y_ARR.shape}'
        msg3 = f'\t Chunk size: {chunk_size}, Total samples: {n_samples}'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        console.print(Text(msg3,style=style2))
        start = time.time()
        
    filters = tables.Filters(complevel=5, complib='blosc:zstd')  # Uses Zstandard compression through Blosc for compact HDF5 storage.
    with tables.open_file(filepath, mode='w') as h5file:
        group = h5file.create_group('/', 'dataset')
        ds_X = h5file.create_carray(
            group, 'features',
            atom=tables.Atom.from_dtype(X_ARR.dtype),
            shape=X_ARR.shape,
            filters=filters
        )
        ds_Y = h5file.create_carray(
            group, 'labels',
            atom=tables.Atom.from_dtype(Y_ARR.dtype),
            shape=Y_ARR.shape,
            filters=filters
        )
        chunk_iter = range(0, n_samples, chunk_size)
        if verbose:
            chunk_iter = tqdm(chunk_iter, total=(n_samples // chunk_size) + 1,
                              desc='Writing chunks', unit='chunk')
        for start_idx in chunk_iter:
            end_idx = min(start_idx + chunk_size, n_samples)
            ds_X[start_idx:end_idx] = X_ARR[start_idx:end_idx]
            ds_Y[start_idx:end_idx] = Y_ARR[start_idx:end_idx]

    if verbose:
        elapsed = time.time() - start
        msg4    = f'\t Finished writing {filepath}'
        msg5    = f'\t Elapsed time: {elapsed:.2f} seconds'
        console.print(Text(msg4,style=style2))
        console.print(Text(msg5,style=style2))
    
##################################################################################
def readX_csv(X_file, n_prev = 0, cols_to_use=[], normalize = False):  # Loads the engineered feature table and prepares the numeric model input matrix.
    import E_DATA_AUX
    import sys
    import numpy  as np
    import pandas as pd
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom readX_csv function in E_FILE:'
    console.print(Text(msg0,style=style3))
    
    if not Path(X_file).exists():
        msg1 = f'\t FileNotFoundError: Feature file not found: {X_file}'
        console.print(Text(msg1,style=style1))
        sys.exit()

    X_df = pd.read_csv(X_file, delimiter='\t')

    cols_to_drop = [c for c in ['T_STAMP', 'Open', 'High', 'Low', 'Close', 'Volume'] if c in X_df.columns]  # Removes metadata and raw OHLCV columns from the model feature matrix.
    if cols_to_drop:
        msg2 = f'\t Dropping columns from features: {cols_to_drop}'
        console.print(Text(msg2,style=style2))
        X_df = X_df.drop(columns=cols_to_drop, errors='ignore')

    if cols_to_use is not None and len(cols_to_use) > 0:
        X_df = X_df.iloc[:, cols_to_use]
    # Ensure all features are numeric and float32 for memory efficiency and model compatibility.
    X_df = X_df.apply(pd.to_numeric, errors='coerce')
    X_df = X_df.astype(np.float32)

    if X_df.isna().any().any():
        msg3 = f'\t Found NaNs in feature matrix; filling with column means.'
        console.print(Text(msg3,style=style2))
        X_df = X_df.fillna(X_df.mean())  # Imputes missing numeric feature values with per-column means.

    msg4 = f'\t Loaded {len(X_df)} samples with {X_df.shape[1]} features.'
    console.print(Text(msg4,style=style2))
    X_df = X_df.astype('float32').to_numpy()
    
    if normalize == True:
        X_df = E_DATA_AUX.roll_minmax_aux(X_df, WIN=512)
    if n_prev > 0:
        # ---- Extend X_DATA with previous rows (I, I-1, I-2). ----
        X = np.asarray(X_df)
        n_rows, n_feat = X.shape
        X_pad = np.vstack([np.repeat(X[[0]], n_prev, axis=0), X])  # shape: (n_rows + n_prev, n_feat)
        # Build concatenated lagged features: [X[i], X[i-1], X[i-2]].
        blocks = [X_pad[n_prev - k : n_prev - k + n_rows] for k in range(0, n_prev + 1)]
        X_EXT = np.hstack(blocks)  # shape: (n_rows, n_feat*(n_prev+1))
        X_DATA_EXT = X_EXT
        msg5 = f'\t X_DATA: {X.shape} -> X_DATA_EXT: {X_DATA_EXT.shape}'
        console.print(Text(msg5,style=style2))
        X_df = X_EXT
    
    return X_df
##################################################################################
def readY_csv(Y_file, verbose=True):  # Loads target labels and converts them to the binary 0/1 representation used by classifiers.
    import sys
    import numpy  as np
    import pandas as pd
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom readY_csv function in E_FILE:'
    console.print(Text(msg0,style=style3))
    
    if not Path(Y_file).exists():
        msg1 = f'\t FileNotFoundError: Label file not found: {Y_file}'
        console.print(Text(msg1,style=style1))
        sys.exit()
        
    df = pd.read_csv(Y_file, delimiter='\t',header=None)
#   df = pd.read_csv(Y_file, sep='\t', header=None)
#   df = np.loadtxt (Y_file, usecols=1)   # second column (0-based)
    if df.shape[1] < 2:
        msg2 = f'\t ValueError: Expected at least 2 columns in {Y_file} (id, label), got {df.shape[1]}'
        console.print(Text(msg2,style=style1))
        sys.exit()

    Y_DATA = df.iloc[:, 1].to_numpy()
    Y_DATA = Y_DATA.astype(np.int8)
#   Y_DATA = ((Y_DATA + 1) // 2).astype(int)  # -1 -> 0, 1 -> 1
    Y_DATA[Y_DATA == -1] = 0  # Maps the original short label (-1) to binary class 0.

    assert Y_DATA.ndim == 1
    assert set(np.unique(Y_DATA)) <= {0, 1}
    if verbose == True:
        msg3 = f'\t Y_DATA shape : {Y_DATA.shape}'
        msg4 = f'\t Unique labels: {set(Y_DATA)}'
        console.print(Text(msg3,style=style2))
        console.print(Text(msg4,style=style2))
        
    return Y_DATA
##################################################################################
