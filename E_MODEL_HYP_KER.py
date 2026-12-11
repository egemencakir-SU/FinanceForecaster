style1 = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2 = 'rgb(0,255,0) on rgb(0,0,255)'
style3 = 'underline bold rgb(255,255,0) on rgb(0,0,255)'

SUPPORTED_KERAS_MODES = {'DEEP', 'CNN'} # Only DEEP and CNN are allowed to run through this hyperparameter tuner.

##################################################################################
def json_safe_value(v): # Converts numpy values/lists/dicts into CSV/JSON-safe Python values.
    import numpy as np

    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, (list, tuple)): return [json_safe_value(x) for x in v]
    if isinstance(v, dict): return {k: json_safe_value(x) for k, x in v.items()}

    return v

##################################################################################
def json_safe_dict(d): # Applies json_safe_value to every field in a dictionary.
    return {k: json_safe_value(v) for k, v in d.items()}

##################################################################################
def write_rows_csv(filename, rows): # Rewrites the metrics CSV after each run using all collected rows.
    import csv
    from pathlib import Path

    filename = Path(filename)

    if not rows:
        return

    fieldnames = []

    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with filename.open('w', newline='', encoding='utf-8') as f: # Opens in write mode, so an existing metrics CSV is overwritten.
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: json_safe_value(row.get(k, '')) for k in fieldnames})

##################################################################################
def prepare_x_for_keras(X, MODE): # Converts X into the input shape expected by DEEP or CNN.
    import numpy as np

    X = np.asarray(X, dtype=np.float32) # Forces float32 input for TensorFlow training.
    MODE = str(MODE).upper()

    if MODE == 'DEEP': # DEEP expects sequence-like 3D input after this conversion.
        if X.ndim == 2:
            X = X[..., None]

        return X

    if MODE == 'CNN': # CNN supports both 1D and image-like 2D input.
        if X.ndim == 2:
            X = X[..., None]

        elif X.ndim == 3:
            # 2D image-like data: (N, H, W) -> (N, H, W, 1)
            # 1D CNN data already looks like: (N, D, 1)
            if X.shape[-1] > 1:
                X = X[..., None]

        return X

    raise ValueError(f'HYPER_KER only supports DEEP and CNN. Got MODE={MODE}')

##################################################################################
def get_input_shape(X): # Returns the Keras input shape without the batch dimension.
    if X.ndim in {3, 4}:
        return X.shape[1:]

    raise ValueError(f'Unsupported Keras input shape: {X.shape}')

##################################################################################
def build_deep_model(input_shape, NORM, par): # Builds one DEEP candidate model from the current structure parameters.
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model

    import E_MODEL_TF

    act = par.get('act', 'swish') # Reads the activation function for this run; defaults to swish.

    inp = tf.keras.Input(shape=input_shape, dtype='float32') # Creates the Keras input layer for the DEEP model.
    x = E_MODEL_TF.combed(inp, com='flatten') # Flattens the prepared input before dense layers.

    dense_units = par.get('dense_units', [288, 256, 224, 192, 160, 128, 96, 64]) # Dense layer sizes come from the current DEEP structure.
    dense_drops = par.get('dense_drops', [0.05] * len(dense_units)) # Dropout values come from the current DEEP structure.

    for i, units in enumerate(dense_units): # Adds each hidden dense block defined by dense_units.
        drop = dense_drops[i] if i < len(dense_drops) else None

        x = E_MODEL_TF.dense_block(
            x,
            int(units),
            name=f'D{i+1:02d}',
            act=act,
            norm=NORM,
            drop=drop
        )

    x = E_MODEL_TF.dense_block(
        x,
        int(par.get('head_units', 32)),
        name='O1',
        act=act,
        norm=None,
        drop=None
    )

    x = E_MODEL_TF.dense_block(
        x,
        1,
        name='out',
        act='sig',
        norm=None,
        drop=None
    )

    model = Model(inputs=inp, outputs=x, name='HYPER_DEEP') # Final DEEP candidate model returned to the hyperparameter loop.
    gc.collect()
    return model

##################################################################################
def build_cnn_model(input_shape, NORM, par): # Builds one CNN candidate model from the current structure parameters.
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model

    import E_MODEL_TF

    act = par.get('act', 'swish') # Reads the activation function for this run; defaults to swish.

    dim = 2 if len(input_shape) == 3 else 1 # Chooses 2D convolution when the input has image-like dimensions.

    if dim == 1:
        nDIM2 = int(input_shape[0])
        nDIM4 = int(input_shape[1])
        inp = tf.keras.Input(shape=(nDIM2, nDIM4), dtype='float32')
    else:
        nDIM2 = int(input_shape[0])
        nDIM3 = int(input_shape[1])
        nDIM4 = int(input_shape[2])
        inp = tf.keras.Input(shape=(nDIM2, nDIM3, nDIM4), dtype='float32')

    K = int(par.get('cnn_K', 4)) # CNN width multiplier from the current CNN structure.

    LARGE = (3, 7) if dim == 2 else 7
    SMALL = (3, 3) if dim == 2 else 3
    P1    = (1, 2) if dim == 2 else 2
    P2    = (2, 2) if dim == 2 else 2

    filters = [8*K, 16*K, 16*K, 16*K, 16*K] # Filter counts are derived from cnn_K.
    drops   = par.get('cnn_drops', [0.10, 0.10, 0.10, 0.10, 0.10]) # CNN dropout values come from the current CNN structure.

    while len(drops) < 5: # Pads dropout list to match the five convolution blocks.
        drops.append(0.10)

    x = E_MODEL_TF.conv_block( # First convolution block.
        inp,
        int(filters[0]),
        name='C1',
        act=act,
        norm=NORM,
        drop=float(drops[0]),
        pool=P1,
        kernel_size=LARGE,
        dil=1,
        dim=dim,
        strides=1
    )

    x = E_MODEL_TF.conv_block( # Second convolution block.
        x,
        int(filters[1]),
        name='C2',
        act=act,
        norm=NORM,
        drop=float(drops[1]),
        pool=P2,
        kernel_size=LARGE,
        dil=1,
        dim=dim,
        strides=1
    )

    x = E_MODEL_TF.conv_block( # Third convolution block.
        x,
        int(filters[2]),
        name='C3',
        act=act,
        norm=NORM,
        drop=float(drops[2]),
        pool=P2,
        kernel_size=SMALL,
        dil=1,
        dim=dim,
        strides=1
    )

    x = E_MODEL_TF.conv_block( # Fourth convolution block with dilation.
        x,
        int(filters[3]),
        name='C4',
        act=act,
        norm=NORM,
        drop=float(drops[3]),
        pool=None,
        kernel_size=SMALL,
        dil=2,
        dim=dim,
        strides=1
    )

    x = E_MODEL_TF.conv_block( # Fifth convolution block with stronger dilation.
        x,
        int(filters[4]),
        name='C5',
        act=act,
        norm=NORM,
        drop=float(drops[4]),
        pool=None,
        kernel_size=SMALL,
        dil=4,
        dim=dim,
        strides=1
    )

    if dim == 1: # Pools according to 1D or 2D CNN shape.
        x = E_MODEL_TF.combed(x, com='pool1D')
    else:
        x = E_MODEL_TF.combed(x, com='pool2D')

    x = E_MODEL_TF.dense_block( # Final dense head before sigmoid output.
        x,
        int(par.get('head_units', 32)),
        name='O1',
        act=act,
        norm=None,
        drop=None
    )

    x = E_MODEL_TF.dense_block(
        x,
        1,
        name='out',
        act='sig',
        norm=None,
        drop=None
    )

    model = Model(inputs=inp, outputs=x, name='HYPER_CNN') # Final CNN candidate model returned to the hyperparameter loop.
    gc.collect()
    return model

##################################################################################
def build_hyper_model(MODE, input_shape, NORM, par): # Routes model construction to the correct builder based on MODE.
    MODE = str(MODE).upper()

    if MODE == 'DEEP':
        return build_deep_model(input_shape, NORM, par)

    if MODE == 'CNN':
        return build_cnn_model(input_shape, NORM, par)

    raise ValueError(f'HYPER_KER only supports DEEP and CNN. Got MODE={MODE}')

##################################################################################
def optimizer_name_from_idx(idx): # Converts optimizer index into a readable optimizer name for CSV output.
    names = {
        0  : 'Adadelta',
        1  : 'Adafactor',
        2  : 'Adagrad',
        3  : 'Adam',
        4  : 'AdamW',
        5  : 'Adamax',
        6  : 'Ftrl',
        7  : 'Lion',
        8  : 'Nadam',
        9  : 'RMSprop',
        10 : 'SGD',
    }

    return names.get(int(idx), f'UNKNOWN_{idx}')
##################################################################################
def score_from_metric(MT, preferred='scr'): # Extracts the metric used to compare runs and choose the best model.
    for key in [preferred, 'scr', 'mcc', 'bal', 'auc', 'f1', 'acc']: # Falls back to other metrics if the preferred metric is missing.
        if key in MT:
            try:
                return float(MT[key])
            except Exception:
                pass

    return -999.0

##################################################################################
def HYPER_KER(
    X_DATA,
    Y_DATA,
    trn_idx,
    val_idx,
    MODEL_NAME=None,
    W_DATA=None,
    R_DATA=None,
    mem_threshold_gb=34.0,
    verbose=True,
    select_metric='scr'  # Metric used to decide which run is the best.
):
    import gc
    import json
    import numpy as np
    import tensorflow as tf
    from pathlib import Path
    from rich.console import Console
    from rich.text import Text

    import E_LOSS
    import E_PERF
    import E_MODEL_AUX
    import E_MODEL_TF
    import E_MODEL_HYP_KER_PAR

    console = Console()

    if MODEL_NAME is None:
        raise ValueError('MODEL_NAME cannot be None in HYPER_KER')

    base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME) # Splits MODEL_NAME into MODE, USE, TIP, NORM, and extension.
    MODE = str(MODE).upper()

    msg0 = f'\nfrom HYPER_KER_{MODE} in E_MODEL_HYP_KER.py function:'
    console.print(Text(msg0, style=style3))

    if MODE not in SUPPORTED_KERAS_MODES: # Rejects every mode except DEEP and CNN.
        msg = f'\t HYPER_KER only supports DEEP and CNN. Got MODE={MODE}'
        console.print(Text(msg, style=style1))
        return None

    param_grid = E_MODEL_HYP_KER_PAR.get_param_grid(MODE) # Loads all structure-loss combinations for the selected MODE.

    if not param_grid:
        raise ValueError(f'No HYPER_KER parameter grid found for MODE={MODE}')

    write_path = Path('../HYPER_KER') # Creates the HYPER_KER output folder if it does not exist.
    write_path.mkdir(parents=True, exist_ok=True)

    conf_name = f'_U{int(USE)}_TIP{int(TIP)}_{NORM}' # Builds the shared name suffix such as _U1_TIP0_layer.

    MODEL_OUT   = write_path / f'{MODE}{conf_name}{ext}' # Best model path; overwritten when a better run is found.
    METRIC_OUT  = write_path / f'{MODE}{conf_name}_metrics.csv' # Metrics CSV path; rewritten after every run.
    PARAM_OUT   = write_path / f'{MODE}{conf_name}_params.txt' # Best parameter file path.
    TMP_WEIGHTS = write_path / f'{MODE}{conf_name}_TMP.weights.h5' # Temporary best-val-loss weights for the current run.

    X_DATA = prepare_x_for_keras(X_DATA, MODE) # Reshapes input data for the selected Keras model type.
    Y_DATA = np.asarray(Y_DATA, dtype=np.float32).reshape(-1) # Converts labels into a flat float32 vector.

    trn_idx = np.asarray(trn_idx, dtype=int) # Ensures train indices are integer numpy arrays.
    val_idx = np.asarray(val_idx, dtype=int) # Ensures validation indices are integer numpy arrays.

    Xtrn = X_DATA[trn_idx] # Selects training features.
    Ytrn = Y_DATA[trn_idx] # Selects training labels.
    Xval = X_DATA[val_idx] # Selects validation features.
    Yval = Y_DATA[val_idx] # Selects validation labels.

    input_shape = get_input_shape(X_DATA) # Stores the final Keras input shape used to build every run.

    nTRN = len(trn_idx)

    best_score = -999.0 # Tracks the best validation score across all runs.
    best_param = None # Stores the full row of the best run.
    rows = [] # Stores all run results before writing them to CSV.

    console.print(Text(f'\t Output model : {MODEL_OUT}', style=style2))
    console.print(Text(f'\t Metrics file : {METRIC_OUT}', style=style2))
    console.print(Text(f'\t Params file  : {PARAM_OUT}', style=style2))
    console.print(Text(f'\t MODE         : {MODE}', style=style2))
    console.print(Text(f'\t Runs         : {len(param_grid)}', style=style2))
    console.print(Text(f'\t Input shape  : {input_shape}', style=style2))

    for run_id, par in enumerate(param_grid): # Main hyperparameter loop over every structure-loss combination.
        tf.keras.backend.clear_session() # Clears previous TensorFlow graph state before building a new model.
        gc.collect()

        row = { # Starts the CSV row for this run.
            'run'  : run_id,
            'mode' : MODE,
            'use'  : int(USE),
            'tip'  : int(TIP),
            'norm' : str(NORM),
        }

        row.update(json_safe_dict(par)) # Adds structure, loss, epoch, batch, activation, and optimizer settings to the row.
        row['optimizer'] = optimizer_name_from_idx(par.get('optimizer_idx', 4))  # Writes optimizer name instead of raw optimizer index.
        row.pop('optimizer_idx', None) # Removes optimizer_idx from CSV because optimizer name is clearer.

        exp_name = par.get('exp_name', 'no_exp_name') # Human-readable run name such as DEEP_base__BCE.
        msg = f'\n\t {MODE} HYPER_KER run {run_id + 1}/{len(param_grid)} | {exp_name}'
        console.print(Text(msg, style=style3))

        try: # Keeps a failed run from stopping the entire hyperparameter search.
            epochs        = int(par.get('epochs', 20)) # Epoch count for this run.
            nBATCH        = int(par.get('nBATCH', 512)) # Batch size for this run.
            SHUFFLE       = bool(par.get('SHUFFLE', True)) # Shuffle setting for model.fit.
            optimizer_idx = int(par.get('optimizer_idx', 4)) # Numeric optimizer selector passed into E_MODEL_TF.OPT_TYPE.
            loss_name     = par['loss_name'] # Loss name passed into E_LOSS.get_keras_loss.

            trn_step = max(1, nTRN // nBATCH) # Used by the optimizer schedule to estimate steps per epoch.

            if TMP_WEIGHTS.exists(): # Removes old temporary weights before starting this run.
                TMP_WEIGHTS.unlink()

            model = build_hyper_model(MODE, input_shape, NORM, par) # Builds the candidate DEEP or CNN model for this run.

            loss_fn = E_LOSS.get_keras_loss(loss_name, y_train=Ytrn) # Gets the actual TensorFlow/Keras loss function from E_LOSS.py.

            model.compile( # Compiles the candidate model with optimizer, metric, and selected loss.
                run_eagerly=False,
                steps_per_execution=1,
                optimizer=E_MODEL_TF.OPT_TYPE( # Builds the optimizer from optimizer_idx.
                    idx=optimizer_idx,
                    steps_per_epoch=trn_step
                ),
                metrics=[tf.keras.metrics.BinaryAccuracy(name='acc')], # Tracks binary accuracy during training.
                loss=loss_fn # Uses the selected loss function for training.
            )

            callbacks = [ # Defines callbacks used during this run.
                tf.keras.callbacks.EarlyStopping( # Stops training when validation loss stops improving.
                    monitor='val_loss',
                    mode='min',
                    patience=30,
                    restore_best_weights=True,
                    verbose=1 if verbose else 0
                ),

                tf.keras.callbacks.ModelCheckpoint( # Saves the best validation-loss weights for this run only.
                    filepath=str(TMP_WEIGHTS),
                    monitor='val_loss',
                    mode='min',
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=1 if verbose else 0
                ),
            ]

            history = model.fit( # Trains this candidate on train data and evaluates on validation data.
                Xtrn,
                Ytrn,
                validation_data=(Xval, Yval), # Validation data used for early stopping and model comparison.
                epochs=epochs,
                batch_size=nBATCH,
                shuffle=SHUFFLE,
                callbacks=callbacks,
                verbose=1 if verbose else 0
            )

            if TMP_WEIGHTS.exists(): # Restores the best validation-loss weights from this run.
                model.load_weights(TMP_WEIGHTS)

            probs = model.predict(Xval, batch_size=nBATCH, verbose=0) # Generates validation probabilities for this run.

            if probs.ndim == 2:
                probs = probs[:, 0]

            probs = np.clip(probs, 0.0, 1.0) # Keeps probabilities inside a valid range.
            preds = (probs >= 0.5).astype(np.int8) # Converts probabilities into binary predictions using 0.5 threshold.

            MT = E_PERF.print_metric( # Calculates validation metrics for this run.
                name=f'{MODE}{conf_name} {exp_name} VAL', # Marks the metric row as validation because Xval/Yval are used.
                y_true=Yval,
                y_pred=preds,
                y_prob=probs,
                verbose=1 if verbose else 0
            )

            run_score = score_from_metric(MT, preferred=select_metric) # Converts the selected metric, usually scr, into the run's comparison score.

            for key, val in MT.items(): # Copies all computed validation metrics into the CSV row.
                row[key] = json_safe_value(val)

            if history is not None and hasattr(history, 'history'): # Adds final and best train/validation loss values from Keras history.
                hist = history.history

                if 'loss' in hist and hist['loss']:
                    row['last_loss'] = float(hist['loss'][-1])
                    row['best_loss'] = float(np.min(hist['loss']))

                if 'val_loss' in hist and hist['val_loss']:
                    row['last_val_loss'] = float(hist['val_loss'][-1])
                    row['best_val_loss'] = float(np.min(hist['val_loss']))

            if run_score > best_score: # Checks whether this run is the best so far.
                best_score = run_score # Updates the best score.
                best_param = json_safe_dict(row) # Stores the best run parameters and metrics.

                model.save(MODEL_OUT, include_optimizer=False) # Saves the current best model to the final .keras path.

                console.print(Text(f'\t New best model saved: {MODEL_OUT}', style=style2))
                console.print(Text(f'\t New best score: {best_score:.6f}', style=style2))

            del model # Deletes the model object after the run.
            tf.keras.backend.clear_session() # Clears TensorFlow state after the run.
            gc.collect()

        except Exception as exc: # Records failed runs without stopping the remaining combinations.
            row['status'] = 'failed'
            row['error'] = str(exc) # Stores the error message in the CSV row.

            console.print(Text(f'\t FAILED: {exc}', style=style1))

            tf.keras.backend.clear_session()
            gc.collect()

        rows.append(json_safe_dict(row)) # Adds this run's row to the full metrics table.
        write_rows_csv(METRIC_OUT, rows) # Rewrites the metrics CSV with all completed rows so far.

    if best_param is not None: # After all runs, checks whether at least one run succeeded.
        with PARAM_OUT.open('w', encoding='utf-8') as f: # Opens the final best-parameter file for overwriting.
            json.dump(best_param, f, indent=4) # Writes the best run's parameters and metrics to params.txt.

        console.print(Text(f'\n\t Best params written: {PARAM_OUT}', style=style2))
        console.print(Text(f'\t Best model written : {MODEL_OUT}', style=style2))
        console.print(Text(f'\t Best score         : {best_score:.6f}', style=style2))

    else:
        console.print(Text('\n\t No successful HYPER_KER run.', style=style1))

    if TMP_WEIGHTS.exists(): # Cleans up the temporary weights file after the full search.
        TMP_WEIGHTS.unlink()

    return best_param # Returns the best run information to the caller.
##################################################################################
