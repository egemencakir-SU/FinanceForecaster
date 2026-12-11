style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def parse_model_name(MODEL_NAME):  # Parses architecture, input type, preprocessing, subtype, and extension from a model filename.
    import re
    import sys
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom parse_model_name in E_MODEL_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    valid_norm = [None, 'batch', 'layer', 'instance', 'group', 'rms']
    valid_mode = ['XGB','CAT','LGB','RFT','ADA','DTR','cDTR','LVQ','RBF','DEEP','GRU','LSTM','TCN','TRANS','CNN','RES']
    valid_ext  = ['.json', '.cbm', '.lgb', '.rft', '.ada', '.dtr', '.cdtr', '.LVQ', '.rbf','.keras','.dummy']

    if isinstance(MODEL_NAME, Path): MODEL_NAME = str(MODEL_NAME)

    if not isinstance(MODEL_NAME, str) or not MODEL_NAME.strip():
        msg = f'\t MODEL_NAME must be a non-empty string or Path object'
        console.print(Text(msg,style=style1))
        sys.exit()

    model_path = Path(MODEL_NAME.strip())
    base_path  = model_path.parent if str(model_path.parent) != '.' else Path('')
    fname      = model_path.name

    pattern = (
        r'^'
        r'([A-Za-z0-9]+)'                         # MODE
        r'_U(\d+)'                                # USE
        r'_TIP(\d+)'                              # TIP
        r'_(None|batch|layer|instance|group|rms)' # NORM
        r'(?:_([A-Za-z0-9]+))?'                   # optional subtype: grlvq, gmlvq, ...
        r'(\.json|\.cbm|\.lgb|\.rft|\.ada|\.dtr|\.cdtr|\.LVQ|\.rbf|\.keras|\.dummy)' # ext
        r'$'
    )
    m = re.match(pattern, fname)  # Validates the filename against the canonical model-naming convention.

    if m is None:
        msg1 = f'\t MODEL_NAME format error. Expected; '
        msg2 = f'\t [<base_path>/]<MODE>_U<USE>_TIP<TIP>_<NORM>[_<SUBTYPE>]<ext>'
        msg3 = f'\t got: {MODEL_NAME}'
        console.print(Text(msg1, style=style1))
        console.print(Text(msg2, style=style1))
        console.print(Text(msg3, style=style1))
        sys.exit()


    MODE, USE_str, TIP_str, NORM_str, SUBTYPE, ext = m.groups()  # Extracts all encoded model configuration fields from the regex match.

    if MODE not in valid_mode:
        msg = f'\t Invalid MODE in MODEL_NAME: {MODE}. Valid values: {valid_mode}'
        console.print(Text(msg,style=style1))
        sys.exit()

    NORM = None if NORM_str == 'None' else NORM_str

    if NORM not in valid_norm:
        msg = f'\t Invalid NORM in MODEL_NAME: {NORM}. Valid values: {valid_norm}'
        console.print(Text(msg,style=style1))
        sys.exit()

    if ext not in valid_ext:
        msg = f'\t Invalid extension in MODEL_NAME: {ext}. Valid values: {valid_ext}'
        console.print(Text(msg,style=style1))
        sys.exit()

    try:
        USE   = int(USE_str)
        TIP   = int(TIP_str)
    except ValueError:
        msg = f'\t Integer conversion error in MODEL_NAME: {MODEL_NAME}'
        console.print(Text(msg,style=style1))
        sys.exit()

    return base_path, MODE, USE, TIP, NORM, SUBTYPE, ext  # Returns the decoded model configuration to downstream routing functions.
##################################################################################
def INFO_MODEL(history, epochs, fname='training_history.png'):
    import matplotlib.pyplot as plt
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom INFO_MODEL function in E_MODEL_AUX.py:'
    console.print(Text(msg0, style=style3))

    H = {k: list(v) for k, v in history.history.items()}  # Copies Keras history arrays so plotting adjustments do not alter the original object.

    keys = ['acc', 'val_acc', 'loss', 'val_loss', 'bce', 'val_bce', 'cus', 'val_cus']
    for k in keys:
        a = H.get(k)
        if a is not None and len(a) > 3:
            a[:3] = [a[3]] * 3

    acc      = H.get('acc')
    val_acc  = H.get('val_acc')
    loss     = H.get('loss')
    val_loss = H.get('val_loss')
    bce      = H.get('bce')
    val_bce  = H.get('val_bce')
    cus      = H.get('cus')
    val_cus  = H.get('val_cus')

    fig = plt.figure(figsize=(12, 8))  # Creates the four-panel training-history figure.

    if acc is not None:
        ax = fig.add_subplot(2, 2, 1)
        ax.plot(acc, label='Train acc')
        if val_acc is not None: ax.plot(val_acc, label='Val acc')
        ax.legend()
        ax.set_title('Accuracy')
#       plt.grid(axis='y', linestyle='--', alpha=0.4)
#       plt.grid(True, which='both', linestyle='--', alpha=0.4)
        ax.minorticks_on()
        ax.grid(which='major', linestyle='-', linewidth=0.6, alpha=0.5)
        ax.grid(which='minor', linestyle=':', linewidth=0.4, alpha=0.3)

    if loss is not None:
        ax = fig.add_subplot(2, 2, 2)
        ax.plot(loss, label='Train loss')
        if val_loss is not None: ax.plot(val_loss, label='Val loss')
        ax.legend()
        ax.set_title('Total loss')
#       plt.grid(axis='y', linestyle='--', alpha=0.4)
#       plt.grid(True, which='both', linestyle='--', alpha=0.4)
        ax.minorticks_on()
        ax.grid(which='major', linestyle='-', linewidth=0.6, alpha=0.5)
        ax.grid(which='minor', linestyle=':', linewidth=0.4, alpha=0.3)

    if bce is not None:
        ax = fig.add_subplot(2, 2, 3)
        ax.plot(bce, label='Train BCE')
        if val_bce is not None: ax.plot(val_bce, label='Val BCE')
        ax.legend()
        ax.set_title('Classification loss')
#       plt.grid(axis='y', linestyle='--', alpha=0.4)
#       plt.grid(True, which='both', linestyle='--', alpha=0.4)
        ax.minorticks_on()
        ax.grid(which='major', linestyle='-', linewidth=0.6, alpha=0.5)
        ax.grid(which='minor', linestyle=':', linewidth=0.4, alpha=0.3)

    if cus is not None:
        ax = fig.add_subplot(2, 2, 4)
        ax.plot(cus, label='Train CUS loss')
        if val_cus is not None: ax.plot(val_cus, label='Val CUS')
        ax.legend()
        ax.set_title('Custom loss')
#       plt.grid(axis='y', linestyle='--', alpha=0.4)
#       plt.grid(True, which='both', linestyle='--', alpha=0.4)
        ax.minorticks_on()
        ax.grid(which='major', linestyle='-', linewidth=0.6, alpha=0.5)
        ax.grid(which='minor', linestyle=':', linewidth=0.4, alpha=0.3)

    fig.tight_layout()
#   fig.savefig(fname, dpi=150, bbox_inches='tight')
#   plt.close(fig)
    fig.show()
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
'''
def INFO_MODEL(history, epochs):
    import matplotlib.pyplot as plt
    from rich.console import Console
    from rich.text import Text
    console = Console()
    msg0    = '\nfrom INFO_MODEL function:'
    console.print(Text(msg0,style=style3))
    
    H = history.history

    acc      = H.get('acc' , None); val_acc  = H.get('val_acc' , None)
    loss     = H.get('loss', None); val_loss = H.get('val_loss', None)
    bce      = H.get('bce' , None); val_bce  = H.get('val_bce', None)
    cus      = H.get('cus' , None); val_cus  = H.get('val_cus', None)

    keys = ['acc','val_acc','loss','val_loss','bce','val_bce','cus','val_cus']
    for k in keys:
        a = history.history.get(k)
        if a is not None and len(a) > 5: a[:5] = [a[5]] * 5   # first 5 = 6th value

    fig = plt.figure(figsize=(12, 8))
.... AYNISI
'''
##################################################################################
def extract_all_features(MODEL,X, batch_size=192, layer_name = 'Flat',verbose=1):
    import tensorflow as tf
    import numpy      as np
    from tqdm import tqdm
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom extract_all_features in E_MODEL_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    sub_model = tf.keras.Model(inputs=MODEL.input,outputs=MODEL.get_layer(layer_name).output)  # Builds a temporary model whose output is the selected intermediate layer.
    n_samples = X.shape[0]
    features = []
    for i in tqdm(range(0, n_samples, batch_size), desc = 'Extracting features', unit = 'batch', disable=(not verbose)):
        batch = X[i:i+batch_size]
        batch_tensor = tf.convert_to_tensor(batch)
        batch_output = sub_model(batch_tensor, training=False)  # Disables training-time layers such as dropout and stochastic noise.
        features.append(batch_output.numpy())  # Explicitly transfers extracted features from the accelerator to CPU memory.
    return np.concatenate(features, axis=0)  # Restores extracted batches to the original sample order.
##################################################################################
def EXTRACT_INTERMEDIATE(MODEL_BASE,Fname,X_DATA,layer_name = 'Flat',verbose=1):
    import E_FILE
    import os
    import gc
    import tensorflow as tf
    from tensorflow.keras.models import model_from_json
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom EXTRACT_INTERMEDIATE in E_MODEL_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    if(verbose):
        console = Console()
        style1  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
        console.print(f'{MODEL_BASE} -> {Fname}',style=style1)
    
    base_path = os.path.dirname(os.path.abspath(MODEL_BASE))
    name, ext = os.path.splitext(os.path.basename(MODEL_BASE))
    
    model         = tf.keras.models.load_model(Fname,compile=False)
    model_json    = model.to_json()  # Serializes the architecture independently of the original loaded model object.
    model_weights = model.get_weights()  # Copies learned parameters before recreating a clean model instance.
    del model
    new_model = model_from_json(model_json)  # Reconstructs the architecture without retaining the original runtime state.
    new_model.set_weights (model_weights)
    new_model.save_weights(base_path +'/clean_model.weights.h5')
    new_model.save        (base_path +'/clean_model.keras')
    with open(base_path +'/clean_model.json', 'w') as f: f.write(model_json)
    with open(base_path +'/clean_model.json', 'r') as f: CNN_model = model_from_json(f.read())
    CNN_model.load_weights(base_path +'/clean_model.weights.h5')
    #CNN_model  = tf.keras.models.load_model(MODEL_PATH,compile=False)
    if(verbose): CNN_model.summary()
#   for i, layer in enumerate(CNN_model.layers):
#       msg = f'{i}: {layer.name} \t- {layer.output.shape}'
#       console.print(Text(msg,style=style2))

    all_features = extract_all_features(CNN_model,X_DATA, batch_size=256,layer_name=layer_name)  # Extracts the selected layer activations from all input samples.
    E_FILE.write1_h5(Fname, all_features)  # Caches the intermediate feature tensor for later model input reuse.
    
    tf.keras.backend.clear_session()
    del X_DATA,all_features
    gc.collect()
##################################################################################
