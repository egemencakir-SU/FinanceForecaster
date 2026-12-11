style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'

import numpy as np
import tensorflow as tf
##################################################################################
class RBFLayer(tf.keras.layers.Layer):  # Implements a trainable Gaussian radial-basis feature layer.
    def __init__(self, num_centers, init_beta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_centers = int(num_centers)
        self.init_beta = float(init_beta)
        self._centers_np = None  # Optional initial prototype centers are supplied later through set_centers().

    def set_centers(self, centers_np):  # Provides optional data-driven initial RBF centers before layer construction.
        if centers_np is None: self._centers_np = None
        else: self._centers_np = np.asarray(centers_np, dtype=np.float32)

    def build(self, input_shape):
        feat_dim = int(input_shape[-1])

        if self._centers_np is None: centers_init = tf.keras.initializers.RandomNormal(stddev=0.05)
        else: centers_init = tf.keras.initializers.Constant(self._centers_np)

        self.centers = self.add_weight( name='centers',
            shape=(self.num_centers, feat_dim), initializer=centers_init, trainable=True,)

        beta_u0 = np.log(np.exp(self.init_beta) - 1.0)
        self._beta_u = self.add_weight(  # Stores unconstrained width parameters that are transformed to positive beta values.
            name='beta_unconstrained',
            shape=(self.num_centers,),
            initializer=tf.keras.initializers.Constant(beta_u0),
            trainable=True,
        )

    @property
    def betas(self):
        return tf.nn.softplus(self._beta_u) + 1e-8  # Uses softplus so every RBF width parameter remains strictly positive.

    def call(self, x): # x: [B, F]
        x2 = tf.reduce_sum(tf.square(x), axis=1, keepdims=True)           # [B, 1]
        c2 = tf.reduce_sum(tf.square(self.centers), axis=1)[None, :]      # [1, M]
        xc = tf.linalg.matmul(x, self.centers, transpose_b=True)          # [B, M]
        d2 = x2 - 2.0 * xc + c2                                           # [B, M]
        # Scale squared distances by feature count to reduce exponential underflow in high dimensions.
        feat_dim = tf.cast(tf.shape(x)[1], x.dtype)
        d2 = d2 / (feat_dim + 1e-8)
        return tf.exp(-d2 * self.betas[None, :])  # Converts scaled distances into Gaussian radial-basis activations.

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'num_centers': self.num_centers, 'init_beta': self.init_beta,})
        return cfg
##################################################################################
def _kmeans_centers(X_train, M, clip=10.0):  # Attempts MiniBatchKMeans initialization for RBF centers with safe fallbacks.
    import sys
    import warnings
    import numpy as np
    try:
        from sklearn.cluster import MiniBatchKMeans

        Xk = np.asarray(X_train, dtype=np.float64)

        # Validate that KMeans receives only finite standardized features.
        if not np.isfinite(Xk).all():
            bad = np.where(~np.isfinite(Xk))
            sys.exit('ValueError: ' + f'KMeans input non-finite at {bad[0][0]}, {bad[1][0]}')

        # Optionally clip extreme standardized values before KMeans initialization.
        if clip is not None: np.clip(Xk, -clip, clip, out=Xk)

        km = MiniBatchKMeans(n_clusters=int(M), random_state=42, batch_size=4096,
            n_init='auto', init='k-means++', max_iter=100)

        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            km.fit(Xk)  # Fits center locations only on training data.

        return km.cluster_centers_.astype(np.float32, copy=False)

    except RuntimeWarning as e:
        print('KMeans warning -> fallback to random centers:', e)
        return None
    except Exception: return None
##################################################################################
def _fit_standardizer(X_train):  # Fits feature-wise mean and standard deviation using training data only.
    mu = X_train.mean(axis=0, keepdims=True).astype(np.float32, copy=False)
    sd = X_train.std(axis=0, keepdims=True).astype(np.float32, copy=False) + 1e-8
    return mu, sd
##################################################################################
def _apply_standardizer(X, mu, sd): return (X - mu) / sd  # Applies the previously fitted training standardization to new samples.
##################################################################################
def _to_binary01(y_pm1):
    # Convert {-1,+1} class labels to the {0,1} format expected by binary Keras losses.
    y_pm1 = np.asarray(y_pm1).astype(np.int32, copy=False)
    return ((y_pm1 + 1) // 2).astype(np.int32, copy=False)
##################################################################################
def _build_rbf_model(num_features, num_centers=256, init_centers=None, l2=1e-6):  # Builds the RBF network with a Gaussian feature layer and sigmoid output head.
    inp = tf.keras.Input(shape=(num_features,), name='x')

    rbf_layer = RBFLayer(num_centers=num_centers, init_beta=1.0, name='rbf')
    rbf_layer.set_centers(init_centers)

    rbf   = rbf_layer(inp)
    logit = tf.keras.layers.Dense(1, kernel_regularizer=tf.keras.regularizers.l2(l2), name='logit')(rbf)
    out   = tf.keras.layers.Activation('sigmoid', name='p_long')(logit)
    return tf.keras.Model(inputs=inp, outputs=out, name='rbf_net')
##################################################################################
def RBF_MODEL(MODEL_NAME, X_FLT, Y_FLT, trn_idx, val_idx,  # Trains the RBF classifier using training-only standardization and validation monitoring.
              num_centers=256,
              batch_size=2048,
              epochs=1000, lr=1e-3, l2=1e-6,):
    import sys
    import E_MODEL_AUX
    import E_CONFIG
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom RBF_MODEL function in E_RBF.py:'
    console.print(Text(msg0,style=style3))
    
    E_CONFIG.CONFIG_TF()  # Initializes TensorFlow runtime configuration before RBF training.

    trn_idx = np.asarray(trn_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    X       = np.asarray(X_FLT, dtype=np.float32)
    y       = np.asarray(Y_FLT, dtype=np.int32)

    if not np.isfinite(X).all():
        bad = np.where(~np.isfinite(X))
        i0, j0 = int(bad[0][0]), int(bad[1][0])
        v0 = X[i0, j0]
        sys.exit('ValueError: ' + f'X_FLT has non-finite at [row={i0}, col={j0}], value={v0}')
    if not np.isfinite(y.astype(np.float32)).all():
        bad = np.where(~np.isfinite(y.astype(np.float32)))
        i0 = int(bad[0][0])
        sys.exit('ValueError: ' + f'Y_FLT has non-finite at [idx={i0}], value={y[i0]}')
        
    y01     = _to_binary01(y)                   # training labels {0,1}
    y_trn   = y01[trn_idx]
    y_val   = y01[val_idx]
    X_tr0   = X[trn_idx]
    X_va0   = X[val_idx]
    mu      = X_tr0.mean(axis=0, keepdims=True)  # Fits feature means exclusively on the training split.
    sd      = X_tr0.std (axis=0, keepdims=True) + 1e-8  # Fits training feature scales with numerical stabilization.
    zcols   = np.where(sd.reshape(-1) < 1e-6 )[0]

    if zcols.size:
        sys.exit('ValueError: '+ f'Near-zero-variance cols in TRAIN: {zcols[:20].tolist()} (count={int(zcols.size)})')
    X_trn = (X_tr0 - mu) / sd  # Standardizes training features using training statistics.
    X_val = (X_va0 - mu) / sd  # Applies the same training-derived normalization to validation features.

    if not np.isfinite(X_trn).all():
        bad = np.where(~np.isfinite(X_trn))
        i0, j0 = int(bad[0][0]), int(bad[1][0])
        sys.exit('ValueError: ' + f'X_TR standardized has non-finite at [local_row={i0}, col={j0}] ' + f'global_row={int(trn_idx[i0])}, mu={float(mu[0,j0])}, sd={float(sd[0,j0])}')

    if not np.isfinite(X_val).all():
        bad = np.where(~np.isfinite(X_val))
        i0, j0 = int(bad[0][0]), int(bad[1][0])
        sys.exit('ValueError: ' + f'X_VA standardized has non-finite at [local_row={i0}, col={j0}] ' + f'global_row={int(val_idx[i0])}, mu={float(mu[0,j0])}, sd={float(sd[0,j0])}')

    # ---- Initialize RBF centers from standardized training samples.
    def _sample_centers(X_train, M, seed=42):
        rng = np.random.default_rng(seed)
        n = X_train.shape[0]
        M = int(min(M, n))
        idx = rng.choice(n, size=M, replace=False)
        return X_train[idx].astype(np.float32, copy=False)

    init_c = _sample_centers(X_trn, num_centers, seed=42)  # Initializes RBF centers from reproducibly sampled standardized training observations.

    # ---- Build deterministic train/validation datasets without temporal shuffling.
    tr_ds = tf.data.Dataset.from_tensor_slices((X_trn, y_trn)).cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    va_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).cache().batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = _build_rbf_model(num_features=X.shape[1], num_centers=num_centers, init_centers=init_c, l2=l2)  # Constructs the RBF model with the selected number of centers.

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),  # Optimizes centers, widths, and output weights jointly with Adam.
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.BinaryAccuracy(name='acc', threshold=0.5),],
        jit_compile=False)

    cbs = [
        tf.keras.callbacks.EarlyStopping( monitor='val_auc', mode='max', patience=20, restore_best_weights=True, min_delta=1e-4),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=8, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(tr_ds, validation_data=va_ds, epochs=epochs, callbacks=cbs, verbose=2)

    name        = MODEL_NAME.with_suffix("")
    scaler_path = f'{name}_scaler.npz'
    meta_path   = f'{name}_meta.npz'

    model.save(MODEL_NAME)  # Persists the trained RBF network.
    np.savez(scaler_path, mu=mu, sd=sd)  # Persists training-derived normalization statistics for future inference.
    np.savez(meta_path, num_centers=int(num_centers), num_features=int(X.shape[1]))
    E_MODEL_AUX.INFO_MODEL(history, epochs)
##################################################################################
def RBF_PREDICT_FROM_SAVED(MODEL_NAME, X_FLT, batch_size=4096):  # Loads a saved RBF model and reproduces its training-time preprocessing for inference.
    import os
    import sys
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom RBF_PREDICT_FROM_SAVED function in E_RBF.py:'
    
    name        = MODEL_NAME.with_suffix("")
    scaler_path = f'{name}_scaler.npz'
    meta_path   = f'{name}_meta.npz'

    if not os.path.exists(MODEL_NAME) : sys.exit('FileNotFoundError: ' + f'model not found: {MODEL_NAME}')
    if not os.path.exists(scaler_path): sys.exit('FileNotFoundError: ' + f'scaler not found: {scaler_path}')

    model = tf.keras.models.load_model(MODEL_NAME, custom_objects={'RBFLayer': RBFLayer})

    sc  = np.load(scaler_path)
    mu  = sc['mu'].astype(np.float32, copy=False)
    sd  = sc['sd'].astype(np.float32, copy=False)
    X   = np.asarray(X_FLT, dtype=np.float32)
    Xn  = _apply_standardizer(X, mu, sd)  # Standardizes inference features using the saved training statistics.
    p   = model.predict(Xn, batch_size=batch_size, verbose=0).reshape(-1).astype(np.float32, copy=False)  # Generates the positive-class probability vector.
    # The saved model already returns sigmoid probabilities in the [0, 1] interval.
    return p
##################################################################################
