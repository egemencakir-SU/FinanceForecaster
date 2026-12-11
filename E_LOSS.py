##################################################################################
# KERAS HYPERPARAMETER LOSS REGISTRY
##################################################################################
KERAS_LOSS_REGISTRY = {              # Maps readable loss names to their configuration used by HYPER_KER.
    'BCE': {                         # Standard binary cross-entropy baseline.
        'loss_type': 'bce',
    },

    'BCE_smooth_005': {'loss_type': 'bce_smooth', 'label_smoothing': 0.05,},
    'BCE_smooth_010': {'loss_type': 'bce_smooth', 'label_smoothing': 0.10, },
    'Focal_g15_a05' : {'loss_type': 'focal','gamma': 1.5, 'alpha': 0.5,},
    'Focal_g20_a05' : {'loss_type': 'focal', 'gamma': 2.0, 'alpha': 0.5,},
    'Focal_g25_a05' : {'loss_type': 'focal', 'gamma': 2.5, 'alpha': 0.5,},

    'Weighted_BCE_eq': {
        'loss_type': 'weighted_bce',
        'pos_weight': 1.0,
        'neg_weight': 1.0,
    },

    'Weighted_BCE_auto': {
        'loss_type': 'weighted_bce_auto',
    },

    'BCE_balance_l010': {
        'loss_type': 'bce_balance',
        'lambda_balance': 0.10,
        'target_pos_rate': None,
    },

    'Weighted_BCE_balance_eq': {
        'loss_type': 'weighted_bce_balance',
        'pos_weight': 1.0,
        'neg_weight': 1.0,
        'lambda_balance': 0.50,
        'target_pos_rate': 0.50,
    },

    'Weighted_BCE_balance_auto': {
        'loss_type': 'weighted_bce_balance_auto',
        'lambda_balance': 0.50,
    },

    'Margin_BCE_m015_l050': {
        'loss_type': 'margin_bce',
        'margin': 0.15,
        'lambda_margin': 0.50,
    },
}

##################################################################################
KERAS_LOSSES_TO_TEST = [  # Loss names that HYPER_KER will actually test.
    'BCE',
    'BCE_smooth_005',
    'BCE_smooth_010',
    'Focal_g15_a05',
    'Focal_g20_a05',
    'Focal_g25_a05',
    'Weighted_BCE_eq',
    'Weighted_BCE_auto',
    'BCE_balance_l010',
    'Weighted_BCE_balance_eq',
    'Weighted_BCE_balance_auto',
    'Margin_BCE_m015_l050',
]

##################################################################################
def get_hyper_loss_names():  # Returns the active loss list used by E_MODEL_HYP_KER_PAR.py.
    return list(KERAS_LOSSES_TO_TEST)

##################################################################################
def get_loss_config(loss_name):  # Retrieves the configuration dictionary for one named loss.
    import copy
    import sys

    if loss_name not in KERAS_LOSS_REGISTRY:  # Stops immediately if an unknown loss name is requested.
        valid = list(KERAS_LOSS_REGISTRY.keys())
        sys.exit(f'ValueError: Unsupported loss_name={loss_name}. Valid losses: {valid}')

    cfg = copy.deepcopy(KERAS_LOSS_REGISTRY[loss_name])  # Copies config so the registry itself is not modified.
    cfg['loss_name'] = loss_name  # Stores the readable loss name inside the returned config.
    return cfg

##################################################################################
def get_auto_class_weights(y_train):  # Calculates class weights from the training label distribution.
    import numpy as np

    y = np.asarray(y_train).astype(int).reshape(-1)  # Converts labels into a flat integer array.

    n0 = np.sum(y == 0)  # Number of negative-class samples.
    n1 = np.sum(y == 1)  # Number of positive-class samples.
    n  = n0 + n1

    if n0 == 0 or n1 == 0:  # Avoids division by zero if one class is missing.
        return 1.0, 1.0

    neg_weight = 0.5 / (n0 / n)  # Weight for class 0.
    pos_weight = 0.5 / (n1 / n)  # Weight for class 1.

    return float(pos_weight), float(neg_weight)

##################################################################################
def get_keras_loss(loss_name, y_train=None):  # Converts a loss name into the actual Keras/TensorFlow loss object.
    import sys
    import tensorflow as tf

    cfg       = get_loss_config(loss_name)  # Loads the selected loss configuration.
    loss_type = cfg['loss_type']  # Chooses which loss-construction branch to use.

    if loss_type == 'bce':  # Standard BCE.
        return tf.keras.losses.BinaryCrossentropy(from_logits=False, dtype='float32')

    elif loss_type == 'bce_smooth':  # BCE with label smoothing.
        return tf.keras.losses.BinaryCrossentropy(from_logits=False, dtype='float32',
            label_smoothing=float(cfg.get('label_smoothing', 0.05)))

    elif loss_type == 'focal':  # Focal loss for emphasizing harder samples.
        return tf.keras.losses.BinaryFocalCrossentropy(gamma=float(cfg.get('gamma', 2.0)),
                                                       alpha=float(cfg.get('alpha', 0.5)))

    elif loss_type == 'weighted_bce':  # Weighted BCE with fixed weights from the registry.
        return weighted_binary_crossentropy(pos_weight=float(cfg.get('pos_weight', 1.0)),
                                            neg_weight=float(cfg.get('neg_weight', 1.0)))

    elif loss_type == 'weighted_bce_auto':  # Weighted BCE with weights calculated from Ytrn.
        pos_weight, neg_weight = get_auto_class_weights(y_train)
        return weighted_binary_crossentropy(pos_weight=pos_weight,
                                            neg_weight=neg_weight)

    elif loss_type == 'bce_balance':  # BCE plus prediction-rate balance penalty.
        return bce_with_prediction_balance(
            lambda_balance=float(cfg.get('lambda_balance', 0.10)),
            target_pos_rate=cfg.get('target_pos_rate', None)
        )

    elif loss_type == 'weighted_bce_balance':  # Weighted BCE plus fixed balance target.
        return weighted_bce_with_balance(
            pos_weight=float(cfg.get('pos_weight', 1.0)),
            neg_weight=float(cfg.get('neg_weight', 1.0)),
            lambda_balance=float(cfg.get('lambda_balance', 0.50)),
            target_pos_rate=float(cfg.get('target_pos_rate', 0.50))
        )

    elif loss_type == 'weighted_bce_balance_auto':  # Weighted BCE plus balance target based on training labels.
        import numpy as np

        pos_weight, neg_weight = get_auto_class_weights(y_train)  # Calculates automatic class weights.

        if y_train is None: target_pos_rate = 0.50
        else:
            target_pos_rate = float(np.mean(np.asarray(y_train).reshape(-1)))  # Uses training positive rate as balance target.

        return weighted_bce_with_balance(
            pos_weight=pos_weight,
            neg_weight=neg_weight,
            lambda_balance=float(cfg.get('lambda_balance', 0.50)),
            target_pos_rate=target_pos_rate
        )

    elif loss_type == 'margin_bce':  # BCE plus margin penalty around uncertain predictions.
        return margin_bce_loss(
            margin=float(cfg.get('margin', 0.15)),
            lambda_margin=float(cfg.get('lambda_margin', 0.50))
        )

    else:
        sys.exit(f'ValueError: Unsupported loss_type={loss_type}')
##################################################################################
def bce_with_prediction_balance(lambda_balance=0.1, target_pos_rate=None):  # Builds BCE with a penalty on predicted positive rate.
    import tensorflow as tf
    bce = tf.keras.losses.BinaryCrossentropy()
    def loss(y_true, y_pred):  # Keras-compatible loss signature.
        y_true = tf.cast(y_true, tf.float32)
        base   = bce(y_true, y_pred)  # Standard BCE component.

        if target_pos_rate is None: target = tf.reduce_mean(y_true)  # Uses actual batch positive rate if no fixed target is given.
        else: target = tf.constant(target_pos_rate, dtype=tf.float32)

        pred_pos_rate   = tf.reduce_mean(y_pred)  # Average predicted positive probability.
        balance_penalty = tf.square(pred_pos_rate - target)  # Penalizes prediction-rate drift.
        return base + lambda_balance * balance_penalty
    return loss
##################################################################################
def weighted_bce_with_balance(pos_weight, neg_weight, lambda_balance=0.5, target_pos_rate=0.5):  # Builds weighted BCE with prediction-balance penalty.
    import tensorflow as tf
    def loss(y_true, y_pred):  # Keras-compatible loss signature.
        y_true        = tf.cast(y_true, tf.float32)
        y_pred        = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)  # Prevents log(0).
        loss_pos      = -pos_weight * y_true * tf.math.log(y_pred)  # Weighted positive-class term.
        loss_neg      = -neg_weight * (1.0 - y_true) * tf.math.log(1.0 - y_pred)  # Weighted negative-class term.
        base          = tf.reduce_mean(loss_pos + loss_neg)  # Main weighted BCE value.
        pred_pos_rate = tf.reduce_mean(y_pred)  # Average predicted positive probability.
        balance       = tf.square(pred_pos_rate - target_pos_rate)  # Penalizes deviation from target positive rate.
        return base + lambda_balance * balance

    return loss
##################################################################################
def margin_bce_loss(margin=0.15, lambda_margin=0.5):  # Builds BCE with extra penalty for weak confidence around 0.5.
    import tensorflow as tf
    bce = tf.keras.losses.BinaryCrossentropy()
    def loss(y_true, y_pred):  # Keras-compatible loss signature.
        y_true      = tf.cast(y_true, tf.float32)
        base        = bce(y_true, y_pred)  # Standard BCE component.
        pos_penalty = y_true * tf.nn.relu((0.5 + margin) - y_pred)  # Penalizes positive samples below target confidence.
        neg_penalty = (1.0 - y_true) * tf.nn.relu(y_pred - (0.5 - margin))  # Penalizes negative samples above target confidence.
        margin_loss = tf.reduce_mean(pos_penalty + neg_penalty)  # Average margin penalty.
        return base + lambda_margin * margin_loss

    return loss
##################################################################################
import tensorflow as tf
##################################################################################
@tf.function(reduce_retracing=True)
def loss_sharpe(s, ret):  # Finance-oriented Sharpe-style loss used by custom trading training, not simple BCE compile.
    eps   = tf.constant(1e-6, s.dtype)
    floor = tf.constant(1e-3, s.dtype)
    K     = tf.constant(2.0 , s.dtype)
        
    s   = tf.reshape(s, [-1])  # Model signal/position vector.
    r   = tf.cast(tf.reshape(ret, [-1]), s.dtype)  # Return vector aligned with signal.
    g   = s * r  # Strategy return proxy.
    mu  = tf.reduce_mean(g)  # Mean strategy return.
    sig = tf.sqrt(tf.reduce_mean(tf.square(g - mu)) + eps)  # Strategy volatility.
    sig = tf.maximum(sig, floor)  # Prevents unstable division.
    return -(K * mu / sig)  # Negative Sharpe-like objective.
##################################################################################
@tf.function(reduce_retracing=True)
def loss_sortino(s, ret):  # Finance-oriented Sortino-style loss used by custom trading training.
    eps   = tf.constant(1e-6 , s.dtype)
    zero  = tf.constant(0.0  , s.dtype)
    floor = tf.constant(1e-3, s.dtype)
    K     = tf.constant(5.0 , s.dtype)
    r   = tf.cast(tf.reshape(ret, [-1]), s.dtype)  # Return vector.
    s   = tf.reshape(s  , [-1])  # Signal/position vector.
    g   = s * r  # Strategy return proxy.
    dwn = tf.minimum(g, zero)  # Downside-only returns.
    dd  = tf.sqrt(tf.reduce_mean(tf.square(dwn)) + eps)  # Downside deviation.
    dd  = tf.maximum(dd, floor)  # Prevents unstable division.
    return -(K * tf.reduce_mean(g) / dd)  # Negative Sortino-like objective.
##################################################################################
@tf.function(reduce_retracing=True)
def loss_meanvar(s, ret, lam=1.0, scale=10000.0):  # Mean-variance finance loss.
    s = tf.reshape(s, [-1])  # Signal/position vector.
    r = tf.cast(tf.reshape(ret, [-1]), s.dtype)  # Return vector.

    lam   = tf.cast(lam  , s.dtype)
    scale = tf.cast(scale, s.dtype)

    g   = s * r  # Strategy return proxy.
    mu  = tf.reduce_mean(g)  # Mean strategy return.
    var = tf.reduce_mean(tf.square(g - mu))  # Strategy variance.

    return -(mu - lam * var) * scale  # Maximizes mean return while penalizing variance.
##################################################################################
@tf.function(reduce_retracing=True)
def loss_ic(s, ret):  # Information-coefficient style correlation loss.
    eps   = tf.constant(1e-6, s.dtype)
    floor = tf.constant(1e-3, s.dtype)
    K     = tf.constant(10.0, s.dtype)
    s = tf.reshape(s, [-1])  # Signal vector.
    r = tf.cast(tf.reshape(ret, [-1]), s.dtype)  # Return vector.

    s0 = s - tf.reduce_mean(s)  # Centered signal.
    r0 = r - tf.reduce_mean(r)  # Centered return.

    num = tf.reduce_mean(s0 * r0)  # Covariance proxy.
    den = tf.sqrt(tf.reduce_mean(tf.square(s0)) * tf.reduce_mean(tf.square(r0)) + eps)  # Product of standard deviations.
    den = tf.maximum(den, floor)  # Prevents unstable division.

    return -(K * num / den)  # Negative correlation objective.
##################################################################################
@tf.function(reduce_retracing=True)
def loss_pnl1(s, ret):  # PnL-style utility loss using log1p.
    eps   = tf.constant(1e-6, s.dtype)
    floor = tf.constant(1e-3, s.dtype)
    K     = tf.constant(100.0 , s.dtype)
    s = tf.reshape(s, [-1])  # Signal/position vector.
    r = tf.cast(tf.reshape(ret, [-1]), s.dtype)  # Return vector.

    r0      = r - tf.reduce_mean(r)  # Centered returns for volatility scaling.
    sigma   = tf.sqrt(tf.reduce_mean(tf.square(r0)) + eps)  # Return volatility.
    sigma   = tf.maximum(sigma, floor)  # Prevents unstable scaling.
    r_eff   = r / sigma  # Volatility-normalized return.
    pnl     = s * r_eff  # Strategy PnL proxy.
    pnl     = tf.clip_by_value(pnl, tf.constant(-0.99, s.dtype), tf.constant(10.0,  s.dtype))  # Keeps log1p stable.
    u       = tf.math.log1p(pnl)  # Log utility.
    return -tf.reduce_mean(K * u)  # Negative utility objective.
#   return -tf.reduce_sum(u)
##################################################################################
@tf.function(reduce_retracing=True)
def loss_pnl2(s, ret, w, denom=1.0):  # Weighted PnL-style utility loss.
    eps   = tf.constant(1e-6, s.dtype)
    denom = tf.cast(denom, s.dtype)
    K     = tf.constant(1000.0 , s.dtype)
    s   = tf.reshape(s, [-1])  # Signal/position vector.
    r   = tf.cast(tf.reshape(ret, [-1]), s.dtype)  # Return vector.
    w   = tf.cast(tf.reshape(w  , [-1]), s.dtype)  # Sample weights.
    w   = tf.nn.relu(w)  # Removes negative weights.
    w   = w / (tf.reduce_mean(w) + eps)  # optional
    pnl = s * r  # Weighted strategy PnL proxy before utility transform.
    pnl = tf.clip_by_value(pnl, tf.constant(-0.99, s.dtype), tf.constant(10.0,  s.dtype))  # Keeps log1p stable.
    u   = tf.math.log1p(pnl)  # Log utility.
    return -tf.reduce_mean(K * w * u) / (tf.reduce_mean(w) + eps + denom)  # Negative weighted utility objective.
##################################################################################
@tf.function(reduce_retracing=True)
def loss_TXN(s):  # Transaction-cost loss placeholder used by TradingModel.
    cost = tf.constant(0.001*1000.0, s.dtype)
    s    = tf.reshape(s, [-1])  # Signal/position vector.
#   s   = tf.clip_by_value(s * 100.0, -1.0, 1.0)
    s1   = tf.stop_gradient(tf.concat([s[:1], s[:-1]], axis=0))  # Previous-step signal.
    fee  = cost * tf.abs(s - s1)  # Turnover-based transaction-cost proxy.
    return tf.reduce_mean(fee)*0  # Currently disabled because it is multiplied by zero.
##################################################################################
@tf.function(reduce_retracing=True)
def loss_CUS(s, ret, w, denom=1):  # Combined custom finance loss placeholder used by TradingModel.
#    return 0.0
#    return loss_pnl2   (s, ret, w, denom=1)
    L1 = loss_sharpe (s, ret)  # Sharpe component.
    L2 = loss_sortino(s, ret)  # Sortino component.
    L3 = loss_ic     (s, ret)  # Information coefficient component.
    L4 = loss_meanvar(s, ret)  # Mean-variance component.
    L5 = loss_pnl1   (s, ret)  # PnL utility component.
    L6 = loss_pnl2   (s, ret, w)  # Weighted PnL utility component.
    return tf.cast((L1 + L2 + L3 + L4 + L5 + L6) * 0.0, s.dtype)  # Currently disabled because the combined loss is multiplied by zero.
