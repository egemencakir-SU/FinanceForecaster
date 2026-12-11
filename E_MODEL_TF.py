import tensorflow as tf
import tensorflow as tf
##################################################################################
@tf.keras.utils.register_keras_serializable(package='Custom', name='F1')
class F1(tf.keras.metrics.Metric):  # Implements a serializable binary F1 metric from accumulated TP, FP, and FN counts.
    def __init__(self, name='f1', **kwargs):
        super(F1, self).__init__(name=name, **kwargs)
        self.tp = self.add_weight(name='tp', initializer='zeros')
        self.fp = self.add_weight(name='fp', initializer='zeros')
        self.fn = self.add_weight(name='fn', initializer='zeros')
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.round(y_pred)  # Converts predicted probabilities into hard binary decisions at 0.5.
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        self.tp.assign_add(tf.reduce_sum(y_true * y_pred))  # Accumulates true positives across batches.
        self.fp.assign_add(tf.reduce_sum((1 - y_true) * y_pred))
        self.fn.assign_add(tf.reduce_sum(y_true * (1 - y_pred)))
    def result(self):
        precision = self.tp / (self.tp + self.fp + tf.keras.backend.epsilon())
        recall = self.tp / (self.tp + self.fn + tf.keras.backend.epsilon())
        return 2 * precision * recall / (precision + recall + tf.keras.backend.epsilon())  # Returns the harmonic mean of precision and recall with numerical stabilization.
    def reset_states(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.fn.assign(0.0)
##################################################################################
class TradingModel(tf.keras.Model):  # Wraps a base classifier with custom trading-aware training and validation steps.
    import E_LOSS
    def __init__(self, base_model, TRN_price, VAL_price, trn_step=64, val_step = 22):
        super().__init__()
        self.base       = base_model  # Stores the underlying neural network used to generate class probabilities.
#       self.trn_step   = int(trn_step)
#       self.val_step   = int(val_step)
#       self.TRN_price  = tf.Variable(TRN_price, trainable=False, dtype=tf.float32)
#       self.VAL_price  = tf.Variable(VAL_price, trainable=False, dtype=tf.float32)
#       self.prev_loss  = tf.Variable(0.0      , trainable=False, dtype=tf.float32)
#       self.loss_arr   = tf.Variable(tf.zeros([self.trn_step], dtype=tf.float32),trainable=False )
        self.val_iter   = tf.Variable(0    , trainable=False, dtype=tf.int64)
        self.Kbce       = tf.Variable(1.0  , trainable=False, dtype=tf.float32)  # Adaptive coefficient applied to the weighted BCE component.
        self.Ktxn       = tf.Variable(1.0  , trainable=False, dtype=tf.float32)  # Adaptive coefficient applied to the transaction-cost component.
        self.Kcus       = tf.Variable(1.0  , trainable=False, dtype=tf.float32)  # Adaptive coefficient applied to the custom finance-loss component.
        self.Lr_bce     = tf.constant(1e-2 , tf.float32)
        self.Lr_txn     = tf.constant(1e-1 , tf.float32)
        self.Lr_cus     = tf.constant(1e-2 , tf.float32)
        self.bce_target = tf.constant(0.30 , tf.float32)
        self.txn_target = tf.constant(0.02 , tf.float32)
        self.cus_target = tf.constant(0.02 , tf.float32)
        self.KMAXbce    = tf.constant(2.000, tf.float32)
        self.KMAXtxn    = tf.constant(100.0, tf.float32)
        self.KMAXcus    = tf.constant(2.000, tf.float32)
        self.eps        = tf.constant(0.e-6, tf.float32)
        self.hold       = tf.constant(0.200, tf.float32)
        self.hold_k     = tf.constant(40.00, tf.float32)
        self.a          = tf.constant(0.550, tf.float32)
        self.b          = tf.constant(0.650, tf.float32)
        self.k          = tf.constant(60.00, tf.float32)
        self.s0         = tf.constant(0.5, tf.float32)
        self.sb         = tf.sigmoid(self.k * (self.b - self.a))
        self.bce        = tf.keras.losses.BinaryCrossentropy(from_logits=False, reduction='none')
        self.acc        = tf.keras.metrics.BinaryAccuracy(name='acc')
        
    def call(self, x, training=False): return self.base(x, training=training)  # Delegates forward passes directly to the wrapped base model.

    @property
    def metrics(self): return [self.acc]
    def reset_metrics(self):
        super().reset_metrics()
        self.val_iter.assign(0)  # Resets the validation-batch counter at the start of each validation loop.
    def _unpack_y(self, y):
        import sys
        if isinstance(y, (tuple, list)) and len(y) == 3: return y[0], y[1], y[2]  # Unpacks classification labels, returns, and sample weights from the custom target tuple.
        sys.exit('Expected y as (y_cls, y_ret, w).')
    def train_step(self, data):
        x, y = data
        y_cls, y_ret, w = self._unpack_y(y)
#       batch_id = tf.math.floormod(self.optimizer.iterations, self.trn_step)
#       denom    = self.TRN_price[batch_id]+1e-12
#       tf.print('TRN batch_id =', batch_id, '  denom =', denom)
#       w = w * 0 + 1
        with tf.GradientTape() as tape:  # Records the full composite loss computation for backpropagation.
            p           = self(x, training=True)  # Runs the wrapped classifier in training mode.
            p           = tf.reshape(p, [-1])
            eps         = tf.cast(self.eps       , p.dtype)
            hold        = tf.cast(self.hold      , p.dtype)
            hold_k      = tf.cast(self.hold_k    , p.dtype)
            Lr_bce      = tf.cast(self.Lr_bce    , p.dtype)
            Lr_txn      = tf.cast(self.Lr_txn    , p.dtype)
            Lr_cus      = tf.cast(self.Lr_cus    , p.dtype)
            Kbce_var    = tf.cast(self.Kbce      , p.dtype)
            Ktxn_var    = tf.cast(self.Ktxn      , p.dtype)
            Kcus_var    = tf.cast(self.Kcus      , p.dtype)
            KMAXbce     = tf.cast(self.KMAXbce   , p.dtype)
            KMAXtxn     = tf.cast(self.KMAXtxn   , p.dtype)
            KMAXcus     = tf.cast(self.KMAXcus   , p.dtype)
            bce_target  = tf.cast(self.bce_target, p.dtype)
            txn_target  = tf.cast(self.txn_target, p.dtype)
            a           = tf.cast(self.a         , p.dtype)
            k           = tf.cast(self.k         , p.dtype)
            s0          = tf.cast(self.s0        , p.dtype)
            sb          = tf.cast(self.sb        , p.dtype)
            p0          = tf.cast(tf.clip_by_value(p, eps, 1.0 - eps), p.dtype)  # Clips probabilities away from exact 0 and 1 for stable loss calculations.
            
            p   = 2.0 * p0 - 1.0  # Maps class probabilities from [0, 1] to signed trading signals in [-1, 1].
            p   = p * tf.sigmoid(hold_k * (tf.sqrt(tf.square(p) + eps) - hold))  # Softly suppresses weak signals near the hold region.
    
            bce_vec  = self.bce(y_cls, p0)
            bce_vec  = tf.reshape(bce_vec, [-1])
            w_bce    = tf.cast(tf.reshape(w, [-1]), bce_vec.dtype)

            loss_bce = tf.reduce_sum(w_bce * bce_vec) / (tf.reduce_sum(w_bce) + eps)  # Computes sample-weighted binary cross-entropy.
            loss_txn = E_LOSS.loss_TXN(p)  # Computes the differentiable transaction-cost loss component.
            loss_cus = E_LOSS.loss_CUS(p, ret=y_ret, w=w)  # Computes the custom finance-oriented loss component.

            bce_sg = tf.stop_gradient(loss_bce)
            txn_sg = tf.stop_gradient(loss_txn)
            cus_sg = tf.stop_gradient(loss_cus)
                        
            acc = tf.stop_gradient(tf.reduce_mean(tf.cast(tf.equal(tf.cast(p0 > 0.5, y_cls.dtype), y_cls), p.dtype)))  # Measures batch accuracy without allowing the control signal to affect gradients.
            sa  = tf.sigmoid(k * (acc - a))
            g0  = (sa - s0) / (sb - s0)
            g0  = tf.stop_gradient(tf.clip_by_value(g0, 0.0, 1.0))

            
            g1  = tf.stop_gradient(tf.minimum(1.0, loss_bce / self.bce_target))

            new_Kbce = tf.clip_by_value( g1, 0.0, KMAXbce)
#            new_Kbce = tf.clip_by_value( 0.99*Kbce_var + g1 * Lr_bce * (bce_sg - bce_target), 0.0, KMAXbce)
            new_Ktxn = tf.clip_by_value( 0.99*Ktxn_var + g0 * Lr_txn * (txn_sg - txn_target), 0.0, KMAXtxn)  # Adapts the transaction-loss coefficient using accuracy-gated feedback.
            new_Kcus = tf.clip_by_value( 0.99*Kcus_var + g0 * Lr_cus                        , 0.0, KMAXcus)  # Gradually increases the custom-loss coefficient once the accuracy gate activates.

            self.Kbce.assign(tf.cast(new_Kbce, self.Kbce.dtype))
            self.Ktxn.assign(tf.cast(new_Ktxn, self.Ktxn.dtype))
            self.Kcus.assign(tf.cast(new_Kcus, self.Kcus.dtype))

            Kbce = tf.cast(self.Kbce , p.dtype)
            Ktxn = tf.cast(self.Ktxn , p.dtype)
            Kcus = tf.cast(self.Kcus , p.dtype)
            
            loss = Kbce*loss_bce + Ktxn*loss_txn + Kcus*loss_cus  # Combines classification, transaction, and custom finance losses into the final objective.

#           tf.print('Kbce =', Kbce, ' Ktxn =', Ktxn, ' Kcus =', Kcus)
#           self.loss_arr.scatter_update(tf.IndexedSlices(values=[tf.cast(loss, tf.float32)], indices=[batch_id]))
#           self.prev_loss.assign(tf.cast(loss, tf.float32))

        grads = tape.gradient(loss, self.trainable_variables)  # Computes gradients of the composite objective with respect to trainable parameters.
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))  # Applies the optimizer update to the wrapped network.

        self.acc.update_state(y_cls, p0)  # Updates binary accuracy using the original class probabilities.
        out = {'loss': loss, 'bce': loss_bce, 'txn': loss_txn, 'cus': loss_cus, 'acc': self.acc.result()}
        return out
    def test_step(self, data):
        x, y = data
        y_cls, y_ret, w = self._unpack_y(y)
#       batch_id = tf.math.floormod(self.val_iter, self.val_step)
#       denom    = self.VAL_price[batch_id]+1e-12
#       self.val_iter.assign_add(1)
#       tf.print('VAL batch_id =', batch_id, '  denom =', denom)
#       w = w * 0 + 1
        p       = self(x, training=False)  # Runs inference mode during validation.
        p       = tf.reshape(p, [-1])
        eps     = tf.cast(self.eps   , p.dtype)
        hold    = tf.cast(self.hold  , p.dtype)
        hold_k  = tf.cast(self.hold_k, p.dtype)
        p0      = tf.cast(tf.clip_by_value(p, eps, 1.0 - eps), p.dtype)

        p = 2.0 * p0 - 1.0
        p = p * tf.sigmoid(hold_k * (tf.sqrt(tf.square(p) + eps) - hold))
            
        bce_vec  = self.bce(y_cls, p0)
        bce_vec  = tf.reshape(bce_vec, [-1])
        w_bce    = tf.cast(tf.reshape(w, [-1]), bce_vec.dtype)

        loss_bce = tf.reduce_sum(w_bce * bce_vec) / (tf.reduce_sum(w_bce) + eps)
        loss_txn = E_LOSS.loss_TXN(p)
        loss_cus = E_LOSS.loss_CUS(p, ret=y_ret, w=w)
            
        Kbce = tf.cast(self.Kbce , p.dtype)
        Ktxn = tf.cast(self.Ktxn , p.dtype)
        Kcus = tf.cast(self.Kcus , p.dtype)
        loss = Kbce*loss_bce + Ktxn*loss_txn + Kcus*loss_cus
        
        it   = tf.cast(self.optimizer.iterations, tf.int32)
        loss = tf.cond(it < 20,lambda: tf.constant(1.0, dtype=loss.dtype),lambda: loss)  # Masks the reported validation loss during the first optimizer iterations.
        
        self.acc.update_state(y_cls, p0)  # Updates binary accuracy using the original class probabilities.
        out = {'loss': loss, 'bce': loss_bce, 'txn': loss_txn, 'cus': loss_cus, 'acc': self.acc.result()}
        return out
##################################################################################
class AccuracyGapCallback(tf.keras.callbacks.Callback):  # Monitors the train-validation accuracy gap and optionally saves overfitting checkpoints.
    def __init__(self, threshold=0.05, save_path=None):
        super().__init__()
        self.threshold = threshold
        self.save_path = save_path
    def on_epoch_end(self, epoch, logs=None):
        logs    = logs or {}
        acc     = logs.get('accuracy')
        val_acc = logs.get('val_accuracy')
        if acc is not None and val_acc is not None:
            gap = abs(acc - val_acc)
            print(f'[Epoch {epoch+1}] Accuracy gap: {gap:.4f}')
            if gap > self.threshold:
                print(f'Gap {gap:.4f} > threshold {self.threshold:.4f} → Saving model stopping.')
                if self.save_path:
                    self.model.save(self.save_path)
                    print(f'Model saved to {self.save_path}')
#               self.model.stop_training = True
##################################################################################
class GuardedModelCheckpoint(tf.keras.callbacks.Callback):  # Saves a model or weights only when the monitored metric strictly improves.
    import sys
    def __init__(self, filepath, monitor, mode='min', save_weights_only=True, verbose=1):
        super().__init__()
        self.filepath   = filepath
        self.monitor    = monitor
        self.mode       = mode
        self.save_weights_only = save_weights_only
        self.verbose = verbose

        if mode not in ('min', 'max'): sys.exit('ValueError: mode must be min or max')
        self.best = float('inf') if mode == 'min' else -float('inf')

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if self.monitor not in logs: return

        current = logs[self.monitor]
        improved = (current < self.best) if self.mode == 'min' else (current > self.best)

        if improved:
            self.best = current
            if self.save_weights_only: self.model.save_weights(self.filepath)  # Writes only model weights when configured for lightweight checkpoints.
            else: self.model.save(self.filepath)

            if self.verbose:
                from rich.console import Console
                from rich.text import Text
                console = Console()
                stil1 = 'underline bold rgb(255,0,0) on rgb(0,255,0)'
                stil2 = 'underline bold rgb(255,0,0) on rgb(0,255,255)'
                stil3 = 'underline bold rgb(0,0,255) on rgb(0,255,0)'
                stil4 = 'underline bold rgb(0,0,255) on rgb(255,255,0)'
                if   self.monitor == 'val_cus' :  stil = stil1
                elif self.monitor == 'val_acc' :  stil = stil2
                elif self.monitor == 'val_loss':  stil = stil3
                else:                             stil = stil4
                msg = Text(f'\nEpoch {epoch+1}: {self.monitor} improved to {current:.6g}', style=stil)
                console.print(msg)
#               print(f' Epoch {epoch+1}: {self.monitor} improved to {current:.6g}')
#               print(f' Epoch {epoch+1}: {self.monitor} improved to {current:.6g}, saved -> {self.filepath}')
##################################################################################
class EarlyStoppingAND(tf.keras.callbacks.Callback):  # Stops training only when every monitored metric exceeds its own patience limit.
    def __init__(self, monitors, modes, patience, min_delta=0.0, verbose=1):
        super().__init__()
        self.monitors  = list(monitors)
        self.modes     = dict(modes)    # Maps each monitored metric to either minimization or maximization.
        self.patience  = dict(patience) # Stores an independent patience limit for each monitored metric.
        self.min_delta = float(min_delta)
        self.verbose   = int(verbose)

        self.best = {}
        self.wait = {}

    def on_train_begin(self, logs=None):
        import numpy as np
        self.best = {}
        self.wait = {}
        for m in self.monitors:
            mode = self.modes[m]
            self.best[m] = np.inf if mode == 'min' else -np.inf
            self.wait[m] = 0

    def _improved(self, m, current):
        mode = self.modes[m]
        if mode == 'min': return current < (self.best[m] - self.min_delta)
        return current > (self.best[m] + self.min_delta)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        missing = [m for m in self.monitors if m not in logs]
        if missing:
            if self.verbose:
                print(f' Missing monitors: {missing}, available: {list(logs.keys())}')
            return

        for m in self.monitors:
            cur = float(logs[m])
            if self._improved(m, cur):
                self.best[m] = cur
                self.wait[m] = 0
            else: self.wait[m] += 1

        if all(self.wait[m] >= self.patience[m] for m in self.monitors):  # Requires all monitored conditions to stagnate before terminating training.
            if self.verbose:
                waits = ', '.join(f'{m}:{self.wait[m]}/{self.patience[m]}' for m in self.monitors)
                print(f'\t EarlyStoppingAND: stop @ epoch {epoch+1} (waits {waits})')
            self.model.stop_training = True
##################################################################################
def CALL_BACKS(base_path,MODE,conf_name):  # Builds the garbage-collection, early-stopping, and checkpoint callbacks used by Keras training.
    import gc
    import os
    from os.path import join
    import tensorflow as tf
    from tensorflow.keras.callbacks import Callback

    class GCGarbageCollectorCallback(Callback):
        def on_epoch_end(self, epoch, logs=None): gc.collect()
        
    metrics = ['loss', 'acc']
#   metrics = ['loss', 'acc', 'cus']
#   metrics = ['loss', 'prec', 'acc', 'rec', 'f1']
#   metrics = ['loss', 'prec', 'acc', 'f1'] # must match the names used in model.fit

    def make_checkpoint(metric, base_path, prePOS, mod_type):
        monitor  = f'val_{metric}'  # Converts each training metric name to its validation counterpart.
        mode     = 'min' if metric == 'loss' or metric == 'cus' else 'max'
#       filepath = join(base_path, prePOS + mod_type + f'_{metric.upper()}.keras')
#       filepath = join(base_path, prePOS + mod_type + f'_{metric.upper()}.weights.h5')
        filepath = base_path / f'{MODE}{conf_name}_{metric.upper()}.weights.h5'
        return GuardedModelCheckpoint(filepath=filepath, monitor=monitor, mode=mode, save_weights_only=True, verbose=1)  # Creates a best-only validation checkpoint for the requested metric.
#   callbacks = [GCGarbageCollectorCallback(),
#   from tensorflow.keras.callbacks import EarlyStopping
#   from tensorflow.keras.callbacks import ReduceLROnPlateau
#   EarlyStopping(monitor='val_cus', mode='min', patience=50, restore_best_weights=True, verbose=1),
#   EarlyStopping(monitor='val_loss'           , patience=50, restore_best_weights=True, verbose=1),
#   ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=4,min_lr=1e-6,verbose=1)
#   ]
    callbacks = [GCGarbageCollectorCallback(),
                 EarlyStoppingAND(monitors  = ['val_loss'],        # ['val_loss'       , 'val_cus'],
                                  modes     = {'val_loss': 'min'}, # {'val_loss': 'min', 'val_cus' :'min'},
                                  patience  = {'val_loss': 30},    # {'val_loss': 15 , 'val_cus' :15},
                                  min_delta = 0.0,verbose = 1),]

    callbacks += [make_checkpoint(m, base_path, MODE, conf_name) for m in metrics]  # Adds one guarded checkpoint callback per selected metric.
#   from tensorflow.keras.callbacks import LearningRateScheduler
#   scheduler = LearningRateScheduler(lambda epoch: 0.0 if epoch < 0 else 1e-2 / (10 + 0.1 * epoch))
#   scheduler = LearningRateScheduler(lambda epoch, lr: 1e-3 if epoch == 0 else lr * 0.9999))
#   scheduler = LearningRateScheduler(lambda epoch, lr: 1e-3 * (0.9999 ** epoch),verbose=1)
#   callbacks += [scheduler]
#   callbacks += [AccuracyGapCallback(threshold=0.02, save_path=join(base_path, prePOS + mod_type + '_OVERFIT.keras'))]
    return callbacks
##################################################################################
import tensorflow as tf
from tensorflow.keras import optimizers as opt


@tf.keras.utils.register_keras_serializable(package='Custom')
class WarmUpThenCosineDecayRestarts(tf.keras.optimizers.schedules.LearningRateSchedule):  # Implements linear warm-up followed by cosine decay with periodic restarts.
    def __init__(
        self,
        initial_learning_rate = 5e-3,
        first_decay_steps     = 5000,
        t_mul                 = 2.0,
        m_mul                 = 0.5,
        alpha                 = 0.001,
        warmup_start_lr       = 1e-5,
        warmup_steps          = 500,
        name='WarmUpThenCosineDecayRestarts',):
        super().__init__()

        self.initial_learning_rate = float(initial_learning_rate)
        self.warmup_start_lr = float(warmup_start_lr)
        self.warmup_steps = int(warmup_steps)
        self.first_decay_steps = int(first_decay_steps)
        self.t_mul = float(t_mul)
        self.m_mul = float(m_mul)
        self.alpha = float(alpha)
        self.name = name

        self.cosine = opt.schedules.CosineDecayRestarts(  # Creates the cosine-restart schedule used after warm-up.
            initial_learning_rate=self.initial_learning_rate,
            first_decay_steps=self.first_decay_steps,
            t_mul=self.t_mul,
            m_mul=self.m_mul,
            alpha=self.alpha,)

    def __call__(self, step):
        with tf.name_scope(self.name):
            step = tf.cast(step, tf.float32)
            warmup_steps = tf.cast(self.warmup_steps, tf.float32)
            warmup_frac  = step / tf.maximum(warmup_steps, 1.0)
            warmup_lr    = (self.warmup_start_lr + warmup_frac * (self.initial_learning_rate - self.warmup_start_lr))
            cosine_step  = tf.maximum(step - warmup_steps, 0.0)
            cosine_lr    = self.cosine(cosine_step)
            return tf.where(step < warmup_steps, warmup_lr, cosine_lr)  # Switches from linear warm-up to cosine decay after the configured warm-up period.

    def get_config(self):
        return {
            'initial_learning_rate': self.initial_learning_rate,
            'warmup_start_lr'      : self.warmup_start_lr,
            'warmup_steps'         : self.warmup_steps,
            'first_decay_steps'    : self.first_decay_steps,
            't_mul'                : self.t_mul,
            'm_mul'                : self.m_mul,
            'alpha'                : self.alpha,
            'name'                 : self.name,}
##################################################################################
def OPT_TYPE(idx=4, steps_per_epoch=64):  # Maps an optimizer index to the configured Keras optimizer and learning-rate schedule.
    import sys
    import tensorflow.keras.optimizers as opt
    
    steps        = max(1, int(steps_per_epoch))
    warmup_steps = steps * 2  # Uses two epochs of optimizer steps for the primary warm-up period.
    decay_steps  = steps * 25  # Sets the first cosine decay cycle to approximately 25 epochs.
    '''
    lr_train = opt.schedules.CosineDecay(
        initial_learning_rate = 1e-5,
        warmup_target         = 1.2e-3,
        warmup_steps          = warmup_steps,
        decay_steps           = decay_steps,
        alpha                 = 0.10,
        name                  = 'training_cosine',
    )
    '''
    lr_train = WarmUpThenCosineDecayRestarts(
        initial_learning_rate = 2e-3,           # Peak learning rate reached after warm-up.
        first_decay_steps     = decay_steps,
        t_mul                 = 2.0,
        m_mul                 = 0.5,
        alpha                 = 0.1,
        warmup_start_lr       = 1e-5,
        warmup_steps          = warmup_steps,
    )
    lr_post = opt.schedules.CosineDecay(
        initial_learning_rate = 6e-4,           # Initial learning rate used by the continuation schedule.
        warmup_target         = 1.2e-3,         # Peak learning rate reached after continuation warm-up.
        warmup_steps          = steps,
        decay_steps           = decay_steps,
        alpha                 = 0.10,           # Final cosine-decay floor is 10% of the peak learning rate.
        name                  = 'post_training_cosine',
    )

    def make_adamw(learning_rate, weight_decay, clipnorm):
        optimizer = opt.AdamW(learning_rate = learning_rate,  # Builds AdamW with decoupled weight decay and global gradient clipping.
                              weight_decay  = weight_decay,
                              beta_1=0.9, beta_2=0.999, epsilon=1e-7, global_clipnorm=clipnorm,)
        optimizer.exclude_from_weight_decay(var_names=['bias', 'beta', 'gamma'])
        return optimizer

    match idx:
        case  0: return opt.Adadelta (learning_rate=0.1, rho=0.95, epsilon=1e-6)
        case  1: return opt.Adafactor()
        case  2: return opt.Adagrad  ()
        case  3: return opt.Adam     (learning_rate=1e-3)
        case  4: return make_adamw   (lr_train, weight_decay=5e-5, clipnorm=2.0)
        case  5: return opt.Adamax   ()
        case  6: return opt.Ftrl     ()
        case  7: return opt.Lion     (learning_rate=1e-4)
        case  8: return opt.Nadam    (learning_rate=1e-3)
        case  9: return opt.RMSprop  (learning_rate=1e-3)
        case 10: return opt.SGD      (learning_rate=1e-4, momentum=0.9, nesterov=True, global_clipnorm=1.0,)
        case 11: return make_adamw   (lr_post, weight_decay=1e-5, clipnorm=1.0)
        case _: sys.exit(f'ValueError: Invalid optimizer index: {idx}')
##################################################################################
def get_valid_groups(channels, requested=8, instance_mode=False):  # Finds the largest valid GroupNorm group count that divides the channel dimension.
    import sys
    if channels is None: sys.exit('ValueError: channels must be known')
    channels = int(channels)
    if channels <= 0: sys.exit('ValueError: channels must be positive')
    if instance_mode: return -1   # Keras GroupNormalization uses one group per channel for instance normalization.

    requested = int(requested)
    if requested < 1: sys.exit('ValueError: requested groups must be >= 1')
    if requested > channels: requested = channels
    if channels % requested == 0: return requested
    for g in range(requested, 0, -1):
        if channels % g == 0: return g
    return 1
##################################################################################
def normed(x, norm='layer', name='def'):
    import sys
    from tensorflow.keras.layers import BatchNormalization
    from tensorflow.keras.layers import GroupNormalization
    from tensorflow.keras.layers import LayerNormalization

    try: from tensorflow.keras.layers import RMSNormalization
    except Exception: RMSNormalization = None

    if norm is not None:  norm = str(norm).lower()
    if norm == 'none': norm = None

    tip = 'float32'
    if norm is  None     : return x
    if norm == 'batch'   : return BatchNormalization(dtype=tip, name=f'{name}_N')(x)
    if norm == 'layer'   : return LayerNormalization(dtype=tip, name=f'{name}_N', axis=-1, epsilon=1e-5)(x)
    if norm == 'instance': return GroupNormalization(dtype=tip, name=f'{name}_N', axis=-1, epsilon=1e-5, groups=-1)(x)
    if norm == 'group':
        C = x.shape[-1]
        G = get_valid_groups(C, requested=8)  # Chooses a valid group count for the current channel dimension.
        print(f'GroupNorm: channels={C}, requested=8, used_groups={G}')
        return GroupNormalization(dtype=tip, name=f'{name}_N', axis=-1, epsilon=1e-5, groups=G)(x)
    if norm == 'rms':
        if RMSNormalization is None:
            sys.exit('ValueError: RMSNormalization not available in this TF/Keras build.')
        return RMSNormalization(dtype=tip, name=f'{name}_N', axis=-1, epsilon=1e-5)(x)

    sys.exit(f'ValueError: Unsupported norm: {norm}')
#    For input (B,H,W,C):
#    Method                  Statistics use batch?   Normalization region
#    BatchNorm               Yes                     per channel over B*H*W
#    LayerNorm axis=-1       No                      per pixel over C
#    LayerNorm axis=[1,2,3]  No                      per sample over H*W*C
#    GroupNorm               No                      per sample, per group over H*W*(C/G)
#    InstanceNorm            No                      per sample, per channel over H*W
##################################################################################
def acted(x, act = 'swish', name='def'):
    import sys
    import tensorflow as tf
    from tensorflow.keras.layers import  LeakyReLU
    from tensorflow.keras.layers import  Activation
    if act is not None and str(act).lower() == 'none': act = None
    
    if   act is None   : return x
    elif act == 'relu' : x = Activation('relu'   , name=f'{name}_A')(x)
    elif act == 'swish': x = Activation('swish'  , name=f'{name}_A')(x)
    elif act == 'sig'  : x = Activation('sigmoid', name=f'{name}_A')(x)
    elif act == 'leaky': x = LeakyReLU(negative_slope = 0.1, name=f'{name}_A')(x)
    else: sys.exit(f'ValueError: Unsupported act: {act}')
    return x
##################################################################################
import tensorflow as tf
@tf.keras.utils.register_keras_serializable()
class LastTimestep(tf.keras.layers.Layer):  # Serializable layer that selects the final timestep of a sequence.
    def call(self, inputs): return inputs[:, -1, :]
    def get_config(self): return super().get_config()
##################################################################################
def combed(x, com = 'pool2D'):
    import sys
    import tensorflow as tf
    from tensorflow.keras.layers import  Flatten
    from tensorflow.keras.layers import  GlobalAveragePooling1D
    from tensorflow.keras.layers import  GlobalAveragePooling2D
    from tensorflow.keras.layers import  GlobalMaxPooling1D
    from tensorflow.keras.layers import  GlobalMaxPooling2D
    from tensorflow.keras.layers import  Concatenate
    # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    if   com == 'flatten' : x = Flatten(name='Flat')(x)
    elif com == 'last'    : x = LastTimestep(name='last_timestep')(x)
    elif com == 'pool2D'  :
        avg_pool = GlobalAveragePooling2D(name='GAP')(x)
        max_pool = GlobalMaxPooling2D    (name='GMP')(x)
        x = Concatenate(name='Flat')([avg_pool, max_pool])
    elif com == 'pool1D'  :
        avg_pool = GlobalAveragePooling1D(name='GAP')(x)
        max_pool = GlobalMaxPooling1D    (name='GMP')(x)
        x = Concatenate(name='Flat')([avg_pool, max_pool])
    else: sys.exit(f'ValueError: Unsupported activation_type: {act}')
    return x
##################################################################################
def dense_block(x, units, name, act = 'swish', norm='layer', drop=None, l2=None, init='he_normal', init_seed=None, pos=50.0, total=100.0):

    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import  Dense
    from tensorflow.keras.layers import  Dropout
    
    is_out    = (name == 'out')
    if is_out:
        norm = None
        act  = 'sig'
        drop = None
        
    if norm is not None and str(norm).lower() == 'none': norm = None
    use_bias = True if (is_out or norm is None) else False  # Disables redundant biases when a normalization layer follows the dense layer.
    
    bias_init = None
    if is_out:
        p = float(pos) / float(total)
        b0 = float(tf.math.log(p / (1.0 - p)))
        bias_init = tf.keras.initializers.Constant(b0)  # Initializes the output bias from the expected positive-class prior.
#   init      = 'random_normal'
    if is_out and init in (None, 'he_normal'): init = 'glorot_normal'

    match str(init).lower():
        case 'zeros'            : kernel_init = tf.keras.initializers.Zeros()
        case 'ones'             : kernel_init = tf.keras.initializers.Ones()
        case 'constant'         : kernel_init = tf.keras.initializers.Constant(0.0)
        case 'random_normal'    : kernel_init = tf.keras.initializers.RandomNormal    (seed=init_seed)
        case 'random_uniform'   : kernel_init = tf.keras.initializers.RandomUniform   (seed=init_seed)
        case 'truncated_normal' : kernel_init = tf.keras.initializers.TruncatedNormal (seed=init_seed)
        case 'variance_scaling' : kernel_init = tf.keras.initializers.VarianceScaling (seed=init_seed)
        case 'glorot_normal'    : kernel_init = tf.keras.initializers.GlorotNormal    (seed=init_seed)
        case 'glorot_uniform'   : kernel_init = tf.keras.initializers.GlorotUniform   (seed=init_seed)
        case 'he_normal'        : kernel_init = tf.keras.initializers.HeNormal        (seed=init_seed)
        case 'he_uniform'       : kernel_init = tf.keras.initializers.HeUniform       (seed=init_seed)
        case 'lecun_normal'     : kernel_init = tf.keras.initializers.LecunNormal     (seed=init_seed)
        case 'lecun_uniform'    : kernel_init = tf.keras.initializers.LecunUniform    (seed=init_seed)
        case 'orthogonal'       : kernel_init = tf.keras.initializers.Orthogonal      (seed=init_seed)
        case 'identity'         : kernel_init = tf.keras.initializers.Identity()
        case _                  : kernel_init = init
    
    if l2 is None:
        kernel_regularizer   = None
        bias_regularizer     = None
        activity_regularizer = None
    else:
        kernel_regularizer   = regularizers.l2(l2)
        bias_regularizer     = regularizers.l2(l2*0.5)
        activity_regularizer = regularizers.l2(l2*0.5)
                    
    x = Dense(  units,
                activation           = None,
                use_bias             = use_bias,
                bias_initializer     = bias_init,
                kernel_initializer   = kernel_init,
                kernel_regularizer   = kernel_regularizer,
                bias_regularizer     = bias_regularizer,
                activity_regularizer = activity_regularizer,
                name                 = f'{name}_D')(x)

    x = normed(x, norm, f'{name}')  # Applies the configured normalization after the linear transformation.
    x = acted (x, act , f'{name}')  # Applies the configured nonlinearity after normalization.
    if drop is not None and drop > 0: x = Dropout(drop, name=f'{name}_drop')(x)
    return x
##################################################################################
def Cbase(use_bias=True, kernel_size=(3, 3), dil=1, dim=2, strides=1, l2=None, kernel_regularizer=None, bias_regularizer=None, activity_regularizer=None,):  # Builds common Conv1D/Conv2D keyword arguments with causal or same padding.
    import sys
    import numpy as np
    from tensorflow.keras import regularizers

    
    if not np.isscalar(dil)    : sys.exit(f'{dil} must be scalar, exiting')
    if not np.isscalar(strides): sys.exit(f'{strides} must be scalar, exiting')

    if dim == 1:
        if np.isscalar(kernel_size): kernel_size = int(kernel_size)
        else:                        kernel_size = int(kernel_size[0])
        dilation_rate = int(dil)
        strides       = int(strides)
        padding       = 'causal'
    elif dim == 2:
        if np.isscalar(kernel_size): kernel_size = (int(kernel_size), int(kernel_size))
        else:
            if len(kernel_size) != 2: sys.exit(f'{kernel_size} must have length 2 for Conv2D, exiting')
            kernel_size = tuple(int(k) for k in kernel_size)
        dilation_rate = (int(dil), int(dil))
        strides = (int(strides), int(strides))
        padding = 'same'
    else: sys.exit(f'dim={dim} is invalid; expected 1 or 2')

    if l2 is None:
        kernel_regularizer   = None
        bias_regularizer     = None
        activity_regularizer = None
    else:
        if kernel_regularizer   is None: kernel_regularizer   = regularizers.l2(l2)
        if bias_regularizer     is None: bias_regularizer     = regularizers.l2(l2*0.1)
        if activity_regularizer is None: activity_regularizer = regularizers.l2(l2*0.1)
        
    return dict(
        activation           = None,
        kernel_initializer   = 'he_normal',
        kernel_size          = kernel_size,
        strides              = strides,
        padding              = padding,
        use_bias             = use_bias,
        dilation_rate        = dilation_rate,
        kernel_regularizer   = kernel_regularizer,
        bias_regularizer     = bias_regularizer,
        activity_regularizer = activity_regularizer,
    )
##################################################################################
def conv_block(x, filters, name='cb', act='swish', norm=None, drop=0, pool=None, dil=1, dim=2, strides=1, kernel_size=(3, 3), l2=None,):
        
    import sys
    from tensorflow.keras.layers import Conv1D, Conv2D
    from tensorflow.keras.layers import Dropout
    from tensorflow.keras.layers import AveragePooling1D, AveragePooling2D
    from tensorflow.keras import regularizers
    
    use_bias = False if norm is not None else True
    if l2 is None:
        kernel_regularizer   = None
        bias_regularizer     = None
        activity_regularizer = None
    else:
        kernel_regularizer   = regularizers.l2(l2)
        bias_regularizer     = regularizers.l2(l2*0.5)
        activity_regularizer = regularizers.l2(l2*0.5)
        
    cargs = Cbase(use_bias             = use_bias,
                  kernel_size          = kernel_size,
                  kernel_regularizer   = kernel_regularizer,
                  bias_regularizer     = bias_regularizer,
                  activity_regularizer = activity_regularizer,
                  dil                  = dil,
                  dim                  = dim,
                  strides              = strides)

    if   dim == 1: x = Conv1D(filters, name=f'{name}_C', **cargs)(x)
    elif dim == 2: x = Conv2D(filters, name=f'{name}_C', **cargs)(x)
    else: sys.exit(f'\t ValueError: dim={dim} is invalid; expected 1 or 2')
    x = normed(x, norm, f'{name}')  # Applies the configured normalization after the linear transformation.
    x = acted (x, act , f'{name}')  # Applies the configured nonlinearity after normalization.
    if drop is not None and drop > 0.0: x = Dropout(drop, name=f'{name}_drop')(x)
    if pool is not None:
        if dim == 1: x = AveragePooling1D(pool_size=pool, strides=pool, name=f'{name}_P')(x)
        else:        x = AveragePooling2D(pool_size=pool, strides=pool, name=f'{name}_P')(x)
    return x
##################################################################################
def tcn_block(x, filters, name, act = 'swish', norm=None, drop=0, dil=1, dim=1, kernel_size=3, l2=None, ):

    import tensorflow as tf
    from tensorflow.keras.layers import  Conv1D
    from tensorflow.keras.layers import  Add
    
    shortcut = x
    if shortcut.shape[-1] is None or int(shortcut.shape[-1]) != filters:
        shortcut = Conv1D(filters=filters, kernel_size=1, padding='causal', use_bias=True, name=f'{name}_S')(shortcut)
        
    x = conv_block(x,filters,name+'C1',act=act ,norm=norm,drop=drop, pool=None, dil=dil, dim=dim, strides=1, kernel_size=kernel_size, l2=l2,)
    x = conv_block(x,filters,name+'C2',act=None,norm=None,drop=None, pool=None, dil=dil, dim=dim, strides=1, kernel_size=kernel_size, l2=l2,)
            
    x = Add(name=f'{name}_add')([shortcut,x])  # Adds the residual connection to the transformed temporal features.
    x = acted (x, act , f'{name}')  # Applies the configured nonlinearity after normalization.
    return x
##################################################################################
##################################################################################
def residual_block(x, filters, name='rb', act='swish', norm=None, drop=0, dil=1, dim=2, strides=1, kernel_size=(3, 3), l2=None, projection=False,):
    from tensorflow.keras import layers

    if dim == 1 and isinstance(kernel_size, tuple):
        kernel_size = kernel_size[0]

    shortcut = x

    x = conv_block(x,filters,f'{name}_1',act=act ,norm=norm, drop=drop, pool=None, dil=dil, dim=dim, strides=strides, kernel_size=kernel_size, l2=l2,)
    x = conv_block(x,filters,f'{name}_2',act=None,norm=norm, drop=0   , pool=None, dil=dil, dim=dim, strides=1      , kernel_size=kernel_size, l2=l2,)

    need_projection = (projection or strides != 1 or shortcut.shape[-1] is None or int(shortcut.shape[-1]) != filters)  # Projects the shortcut whenever shape or channel dimensions differ.

    if need_projection:
        k1 = 1 if dim == 1 else (1, 1)
        shortcut = conv_block(shortcut, filters, f'{name}_S', act=None, norm=norm, drop=0, pool=None, dil=1, dim=dim, strides=strides, kernel_size=k1, l2=l2,)

    x = layers.Add(name=f'{name}_add')([x, shortcut])
    x = acted(x, act, f'{name}_out')
    return x
##################################################################################
def transformer_encoder(x, name, act='swish', norm='layer', key_dim=16, num_heads=8, ff_dim=256, dropout=0.1, l2=None):
    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.layers import MultiHeadAttention
    from tensorflow.keras.layers import Add
    from tensorflow.keras.layers import Dropout
    
    # Attention block with pre-normalization and a residual connection.
    z    = normed(x, norm, f'{name}_N1')
    attn = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout, name=f'{name}_MHA')(z, z)  # Applies self-attention across the input sequence.
    attn = Dropout(dropout, name=f'{name}_AttnDrop')(attn)
    x    = Add(name=f'{name}_Add1')([x, attn])

    # Feed-forward block with pre-normalization and a second residual connection.
    z = normed(x, norm, f'{name}_N2')
    ff = dense_block( z, ff_dim,      name=f'{name}_D1', act=act,  norm=None, drop=dropout, l2=l2)
    ff = dense_block(ff, x.shape[-1], name=f'{name}_D2', act=None, norm=None, drop=None,    l2=l2)
    ff = layers.Dropout(dropout, name=f'{name}_FFDrop')(ff)

    x = layers.Add(name=f'{name}_Add2')([x, ff])

    return x
##################################################################################
def MODEL_GRU(nDIM2, nDIM3, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import  GRU
    from tensorflow.keras.layers import  Dropout
    from tensorflow.keras.layers import  LayerNormalization
    from tensorflow.keras.layers import  Conv1D

    if nDIM3 is None: nDIM3 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5

    inp = tf.keras.Input(shape=(nDIM2, nDIM3), dtype='float32')
    
    x   = Conv1D(32, kernel_size=5, padding='same', activation=act,strides=3,)(inp)
    x   = normed(x, norm, 'LN0')
    x   = Dropout(0.1, name='P0')(x)
    
    x   = GRU(32, return_sequences=True,dropout=0.0, recurrent_dropout=0.0, recurrent_regularizer=regularizers.l2(l2), name='L1')(x)
    x   = normed(x, norm, 'LN1')
    x   = Dropout(0.1, name='P1')(x)
    
    x   = Conv1D(32, kernel_size=5, padding='same', activation=act,strides=2,)(x)
    x   = normed(x, norm, 'LNc')
    x   = Dropout(0.1, name='Pc')(x)

    x   = combed(x, com = 'pool1D')
    
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)

    model = Model(inputs=inp, outputs=x, name = 'MODEL_GRU')
    gc.collect()
    return model
##################################################################################
def MODEL_LSTM_0(nDIM2, nDIM3, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import  LSTM
    from tensorflow.keras.layers import  Dropout
    from tensorflow.keras.layers import  LayerNormalization
    from tensorflow.keras.layers import  Conv1D
    
    if nDIM3 is None: nDIM3 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5

    inp = tf.keras.Input(shape=(nDIM2, nDIM3), dtype='float32')
    
    x   = Conv1D(128, 5, padding='same', activation=act, strides=2, kernel_regularizer=regularizers.l2(l2), name='C01')(inp)
    x   = Conv1D( 64, 3, padding='same', activation=act, strides=2, kernel_regularizer=regularizers.l2(l2), name='C02')(x)

    x   = LSTM(128,return_sequences=True ,dropout=0.0,recurrent_dropout=0.0,recurrent_regularizer=regularizers.l2(l2), name='L1')(x)
    x   = normed(x, norm, 'LN1')
    x   = Dropout(0.05, name='P1')(x)
    
    x   = LSTM(64,return_sequences=True ,dropout=0.0,recurrent_dropout=0.0,recurrent_regularizer=regularizers.l2(l2), name='L1a')(x)
    x   = normed(x, norm, 'LN1a')
    x   = Dropout(0.05, name='P1a')(x)

    x   = LSTM(32,return_sequences=False,dropout=0.0,recurrent_dropout=0.0,recurrent_regularizer=regularizers.l2(l2), name='L2')(x)
    x   = normed(x, 'layer' if norm == 'instance' else norm, 'LN2')
#    x   = dense_block(x, 64, name='O2' , act= act , norm = None, drop = None, l2=None)
    '''
    x   = Conv1D(32, kernel_size=5, padding='same', activation=act,strides=2,)(inp)
    x   = normed(x, norm, 'LN0')
    x   = Dropout(0.1, name='P0')(x)
    
    x   = LSTM(64,return_sequences=True ,dropout=0.0,recurrent_dropout=0.0,recurrent_regularizer=regularizers.l2(l2), name='L1')(x)
    x   = normed(x, norm, 'LN1')
    x   = Dropout(0.1, name='P1')(x)
    
    x   = Conv1D(32, kernel_size=5, padding='same', activation=act,strides=2,)(x)
    x   = normed(x, norm, 'LNc')
    x   = Dropout(0.1, name='Pc')(x)
        
    x   = LSTM(64,return_sequences=False,dropout=0.0,recurrent_dropout=0.0,recurrent_regularizer=regularizers.l2(l2), name='L2')(x)
    x   = normed(x, 'layer' if norm == 'instance' else norm, 'LN2')
    x   = Dropout(0.1, name='P2')(x)
    '''
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)

    model = Model(inputs=inp, outputs=x, name = 'MODEL_LSTM_0')
    gc.collect()
    return model
##################################################################################
def MODEL_LSTM_1(nDIM2, nDIM3, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import  LSTM
    from tensorflow.keras.layers import  Bidirectional
    
    if nDIM3 is None: nDIM3 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    use_bidir = False
    
    inp = tf.keras.Input(shape=(nDIM2, nDIM3), dtype='float32')
    if use_bidir:
        x = Bidirectional(LSTM(16,return_sequences=True ,dropout=0.1,recurrent_dropout=0.1,recurrent_regularizer=regularizers.l2(l2), name='L1'))(inp)
        x = Bidirectional(LSTM( 8,return_sequences=False,dropout=0.1,recurrent_dropout=0.1,recurrent_regularizer=regularizers.l2(l2), name='L2'))(x)
    else:
        x = LSTM(16,return_sequences=True ,dropout=0.1,recurrent_dropout=0.0, recurrent_regularizer=regularizers.l2(l2), name='L1')(inp)
        x = LSTM( 8,return_sequences=False,dropout=0.1,recurrent_dropout=0.0, recurrent_regularizer=regularizers.l2(l2), name='L2')(x)
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)

    model = tf.keras.Model(inputs=inp, outputs=x, name = 'MODEL_LSTM_1')
    gc.collect()
    return model
##################################################################################
def MODEL_DEEP(nDIM2, nDIM3=1, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    
    if nDIM3 is None: nDIM3 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    
    inp = tf.keras.Input(shape=(nDIM2, nDIM3), dtype = 'float32')
    if dim == 1:
        x = combed(inp, com='flatten')
    else:
        x = tf.keras.layers.Conv1D(64, 5, padding='same', activation=act, kernel_regularizer=regularizers.l2(l2), name='C01')(inp)
        x = tf.keras.layers.Conv1D(64, 3, padding='same', activation=act, kernel_regularizer=regularizers.l2(l2), name='C02')(x)
        x = tf.keras.layers.GlobalAveragePooling1D(name='GAP')(x)
        
    x   = dense_block(x,256, name='D01', act=act  , norm = norm, drop = 0.10, l2=l2)
    x   = dense_block(x,128, name='D02', act=act  , norm = norm, drop = 0.10, l2=l2)
    x   = dense_block(x,128, name='D03', act=act  , norm = norm, drop = 0.10, l2=l2)
    x   = dense_block(x, 64, name='D04', act=act  , norm = norm, drop = 0.05, l2=l2)
    x   = dense_block(x, 64, name='D05', act=act  , norm = norm, drop = 0.05, l2=l2)
    x   = dense_block(x, 32, name='D06', act=act  , norm = norm, drop = None, l2=l2)
    x   = dense_block(x, 32, name='D07', act=act  , norm = norm, drop = None, l2=l2)
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)
    
    model = Model(inputs=inp, outputs=x, name = 'MODEL_DEEP')
    gc.collect()
    return model
##################################################################################
def MODEL_TCN(nDIM2, nDIM3, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    
    if nDIM3 is None: nDIM3 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    
    inp = tf.keras.Input(shape=(nDIM2, nDIM3), dtype = 'float32')
    x   = combed(inp, com = 'flatten')
    x   = tcn_block(inp,256, name='T1', act = act, norm = norm, drop = 0.05, dil =  1, dim=1, kernel_size=3, l2=l2)
#   x   = tcn_block(x  ,128, name='T2', act = act, norm = norm, drop = 0.10, dil =  2, dim=1, kernel_size=3, l2=l2)

    x   = combed(x, com = 'pool1D') # flatten last pool1D pool2D
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)

    model = Model(inputs=inp, outputs=x, name = 'TCN')
    gc.collect()
    return model
##################################################################################
def MODEL_TRANS(nDIM2, nDIM3=None, nDIM4=None, act='swish', norm=None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import layers
    from tensorflow.keras import regularizers
    
    l2  = 1e-5
    
    d_model   = 32
    num_heads = 4
    key_dim   = 8
    ff_dim    = 64

    if nDIM3 is None and nDIM4 is None:
        input_shape = (nDIM2,)
        seq_len     = nDIM2
        feat_dim    = 1
        inp         = tf.keras.Input(shape=input_shape, dtype='float32')
        x           = layers.Reshape((seq_len, feat_dim), name='input_1d_to_seq')(inp)

    elif nDIM3 is not None and nDIM4 is None:
        input_shape = (nDIM2, nDIM3)
        seq_len     = nDIM2
        feat_dim    = nDIM3
        inp         = tf.keras.Input(shape=input_shape, dtype='float32')
        x           = inp

    elif nDIM3 is not None and nDIM4 is not None:
        input_shape = (nDIM2, nDIM3, nDIM4)
        seq_len     = nDIM2 * nDIM3
        feat_dim    = nDIM4
        inp         = tf.keras.Input(shape=input_shape, dtype='float32')
        x           = layers.Reshape((seq_len, feat_dim), name='input_3d_to_seq')(inp)

    else:
        raise ValueError('Invalid dimensions. Use MODEL_TRANS(nDIM2), MODEL_TRANS(nDIM2,nDIM3), or MODEL_TRANS(nDIM2,nDIM3,nDIM4).')

    positions = tf.range(start=0, limit=seq_len, delta=1)
    pos_emb   = layers.Embedding(input_dim=seq_len, output_dim=d_model, name='pos_emb')(positions)

    x   = dense_block(x, d_model, name='D1', act=act, norm=norm, drop=None, l2=l2)
    x   = x + pos_emb

    x   = transformer_encoder(x, 'TR1', act=act, norm=norm, key_dim=key_dim, num_heads=num_heads, ff_dim=ff_dim, dropout=0.10, l2=l2)
    x   = transformer_encoder(x, 'TR2', act=act, norm=norm, key_dim=key_dim, num_heads=num_heads, ff_dim=ff_dim, dropout=0.10, l2=l2)

    x   = combed(x, com='pool1D')
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)

    model = Model(inputs=inp, outputs=x, name='TRANS')
    gc.collect()
    return model
    
##################################################################################
def MODEL_CNN_0(nDIM2, nDIM3, nDIM4=1, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    
    print(f'nDIM2: {nDIM2}')
    print(f'nDIM3: {nDIM3}')
    print(f'nDIM4: {nDIM4}')
    
    if nDIM3 is None: nDIM3 = 1
    if nDIM4 is None: nDIM4 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    
    LARGE = (3, 7) if dim == 2 else 7
    SMALL = (3, 3) if dim == 2 else 3
    P1    = (1, 2) if dim == 2 else 2
    P2    = (2, 2) if dim == 2 else 2
    K     = 4

    if dim == 1: inp = tf.keras.Input(shape=(nDIM2, nDIM4), dtype='float32')
    else:        inp = tf.keras.Input(shape=(nDIM2, nDIM3, nDIM4), dtype='float32')

    x = conv_block(inp, 8*K, 'C1', act = act, norm= norm, drop=0.05, pool=P2  , dil=1, dim=dim, strides=1, kernel_size=LARGE, l2=l2)
    x = conv_block(  x,16*K, 'C2', act = act, norm= norm, drop=0.05, pool=P2  , dil=1, dim=dim, strides=1, kernel_size=LARGE, l2=l2)
    x = conv_block(  x,16*K, 'C3', act = act, norm= norm, drop=0.05, pool=None, dil=2, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
    x = conv_block(  x,16*K, 'C4', act = act, norm= norm, drop=0.05, pool=None, dil=4, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
    ######################################################
    if dim == 1: x   = combed(x, com = 'pool1D')
    else:        x   = combed(x, com = 'pool2D')
    
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)
    
    model = Model(inputs=inp, outputs=x, name = 'MODEL_CNN_0')
    gc.collect()
    return model
##################################################################################
def MODEL_CNN_1(nDIM2, nDIM3, nDIM4=1, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    
    print(f'nDIM2: {nDIM2}')
    print(f'nDIM3: {nDIM3}')
    print(f'nDIM4: {nDIM4}')

    if nDIM3 is None: nDIM3 = 1
    if nDIM4 is None: nDIM4 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    
    LARGE = (3, 7) if dim == 2 else 7
    SMALL = (3, 3) if dim == 2 else 3
    P1    = (1, 2) if dim == 2 else 2
    P2    = (2, 2) if dim == 2 else 2
    K     = 1
    
    if dim == 1: inp = tf.keras.Input(shape=(nDIM2, nDIM4), dtype='float32')
    else:        inp = tf.keras.Input(shape=(nDIM2, nDIM3, nDIM4), dtype='float32')
    
    x = conv_block(inp, 8*K, 'C1', act = act, norm= norm, drop=0.1, pool=P2  , dil=1, dim=dim, strides=1, kernel_size=LARGE, l2=l2)
    x = conv_block(  x,16*K, 'C2', act = act, norm= norm, drop=0.1, pool=P2  , dil=1, dim=dim, strides=1, kernel_size=LARGE, l2=l2)
    x = conv_block(  x,16*K, 'C3', act = act, norm= norm, drop=0.1, pool=P2  , dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
    
    if nDIM4 > 1 or nDIM3 > 80 :
        x = conv_block(  x,16*K, 'C4', act = act, norm= norm, drop=None, pool=P2  , dil=2, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
        
    x = conv_block(  x,16*K, 'C5', act = act, norm= None, drop=None, pool=None, dil=4, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
    ######################################################
    if dim == 1: x   = combed(x, com = 'pool1D')
    else:        x   = combed(x, com = 'pool2D')
    
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)
    
    model = Model(inputs=inp, outputs=x, name = 'MODEL_CNN_1')
    gc.collect()
    return model
##################################################################################
def MODEL_RES(nDIM2, nDIM3, nDIM4=1, act='swish', norm=None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import regularizers
    
    print(f'nDIM2: {nDIM2}')
    print(f'nDIM3: {nDIM3}')
    print(f'nDIM4: {nDIM4}')

    if nDIM3 is None: nDIM3 = 1
    if nDIM4 is None: nDIM4 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    
#   use_deep = (nDIM4 > 1) or (nDIM2 >= 128 and nDIM3 >= 80)
    use_deep = (nDIM4 > 1)  # Adds deeper residual stages when the input contains multiple channels.
    
    LARGE = (3, 7) if dim == 2 else 7
    SMALL = (3, 3) if dim == 2 else 3
    P1    = (1, 2) if dim == 2 else 2
    P2    = (2, 2) if dim == 2 else 2
    K     = 4
    STEM  = 16

    if dim == 1: inp = tf.keras.Input(shape=(nDIM2, nDIM4), dtype='float32')
    else:        inp = tf.keras.Input(shape=(nDIM2, nDIM3, nDIM4), dtype='float32')

    x = conv_block  (inp, STEM, name='s00',act=act,norm=norm,drop=0.00,pool=None, dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
    x = residual_block(x,  4*K, name='s11',act=act,norm=norm,drop=0.00,dil=1, dim=dim, strides=2, kernel_size=SMALL, l2=l2, projection=False)
    x = residual_block(x,  8*K, name='s21',act=act,norm=norm,drop=0.10,dil=1, dim=dim, strides=2, kernel_size=SMALL, l2=l2, projection=False)

    if use_deep:
        x = residual_block(x, 16*K,name='s31',act=act,norm=norm,drop=0.10,dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)
        x = residual_block(x, 16*K,name='s41',act=act,norm=norm,drop=0.00,dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)

    if dim == 1: x = combed(x, com='pool1D')
    else:        x = combed(x, com='pool2D')

    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)

    model = Model(inputs=inp, outputs=x, name='MODEL_RES')
    gc.collect()
    return model
##################################################################################
def MODEL_RES18(nDIM2, nDIM3, nDIM4=1, act = 'swish', norm = None):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import layers
    from tensorflow.keras import regularizers
        
    print(f'nDIM2: {nDIM2}')
    print(f'nDIM3: {nDIM3}')
    print(f'nDIM4: {nDIM4}')
    
    if nDIM3 is None: nDIM3 = 1
    if nDIM4 is None: nDIM4 = 1
    dim = 2 if nDIM3>1 else 1  # Selects 2D convolution for matrix/image inputs and 1D convolution otherwise.
    l2  = 1e-5
    
    LARGE = (3, 7) if dim == 2 else 7
    SMALL = (3, 3) if dim == 2 else 3
    P1    = (1, 2) if dim == 2 else 2
    P2    = (2, 2) if dim == 2 else 2
    K     = 2
    
    if dim == 1: inp = tf.keras.Input(shape=(nDIM2, nDIM4), dtype='float32')
    else:        inp = tf.keras.Input(shape=(nDIM2, nDIM3, nDIM4), dtype='float32')
    
    x   = conv_block  (inp, 4*K,name='s00',act=act,norm=norm,drop=0.00,pool=None, dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2)
    x   = residual_block(x, 4*K,name='s11',act=act,norm=norm,drop=0.00,dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)
    x   = residual_block(x, 4*K,name='s12',act=act,norm=norm,drop=0.15,dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)
    x   = residual_block(x, 8*K,name='s21',act=act,norm=norm,drop=0.15,dil=1, dim=dim, strides=2, kernel_size=SMALL, l2=l2, projection=True)
    x   = residual_block(x, 8*K,name='s22',act=act,norm=norm,drop=0.15,dil=1, dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)
    if nDIM4 > 1 or nDIM3 > 80 :
        x   = residual_block(x,16*K,name='s31',act=act,norm=norm,drop=0.15,dil=1,dim=dim, strides=2, kernel_size=SMALL, l2=l2, projection=True)
        x   = residual_block(x,16*K,name='s32',act=act,norm=norm,drop=0.15,dil=1,dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)
        x   = residual_block(x,32*K,name='s41',act=act,norm=norm,drop=0.15,dil=1,dim=dim, strides=2, kernel_size=SMALL, l2=l2, projection=True)
        x   = residual_block(x,32*K,name='s42',act=act,norm=norm,drop=0.00,dil=1,dim=dim, strides=1, kernel_size=SMALL, l2=l2, projection=False)
    ######################################################
    if dim == 1: x   = combed(x, com = 'pool1D')
    else:        x   = combed(x, com = 'pool2D')
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)
    
    model = Model(inputs=inp, outputs=x, name = 'MODEL_RES18')
    gc.collect()
    return model
##################################################################################
def MODEL_VGG(nDIM2, nDIM3, nDIM4=1, act = 'swish'):
    import gc
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras import layers
    from tensorflow.keras.layers import  Conv2D
    from tensorflow.keras.layers import  MaxPooling2D
    from tensorflow.keras.layers import  Flatten
    from tensorflow.keras.layers import  Dense
    from tensorflow.keras.layers import  Dropout
    from tensorflow.keras import regularizers
    
    print(f'nDIM2: {nDIM2}')
    print(f'nDIM3: {nDIM3}')
    print(f'nDIM4: {nDIM4}')
    
    if nDIM3 is None: nDIM3 = 1
    if nDIM4 is None: nDIM4 = 1
    dim        = 2 if nDIM3>1 else 1

    
    LARGE = (3, 7) if dim == 2 else 7
    SMALL = (3, 3) if dim == 2 else 3
    P1    = (1, 2) if dim == 2 else 2
    P2    = (2, 2) if dim == 2 else 2
    K     = 1
    
    if dim == 1: inp = tf.keras.Input(shape=(nDIM2, nDIM4), dtype='float32')
    else:        inp = tf.keras.Input(shape=(nDIM2, nDIM3, nDIM4), dtype='float32')
    
    x   = Conv2D( 16*K,SMALL, activation=act, padding='same', name='b1_c1')(inp)
    x   = Conv2D( 16*K,SMALL, activation=act, padding='same', name='b1_c2')(x)
    x   = MaxPooling2D((2, 2), strides=(2, 2), name='block1_pool')(x)

    x   = Conv2D( 32*K,SMALL, activation=act, padding='same', name='b2_c1')(x)
    x   = Conv2D( 32*K,SMALL, activation=act, padding='same', name='b2_c2')(x)
    x   = MaxPooling2D((2, 2), strides=(2, 2), name='block2_pool')(x)

    x   = Conv2D( 64*K,SMALL, activation=act, padding='same', name='b3_c1')(x)
    x   = Conv2D( 64*K,SMALL, activation=act, padding='same', name='b3_c2')(x)
    x   = Conv2D( 64*K,SMALL, activation=act, padding='same', name='b3_c3')(x)
    x   = MaxPooling2D((2, 2), strides=(2, 2), name='block3_pool')(x)
    
    if nDIM4 > 1 or nDIM3 > 80 :
        x   = Conv2D(128*K,SMALL, activation=act, padding='same', name='b4_c1')(x)
        x   = Conv2D(128*K,SMALL, activation=act, padding='same', name='b4_c2')(x)
        x   = Conv2D(128*K,SMALL, activation=act, padding='same', name='b4_c3')(x)
        x   = MaxPooling2D((2, 2), strides=(2, 2), name='block4_pool')(x)

        x   = Conv2D(128*K,SMALL, activation=act, padding='same', name='b5_c1')(x)
        x   = Conv2D(128*K,SMALL, activation=act, padding='same', name='b5_c2')(x)
        x   = Conv2D(128*K,SMALL, activation=act, padding='same', name='b5_c3')(x)
        x   = MaxPooling2D((2, 2), strides=(2, 2), name='block5_pool')(x)
    ######################################################
    x   = combed(x, com = 'flatten')
    x   = dense_block(x, 32, name='O1' , act= act , norm = None, drop = None, l2=None)
    x   = dense_block(x,  1, name='out', act='sig', norm = None, drop = None, l2=None)
    
    model = Model(inputs=inp, outputs=x, name = 'MODEL_VGG')
    gc.collect()
    return model
##################################################################################
'''
Şablon          Yapı mantığı                                            Artısı                                              Eksisi
AlexNet         Conv + ReLU + Pool + büyük FC katmanlar                 Tarihsel olarak çok önemli, basit                   Parametre fazla, bugün verimsiz
VGG16/VGG19     Çok sayıda ardışık 3x3 conv                             Çok düzenli, anlaşılması kolay                      Ağır, parametre çok, yavaş
ResNet          Residual/skip bağlantılar: x + F(x)                     Derin ağ eğitimi kolay, güçlü temel mimari          Biraz daha karmaşık
DenseNet        Her blok önceki blokların çıktısını concatenate eder    Özellik tekrar kullanımı iyi, gradient akışı güçlü  Bellek kullanımı artabilir
Inception/GoogLeNet   Aynı blokta farklı kernel boyutları paralel       Multi-scale özellik çıkarımı güçlü                  Tasarım daha karmaşık
ResNeXt         ResNet + grouped convolution                            Güçlü performans, verimli olabilir                  Uygulama biraz daha karmaşık
Wide ResNet     Daha derin yerine daha geniş residual bloklar           Eğitim bazen daha stabil                            Parametre artabilir
MobileNet       Depthwise separable convolution                         Hafif, hızlı, mobil için uygun                      En yüksek doğruluk her zaman değil
EfficientNet    Derinlik + genişlik + çözünürlük birlikte dengelenir    Çok verimli, güçlü performans                       Ölçekleme mantığı biraz karmaşık
ShuffleNet      Group conv + channel shuffle                            Çok hafif                                           Büyük modeller kadar güçlü olmayabilir
SqueezeNet      Az parametreli fire modülleri                           Çok küçük model boyutu                              Modern güçlü ağların gerisinde kalabilir
U-Net           Encoder-decoder + skip connection                       Segmentasyonda çok güçlü                            Sınıflama için temel tercih değil
ConvNeXt        Modernize edilmiş saf conv mimarisi                     CNN dünyasında güçlü modern alternatif              Küçük veri için her zaman ideal değil
ViT             Görüntüyü patch’lere bölüp transformer uygular          Büyük veriyle çok güçlü                             Veri ihtiyacı yüksek olabilir
Swin Transformer    Pencere tabanlı hiyerarşik transformer              ViT’ye göre daha pratik ve güçlü                    Mimari daha karmaşık
TCN             Causal/dilated 1D conv ile zaman serisi işleme          Zaman serisinde çok uygun, LSTM’ye iyi alternatif   Görüntü için standart tercih değil
'''



'''
Use case                                Equivalent class
Dense/Conv + ReLU/LeakyReLU/Swish/GELU  tf.keras.initializers.HeNormal
Dense/Conv + ReLU-family                tf.keras.initializers.HeUniform
Dense/Conv + tanh/sigmoid               tf.keras.initializers.GlorotUniform
Dense/Conv + tanh/sigmoid               tf.keras.initializers.GlorotNormal
SELU networks                           tf.keras.initializers.LecunNormal
SELU networks                           tf.keras.initializers.LecunUniform
RNN (recurrent weights)                 tf.keras.initializers.Orthogonal
Custom scaling (deep nets / tuning)     tf.keras.initializers.VarianceScaling
Generic random normal                   tf.keras.initializers.RandomNormal
Generic random uniform                  tf.keras.initializers.RandomUniform
Truncated normal                        tf.keras.initializers.TruncatedNormal
Bias init                               tf.keras.initializers.Zeros
Bias init (rare)                        tf.keras.initializers.Ones
Fixed value                             tf.keras.initializers.Constant
Identity mapping start                  tf.keras.initializers.Identity


                Key params (typical)        Notes
HeNormal        seed=None                   Solid default for your swish.
HeUniform       seed=None                   Same as HeNormal; sometimes slightly steadier.
GlorotUniform   seed=None                   Classic Xavier; common baseline.
GlorotNormal    seed=None                   Normal variant of Xavier.
LecunNormal     seed=None                   Usually pair with AlphaDropout.
LecunUniform    seed=None                   Less common than LeCun normal for SELU.
Orthogonal      gain=1.0,   
                seed=None                   Good for recurrent_initializer in LSTM/GRU.
VarianceScaling scale=1.0,
                mode='fan_in',
                distribution='truncated_normal',
                seed=None                   He/Glorot/LeCun are special cases of this.
RandomNormal    mean=0.0,
                stddev=0.05,
                seed=None                   Use mainly if you know what stddev you want.
RandomUniform   minval=-0.05,
                maxval=0.05, seed=None      Often worse than variance-scaled in deep nets.
TruncatedNormal mean=0.0,
                stddev=0.05,
                seed=None                   Clips tails; sometimes used for stability.
Zeros                                       Standard for biases.
Ones                                        Sometimes for gating biases (careful).
Constant        value=0.0                   Debugging / special architectures.
Identity        gain=1.0                    Only for 2D square matrices.
'''
