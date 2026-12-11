style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
style4  = 'underline bold rgb(255,0,0) on rgb(255,255,0)'
##################################################################################
def START_UP():


    import os
    os.system('clear')  # Clears the terminal before printing startup diagnostics.

    from rich.console import Console
    from rich.text import Text
    console = Console()


    import matplotlib
    #matplotlib.use('Agg', force=True) # Use non-interactive backend | Imports Matplotlib before selecting the runtime display backend.
    #matplotlib.use('macosx')

    try:
        import tkinter
        matplotlib.use('TkAgg')  # Checks whether Tkinter is available before selecting the interactive TkAgg backend.
        msg = f'\t Using TkAgg backend (Tkinter is available).'  # Selects TkAgg when Tkinter is installed.
        console.print(Text(msg,style=style2))
    except (ImportError, ModuleNotFoundError):
        matplotlib.use('macosx')
        msg = f'\t Tkinter not available, using macOS native backend.'  # Falls back to the macOS native backend when Tkinter is unavailable.
        console.print(Text(msg,style=style2))

##################################################################################
##################################################################################
def CONFIG_THREAD():
    import os
    import multiprocessing
    n_cores   = multiprocessing.cpu_count()
    n_threads = max(1, n_cores - 1)  # Detects the number of logical CPU cores available to the process.
    os.environ['OMP_NUM_THREADS']        = str(n_threads)  # Leaves one logical core free while assigning worker-thread capacity.
    os.environ['OPENBLAS_NUM_THREADS']   = str(n_threads)  # Limits OpenMP-based libraries to the selected thread count.
    os.environ['MKL_NUM_THREADS']        = str(n_threads)  # Limits OpenBLAS worker threads to the selected thread count.
    os.environ['VECLIB_MAXIMUM_THREADS'] = str(n_threads)  # Limits Intel MKL worker threads to the selected thread count.
    os.environ['NUMEXPR_NUM_THREADS']    = str(n_threads)  # Limits Apple's Accelerate/vecLib worker threads when that backend is present.
      # Limits NumExpr worker threads to the selected thread count.
    import tables
    from numba import set_num_threads
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg     = '\nfrom CONFIG_THREAD function:'
    console.print(Text(msg,style=style3))
    
    tables.parameters.MAX_BLOSC_THREADS = n_threads  # Applies the same thread limit to PyTables Blosc compression.
    set_num_threads(n_threads)  # Applies the selected thread count to Numba parallel kernels.
   
    msg = f'\t Threads set to {n_threads} (detected {n_cores} cores)'
    console.print(Text(msg,style=style4))
##################################################################################
def CONFIG_TF(SEED=None):
    import os
    import multiprocessing
    
#   os.environ.pop('TF_DETERMINISTIC_OPS', None) # Set TF determinism flag before importing TF
#   os.environ['TF_DETERMINISTIC_OPS'] = '0'   # explicitly allow nondeterminism
#   os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # reduce TF logging noise
    
    import tensorflow as tf  # Suppresses TensorFlow informational logging before TensorFlow is imported.
    from tensorflow.keras import mixed_precision
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg     = f'\nfrom CONFIG_TF function:'
    console.print(Text(msg,style=style3))

    if SEED is not None: tf.random.set_seed(SEED)

    n_cores = multiprocessing.cpu_count()  # Seeds TensorFlow when a deterministic seed is provided.
    n_threads = max(1, n_cores - 1)
    
    msg1 = f'\t TensorFlow version: {tf.__version__}'  # Uses all but one detected CPU core for TensorFlow intra-op work.
    msg2 = f'\t Available GPU devices: {tf.config.list_physical_devices("GPU")}'
    msg3 = f'\t Running WITHOUT XLA...'
    console.print(Text(msg1,style=style2))
    console.print(Text(msg2,style=style2))
    console.print(Text(msg3,style=style2))
            
    tf.config.list_physical_devices('GPU')
    tf.config.optimizer.set_jit(False)  # disable XLA
    tf.config.run_functions_eagerly(False)  # Disables XLA JIT compilation for the current TensorFlow configuration.
    tf.config.threading.set_intra_op_parallelism_threads(n_threads)  # Keeps TensorFlow graph execution enabled instead of global eager execution.
    tf.config.threading.set_inter_op_parallelism_threads(1)  # Controls parallelism inside individual TensorFlow operations.
      # Restricts concurrent TensorFlow operations to a single inter-op thread.
    # Enable dynamic memory allocation (allow_growth=True equivalent)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:  # Queries available TensorFlow GPU devices before configuring memory behavior.
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            msg = f'\t Memory growth enabled for GPU(s)'
            console.print(Text(msg,style=style2))  # Enables on-demand GPU memory allocation instead of reserving all memory at startup.
        except RuntimeError as e:
            msg = f'\t Error enabling memory growth: {e}'
            console.print(Text(msg,style=style2))
    mixed_precision.set_global_policy('float32')
##################################################################################
def CONFIG_RANDOM():  # Forces float32 arithmetic as the global Keras mixed-precision policy.
    import os
    import random
    import numpy      as np

    SEED = 42
#   SEED = int(time.time() * 1000) % 2**32
    random.seed(SEED)       # 1. Python's built-in random | Uses a fixed experiment seed for repeatable pseudo-random behavior.
    np.random.seed(SEED)    # 2. NumPy
    os.environ['PYTHONHASHSEED'] = str(SEED)# 4. Optional (for determinism in certain backends) | Seeds Python's built-in pseudo-random generator.
    os.environ['TF_DETERMINISTIC_OPS'] = '1'  # Enforce op determinism if supported | Seeds NumPy's pseudo-random generator.
    return SEED  # Sets the Python hash seed for deterministic hashing where supported.
################################################################################## | Requests deterministic TensorFlow operations where the backend supports them.
##################################################################################
##################################################################################
