import E_LOSS

##################################################################################
COMMON = {                      # Shared hyperparameter settings applied to every DEEP/CNN run.
    'epochs'        : 200,       # Number of training epochs for each tested combination.
    'nBATCH'        : 512,      # Batch size used during each hyperparameter run.
    'SHUFFLE'       : True,     # Whether training data is shuffled during model.fit.
    'optimizer_idx' : 4,        #AdamW
    'act'           : 'swish',  # Fixed activation function used by all tested structures.
}

##################################################################################
DEEP_STRUCTURES = [  # Structure list tested when MODE == 'DEEP'.
    {
        'structure_name' : 'DEEP_base',                                              # Name written into CSV/params to identify this DEEP structure.
        'dense_units'    : [288, 256, 224, 192, 160, 128, 96, 64],                   # Hidden dense layer sizes for this structure.
        'dense_drops'    : [0.05, 0.05, 0.10, 0.10, 0.15, 0.10, 0.10, 0.05],         # Dropout values matching dense_units.
        'head_units'     : 32,                                                       # Final dense head size before the output layer.
    },

    {
        'structure_name' : 'DEEP_medium',                                            # Name written into CSV/params to identify this DEEP structure.
        'dense_units'    : [256, 224, 192, 160, 128, 96, 64],                        # Hidden dense layer sizes for this structure.
        'dense_drops'    : [0.05, 0.10, 0.10, 0.15, 0.10, 0.10, 0.05],               # Dropout values matching dense_units.
        'head_units'     : 32,                                                       # Final dense head size before the output layer.
    },

    {
        'structure_name' : 'DEEP_small',                                              # Name written into CSV/params to identify this DEEP structure.
        'dense_units'    : [192, 160, 128, 96, 64],                                   # Hidden dense layer sizes for this structure.
        'dense_drops'    : [0.05, 0.10, 0.10, 0.10, 0.05],                            # Dropout values matching dense_units.
        'head_units'     : 32,                                                        # Final dense head size before the output layer.
    },
]

##################################################################################
CNN_STRUCTURES = [  # Structure list tested when MODE == 'CNN'.
    {
        'structure_name' : 'CNN_base',                               # Name written into CSV/params to identify this CNN structure.
        'cnn_K'          : 4,                                        # CNN width multiplier used to scale convolution filter counts.
        'cnn_drops'      : [0.10, 0.10, 0.10, 0.10, 0.10],           # Dropout values for CNN convolution blocks.
        'head_units'     : 32,                                       # Final dense head size before the output layer.
    },

    {
        'structure_name' : 'CNN_small',                              # Name written into CSV/params to identify this CNN structure.
        'cnn_K'          : 3,                                        # CNN width multiplier used to scale convolution filter counts.
        'cnn_drops'      : [0.10, 0.10, 0.15, 0.15, 0.10],           # Dropout values for CNN convolution blocks.
        'head_units'     : 32,                                       # Final dense head size before the output layer.
    },

    {
        'structure_name' : 'CNN_lowdrop',                        # Name written into CSV/params to identify this CNN structure.
        'cnn_K'          : 4,                                    # CNN width multiplier used to scale convolution filter counts.
        'cnn_drops'      : [0.05, 0.10, 0.10, 0.10, 0.05],       # Dropout values for CNN convolution blocks.
        'head_units'     : 32,                                   # Final dense head size before the output layer.
    },
]

##################################################################################
def build_grid(structures):                      # Creates all structure-loss combinations for the selected MODE.
    grid = []                                    # Stores every hyperparameter run configuration.
    loss_names = E_LOSS.get_hyper_loss_names()   # Gets the loss list from E_LOSS.py.

    for structure in structures:         # Loops over each model structure.
        for loss_name in loss_names:     # Combines each structure with each loss function.
            item = {}                    # Creates one run configuration.
            item.update(COMMON)          # Adds shared settings such as epochs, batch size, optimizer, activation.
            item.update(structure)       # Adds structure-specific settings such as dense_units or cnn_K.

            item['loss_name'] = loss_name                                      # Stores which loss function this run will use.
            item['exp_name']  = f"{structure['structure_name']}__{loss_name}"  # Creates readable run name for CSV/logs.

            grid.append(item)  # Adds this structure-loss combination to the full grid.

    return grid  # Returns the complete list of runs.

##################################################################################
def get_param_grid(MODE):     # Returns the correct hyperparameter grid for DEEP or CNN.
    MODE = str(MODE).upper()  # Normalizes MODE value.

    if MODE == 'DEEP':  # If current model is DEEP, use DEEP structures.
        return build_grid(DEEP_STRUCTURES)

    if MODE == 'CNN':  # If current model is CNN, use CNN structures.
        return build_grid(CNN_STRUCTURES)

    return []  # Unsupported modes return no grid.
##################################################################################