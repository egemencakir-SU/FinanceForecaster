import time

param_base_XGB = {
    'objective'          : 'binary:logistic',
    'eval_metric'        : ['auc', 'logloss'],
    'tree_method'        : 'hist',
    'random_state'       : int(time.time() * 1000) % 2**32,
    'verbosity'          : 0
}
param_grid_XGB = [{
    'learning_rate'      : 0.005,
    'max_bin'            : 4,
    'max_leaves'         : 128,
    'max_depth'          : 8,
    'min_child_weight'   : 8.0,
    'subsample'          : 0.70,
    'colsample_bytree'   : 0.70,
    'colsample_bylevel'  : 0.70,
    'colsample_bynode'   : 0.70,
    'gamma'              : 3.0,
    'reg_alpha'          : 1.0,
    'reg_lambda'         : 5.0,
    'scale_pos_weight'   : 1.0,
    'grow_policy'        : 'lossguide'
},{
    'learning_rate'      : 0.005,
    'max_bin'            : 4,
    'max_leaves'         : 128,
    'max_depth'          : 8,
    'min_child_weight'   : 8.0,
    'subsample'          : 0.72,
    'colsample_bytree'   : 0.70,
    'colsample_bylevel'  : 0.70,
    'colsample_bynode'   : 0.70,
    'gamma'              : 3.0,
    'reg_alpha'          : 1.0,
    'reg_lambda'         : 5.0,
    'scale_pos_weight'   : 1.0,
    'grow_policy'        : 'lossguide'
},]
##################################################################################
#   Logloss  Accuracy AUC F1 Precision Recall BalancedAccuracy MCC BrierScore
param_base_CAT = {
    'iterations'              : 10000,
    'od_type'                 : 'Iter',
    'od_wait'                 : 700,
    'use_best_model'          : True,
    'best_model_min_trees'    : 50, # 300
    'learning_rate'           : 0.01,
    'leaf_estimation_method'  : 'Newton',
    'fold_permutation_block'  : 1,
    'boosting_type'           : 'Plain',
    'auto_class_weights'      : 'None',
    'grow_policy'             : 'Lossguide',
    'loss_function'           : None,
    'eval_metric'             : 'AUC',
    'custom_metric'           : ['AUC', 'Recall', 'Accuracy', 'Logloss'],
    'bootstrap_type'          : 'Bernoulli',
    'sampling_unit'           : 'Object',
    'task_type'               : 'CPU',
    'thread_count'            : -1,
    'allow_writing_files'     : False,
}
param_grid_CAT = [{
    'depth'              : 12,
    'l2_leaf_reg'        : 300.0,
    'min_data_in_leaf'   : 200,
    'max_leaves'         : 64,
    'border_count'       : 64,
    'random_strength'    : 1.5,
    'rsm'                : 0.70,
    'subsample'          : 0.75,
    'eval_metric'        : 'AUC'
},{
    'depth'              : 12,
    'l2_leaf_reg'        : 300.0,
    'min_data_in_leaf'   : 200,
    'max_leaves'         : 64,
    'border_count'       : 64,
    'random_strength'    : 1.0,
    'rsm'                : 0.70,
    'subsample'          : 0.75,
    'eval_metric'        : 'AUC'
},]
##################################################################################
param_base_LGB = {
    'objective'          : 'binary',
    'metric'             : ['auc', 'binary_logloss'],
    'boosting_type'      : 'gbdt',
    'learning_rate'      : 0.005,
    'verbosity'          : -1,
    'seed'               : int(time.time() * 1000) % 2**32,
    'num_threads'        : -1,
    'force_col_wise'     : True,
}
param_grid_LGB = [{
    'num_leaves'        : 31,
    'max_depth'         : 6,
    'min_data_in_leaf'  : 575,
    'feature_fraction'  : 0.55,
    'bagging_fraction'  : 0.72,
    'bagging_freq'      : 1,
    'lambda_l1'         : 3.0,
    'lambda_l2'         : 25.0,
    'min_gain_to_split' : 6.0,
    'max_bin'           : 32,
    'scale_pos_weight'  : 1.0
},{
    'num_leaves'        : 31,
    'max_depth'         : 6,
    'min_data_in_leaf'  : 625,
    'feature_fraction'  : 0.55,
    'bagging_fraction'  : 0.72,
    'bagging_freq'      : 1,
    'lambda_l1'         : 3.0,
    'lambda_l2'         : 25.0,
    'min_gain_to_split' : 6.0,
    'max_bin'           : 32,
    'scale_pos_weight'  : 1.0
},]
##################################################################################
param_grid_RFT = [{
    'n_estimators'      : 800,
    'criterion'         : 'gini',
    'max_depth'         : 8,
    'min_samples_split' : 80,
    'min_samples_leaf'  : 80,
    'max_features'      : 'log2',
    'bootstrap'         : True,
    'class_weight'      : None
},{
    'n_estimators'      : 800,
    'criterion'         : 'gini',
    'max_depth'         : 10,
    'min_samples_split' : 60,
    'min_samples_leaf'  : 60,
    'max_features'      : 'log2',
    'bootstrap'         : True,
    'class_weight'      : None
},]
##################################################################################
param_grid_ADA = [{
    'n_estimators'      : 100,
    'learning_rate'     : 0.1,
},{
    'n_estimators'      : 80,
    'learning_rate'     : 0.05,
},]
##################################################################################
param_grid_ADA_DTR = [{
    'criterion'         : 'gini',
    'splitter'          : 'best',
    'max_depth'         : 2,
    'min_samples_leaf'  : 200,
    'min_samples_split' : 300,
    'max_features'      : 'sqrt',
    'class_weight'      : None,
    'ccp_alpha'         : 0.0
},{
    'criterion'         : 'gini',
    'splitter'          : 'best',
    'max_depth'         : 2,
    'min_samples_leaf'  : 250,
    'min_samples_split' : 300,
    'max_features'      : 'sqrt',
    'class_weight'      : None,
    'ccp_alpha'         : 0.0
},]
##################################################################################
param_grid_DTR = [{
    'criterion'         : 'gini',
    'splitter'          : 'best',
    'max_depth'         : 3,
    'min_samples_split' : 200,
    'min_samples_leaf'  : 100,
    'max_features'      : None,
    'class_weight'      : None,
    'ccp_alpha'         : 0.0
},{
    'criterion'         : 'gini',
    'splitter'          : 'best',
    'max_depth'         : 4,
    'min_samples_split' : 200,
    'min_samples_leaf'  : 100,
    'max_features'      : None,
    'class_weight'      : None,
    'ccp_alpha'         : 0.0
},]
##################################################################################
