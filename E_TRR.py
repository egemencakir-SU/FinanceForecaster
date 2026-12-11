import numpy as np
from numba import njit, prange
##################################################################################
#@njit(cache=True, parallel=True)
@njit(cache=True, parallel=False)
def _predict(X, DATA, preds, NODE_THR, NODE_ID_F, NODE_TYP, NODE_ID_R, NODE_ID_L, parent, UPD, nUPD):  # Predicts only the samples affected by a candidate node update during split search.
    
    for u in prange(nUPD):
        i    = UPD[u]
        idx  = DATA[i]
        cond = False
        while idx != -1:  # Traverses the custom tree until a terminal branch is reached.
            f = NODE_ID_F[idx]
            if NODE_TYP[idx] == 1: cond = X[i, f] >= NODE_THR[idx]
            else:                  cond = X[i, f] <  NODE_THR[idx]
            if cond: idx = NODE_ID_R[idx]
            else:    idx = NODE_ID_L[idx]
        preds[i] = 1 if cond else 0  # Converts the final branch condition into the binary class prediction.
    '''
    nRow  = X.shape[0]
    for i in prange(nRow):
        idx  = DATA[i]
        if idx != parent and parent != -1: continue
        cond = False
        while idx != -1 :
            f = NODE_ID_F[idx]
            if NODE_TYP[idx] == 1: cond = X[i, f] >= NODE_THR[idx]
            else:                  cond = X[i, f] <  NODE_THR[idx]
            if cond: idx = NODE_ID_R[idx]
            else:    idx = NODE_ID_L[idx]
        preds[i] = 1 if cond else 0
    '''
##################################################################################
@njit(cache=True)
def _predict_count(X, DATA, preds, NODE_THR, NODE_ID_F, NODE_TYP, NODE_ID_R, NODE_ID_L, NODE_nL, NODE_nR):  # Runs full-tree prediction while counting samples routed left and right at each node.
    nRow  = X.shape[0]

    NODE_nL[:] = 0  # Resets left-branch sample counters before a complete traversal.
    NODE_nR[:] = 0  # Resets right-branch sample counters before a complete traversal.
    for i in range(nRow):
        idx = 0
        cond = False
        while idx != -1:  # Traverses the custom tree until a terminal branch is reached.
#            DATA[i] = idx
            f = NODE_ID_F[idx]
            if NODE_TYP[idx] == 1: cond = X[i, f] >= NODE_THR[idx]
            else:                  cond = X[i, f] <  NODE_THR[idx]
            if cond:
                NODE_nR[idx] += 1
                idx = NODE_ID_R[idx]
            else:
                NODE_nL[idx] += 1
                idx = NODE_ID_L[idx]
            if idx != -1: DATA[i] = idx
        preds[i] = 1 if cond else 0  # Converts the final branch condition into the binary class prediction.
##################################################################################
class cDTR_Classifier:  # Implements the custom decision-tree classifier used by the Python and C++ cDTR workflows.
    def __init__(self, nNod=16):
        import numpy as np
        
        self.nNod    = nNod
        self.DATA    = None
        self.preds   = None
        self.UPD     = None
        self.X_org   = None
        self.y_org   = None
        self.thr_mat = None
        self.nRow    = 0
        self.nCol    = 0
        self.nSplit  = 0
                
        self.NODE_DEPTH = np.full(self.nNod,  0, dtype=np.int32)
        self.NODE_ID_P  = np.full(self.nNod, -1, dtype=np.int32)
        self.NODE_ID_L  = np.full(self.nNod, -1, dtype=np.int32)
        self.NODE_ID_R  = np.full(self.nNod, -1, dtype=np.int32)
        self.NODE_ID_F  = np.full(self.nNod, -1, dtype=np.int32)  # Stores the feature index selected by each tree node.
        self.NODE_TYP   = np.full(self.nNod,  1, dtype=np.int32)
        self.NODE_THR   = np.full(self.nNod,0.0, dtype=float)  # Stores the split threshold selected by each tree node.
        self.NODE_SCR   = np.full(self.nNod,0.0, dtype=float)
        self.NODE_nL    = np.full(self.nNod,  0, dtype=np.int32)
        self.NODE_nR    = np.full(self.nNod,  0, dtype=np.int32)
        
        self.BEST_DEPTH = np.full(self.nNod,  0, dtype=np.int32)
        self.BEST_ID_P  = -1
        self.BEST_ID_L  = -1
        self.BEST_ID_R  = -1
        self.BEST_ID_F  = -1
        self.BEST_TYPE  = 1
        self.BEST_THR   = 0.0
        self.BEST_SCR   = -float('inf')
        self.BEST_nL    = 0
        self.BEST_nR    = 0
    #-----------------------------------------------------------------------------
    def fit(self, _X, _y):  # Fits the custom tree by greedily adding the highest-scoring split node at each iteration.
        import numpy as np
        
        self.nRow    = _X.shape[0]
        self.nCol    = _X.shape[1]
        self.X_org   = np.array(_X, dtype=np.float32, copy=True)  # Stores an internal float32 copy of the training features.
        self.y_org   = np.array(_y, dtype=np.int32  , copy=True)
        self.DATA    = np.full(self.nRow, 0, dtype=np.int32)
        self.preds   = np.full(self.nRow, 0, dtype=np.int32)
        self.UPD     = np.full(self.nRow, 0, dtype=np.int32)
        
        split_step   = 50  # Subsamples sorted feature values when constructing candidate thresholds.
        split_pos    = np.arange(0, self.nRow - 1, split_step, dtype=np.int32)
        self.nSplit  = len(split_pos)
        self.thr_mat = np.empty((self.nCol, self.nSplit), dtype=np.float32)

        for F_id in range(self.nCol):
            x_sorted      = np.sort(self.X_org[:, F_id], kind='mergesort')
            self.thr_mat[F_id] = np.round((x_sorted[split_pos] + x_sorted[split_pos + 1]) / 2.0, 3)  # Builds midpoint thresholds from ordered feature values.
            
        for i in range(self.nNod): self.add_NODE(i)  # Greedily adds the configured number of nodes to the tree.
        
        from E_TRR_visualize import visualize_tree, calc_depth
        calc_depth(self)
        visualize_tree(self, node_w=0.4, node_h=0.6, figsize=(16, 12), precision=2, save_file='tree.png')
    #-----------------------------------------------------------------------------
    def add_NODE(self, cand_idx):  # Searches all valid parent, side, feature, threshold, and split-direction combinations for one new node.
        from sklearn.metrics import accuracy_score
        
        NO_BEST    = True;
        BEST_idx_L = -1
        BEST_idx_R = -1
        BEST_idx_P = -1
        thr_mat    = self.thr_mat
        nRow       = self.nRow
        nCol       = self.nCol
        X          = self.X_org
        y          = self.y_org
        NODE_DEPTH = self.NODE_DEPTH
        NODE_ID_P  = self.NODE_ID_P
        NODE_ID_L  = self.NODE_ID_L
        NODE_ID_R  = self.NODE_ID_R
        NODE_ID_F  = self.NODE_ID_F
        NODE_TYP   = self.NODE_TYP
        NODE_THR   = self.NODE_THR
        NODE_SCR   = self.NODE_SCR
        NODE_nL    = self.NODE_nL
        NODE_nR    = self.NODE_nR
        DATA       = self.DATA
        preds      = self.preds
        UPD        = self.UPD
        nUPD       = 0
        scr_B      = -float('inf')
        scr_S      = -float('inf')
        
        for i in range(cand_idx+1):
            if i >0 and i==cand_idx: break
            preds_tmp  = preds.copy()
            
            ORG_idx_L   = NODE_ID_L[i]
            ORG_idx_R   = NODE_ID_R[i]

            has_empty_L = ORG_idx_L == -1
            has_empty_R = ORG_idx_R == -1
            KON         = (has_empty_L, has_empty_R)
            if not (KON[0] or KON[1]) : continue
            
            parent      = -1
            used        = np.zeros(nCol, dtype=bool)  # Tracks features already used along the current ancestor path.
            if cand_idx == 0: parent=-1
            else:
                if (has_empty_L or has_empty_R):
                    parent = i
                    idx    = i
                    while idx >= 0:
                        id = NODE_ID_F[idx]
                        if id >= 0: used[id] = True
                        idx = NODE_ID_P[idx]
    
            nUPD      = 0
            for u in range(nRow):
                if (parent != -1 and DATA[u] != parent): continue  # Restricts candidate evaluation to samples currently reaching the selected parent node.
                UPD[nUPD] = u
                nUPD     += 1
 
            for side in range(2):
                if not KON[side]: continue

                P_idxL = cand_idx if (side == 0 and parent == i) else ORG_idx_L
                P_idxR = cand_idx if (side == 1 and parent == i) else ORG_idx_R

                NODE_ID_L[i] = P_idxL
                NODE_ID_R[i] = P_idxR
                #-----------------------
                for F_id in range(nCol):
                    if used[F_id]: continue  # Skips features already used along the branch path.

                    NODE_DEPTH[cand_idx] = cand_idx
                    NODE_ID_P [cand_idx] = parent
                    NODE_ID_L [cand_idx] = -1
                    NODE_ID_R [cand_idx] = -1
                    NODE_ID_F [cand_idx] = F_id
                    NODE_TYP  [cand_idx] = 1
                    NODE_SCR  [cand_idx] = 0.0
                    
                    for s in range(self.nSplit):
                        NODE_THR[cand_idx] = thr_mat[F_id, s]  # Tests one precomputed threshold for the current feature.

                        NODE_TYP[cand_idx] = 1
                        _predict(X, DATA, preds_tmp, NODE_THR, NODE_ID_F, NODE_TYP, NODE_ID_R, NODE_ID_L, parent, UPD, nUPD)
                        scr_B = np.round(100 * accuracy_score(y,preds_tmp), 3)  # Scores the greater-than split orientation by full training accuracy.
                    
                        NODE_TYP[cand_idx] = 0
                        _predict(X, DATA, preds_tmp, NODE_THR, NODE_ID_F, NODE_TYP, NODE_ID_R, NODE_ID_L, parent, UPD, nUPD)
                        scr_S = np.round(100 * accuracy_score(y,preds_tmp), 3)  # Scores the less-than split orientation by full training accuracy.
                        
                        if scr_S > scr_B:
                            NODE_SCR[cand_idx] = scr_S
                            NODE_TYP[cand_idx] = 0
                        else:
                            NODE_SCR[cand_idx] = scr_B
                            NODE_TYP[cand_idx] = 1

                        if NODE_SCR[cand_idx] > self.BEST_SCR:  # Keeps the globally best split candidate found for the new node.
                            self.COPY_i_to_BEST(cand_idx)
                            
                            NO_BEST     = False
                            BEST_idx_P  = parent
                            BEST_idx_L  = P_idxL
                            BEST_idx_R  = P_idxR
                #-----------------------
                NODE_ID_L[i] = ORG_idx_L
                NODE_ID_R[i] = ORG_idx_R
#
                if i == cand_idx: break
                
        if NO_BEST: raise RuntimeError('No valid split candidate found')
        
        self.COPY_BEST_to_i(cand_idx)  # Commits the best candidate parameters to the actual node slot.
        if BEST_idx_P >= 0:
            NODE_ID_L[BEST_idx_P] = BEST_idx_L
            NODE_ID_R[BEST_idx_P] = BEST_idx_R

        _predict_count(X, DATA, preds, NODE_THR, NODE_ID_F, NODE_TYP, NODE_ID_R, NODE_ID_L, NODE_nL, NODE_nR)  # Refreshes predictions, node assignments, and branch counts after adding the node.
        self.PRINT_I(cand_idx)
    #-----------------------------------------------------------------------------
    def predict(self, X):  # Runs full-tree inference for an arbitrary feature matrix.
        nRow  = X.shape[0]
        DATA  = np.zeros(nRow, dtype=np.int32)
        preds = np.zeros(nRow, dtype=np.int32)

        NODE_THR   = self.NODE_THR
        NODE_ID_F  = self.NODE_ID_F
        NODE_TYP   = self.NODE_TYP
        NODE_ID_R  = self.NODE_ID_R
        NODE_ID_L  = self.NODE_ID_L
        NODE_nL    = self.NODE_nL
        NODE_nR    = self.NODE_nR
        _predict_count(X, DATA, preds, NODE_THR, NODE_ID_F, NODE_TYP, NODE_ID_R, NODE_ID_L, NODE_nL, NODE_nR)  # Refreshes predictions, node assignments, and branch counts after adding the node.
        return preds
    #-----------------------------------------------------------------------------
    def COPY_i_to_BEST(self,i=0):  # Copies one candidate node into the temporary best-candidate state.
        self.BEST_DEPTH = self.NODE_DEPTH[i]
        self.BEST_ID_P  = self.NODE_ID_P [i]
        self.BEST_ID_L  = self.NODE_ID_L [i]
        self.BEST_ID_R  = self.NODE_ID_R [i]
        self.BEST_ID_F  = self.NODE_ID_F [i]
        self.BEST_THR   = self.NODE_THR  [i]
        self.BEST_TYP   = self.NODE_TYP  [i]
        self.BEST_SCR   = self.NODE_SCR  [i]
        self.BEST_nL    = self.NODE_nL   [i]
        self.BEST_nR    = self.NODE_nR   [i]
    #-----------------------------------------------------------------------------
    def COPY_BEST_to_i(self,i=0):  # Restores the stored best-candidate state into a concrete tree node.
        self.NODE_DEPTH[i] = self.BEST_DEPTH
        self.NODE_ID_P [i] = self.BEST_ID_P
        self.NODE_ID_L [i] = self.BEST_ID_L
        self.NODE_ID_R [i] = self.BEST_ID_R
        self.NODE_ID_F [i] = self.BEST_ID_F
        self.NODE_THR  [i] = self.BEST_THR
        self.NODE_TYP  [i] = self.BEST_TYP
        self.NODE_SCR  [i] = self.BEST_SCR
        self.NODE_nL   [i] = self.BEST_nL
        self.NODE_nR   [i] = self.BEST_nR
    #-----------------------------------------------------------------------------
    def PRINT(self,DEPTH=0, ID_P=-1, ID_L=-1, ID_R=-1, ID_F=-1, THR=0.0, TYP=1, SCR=-float('inf'), nL=0, nR=0):
        msg = (f'DEPTH:{DEPTH:3d}'
               f'  ID_P:{ID_P:>3d}'
               f'  ID_L:{ID_L:>3d}'
               f'  ID_R:{ID_R:>3d}'
               f'  ID_F:{ID_F:3d}'
               f'  THR :{THR:8.3f}'
               f'  TYP :{TYP:1d}'
               f'  SCR :{SCR:7.3f}'
               f'  nL  :{nL:5d}'
               f'  nR  :{nR:5d}')
        print(msg)
    #-----------------------------------------------------------------------------
    def PRINT_I(self,i):
        DEPTH = self.NODE_DEPTH[i]
        ID_P  = self.NODE_ID_P[i]
        ID_L  = self.NODE_ID_L[i]
        ID_R  = self.NODE_ID_R[i]
        ID_F  = self.NODE_ID_F[i]
        THR   = self.NODE_THR[i]
        TYP   = self.NODE_TYP[i]
        SCR   = self.NODE_SCR[i]
        nL    = self.NODE_nL[i]
        nR    = self.NODE_nR[i]
        
        self.PRINT(DEPTH, ID_P, ID_L, ID_R, ID_F, THR, TYP, SCR, nL, nR)
    #-----------------------------------------------------------------------------
    def INFO(self):
        print('******************************')
        for i in range(self.nNod): self.PRINT_I(i)
    #-----------------------------------------------------------------------------
    def save(self, file):  # Serializes the custom tree node arrays to a compact CSV representation.
        import numpy as np

        header = 'NODE_DEPTH,NODE_ID_P,NODE_ID_L,NODE_ID_R,NODE_ID_F,NODE_TYP,NODE_THR'
        DATA   = np.column_stack((self.NODE_DEPTH,
                                  self.NODE_ID_P,
                                  self.NODE_ID_L,
                                  self.NODE_ID_R,
                                  self.NODE_ID_F,
                                  self.NODE_TYP,
                                  self.NODE_THR))

        np.savetxt(file, DATA, delimiter=',', header=header, comments='', fmt=['%d','%d','%d','%d','%d','%d','%.17g'])
    #-----------------------------------------------------------------------------
    @classmethod
    def load(cls, file):  # Reconstructs a saved custom decision tree from its CSV node table.
        import re
        import numpy as np

        rows = []
        with open(file, "r") as f:
            next(f)
            for line_no, line in enumerate(f, start=2):
                line = line.strip()

                if not line: continue

                line = re.sub(r"[, \t]+", " ", line)
                vals = line.split()
                if len(vals) != 7: raise ValueError(f'Line {line_no}: expected 7 columns, got {len(vals)}')
                rows.append([float(x) for x in vals])

        if not rows: raise ValueError("File contains no data rows")

        DATA = np.asarray(rows, dtype=float)
        DTR  = cls(nNod=DATA.shape[0])  # Creates a classifier with exactly the number of serialized nodes.

        DTR.NODE_DEPTH[:] = DATA[:, 0].astype(np.int32)
        DTR.NODE_ID_P [:] = DATA[:, 1].astype(np.int32)
        DTR.NODE_ID_L [:] = DATA[:, 2].astype(np.int32)
        DTR.NODE_ID_R [:] = DATA[:, 3].astype(np.int32)
        DTR.NODE_ID_F [:] = DATA[:, 4].astype(np.int32)
        DTR.NODE_TYP  [:] = DATA[:, 5].astype(np.int32)
        DTR.NODE_THR  [:] = DATA[:, 6]

        return DTR
    #-----------------------------------------------------------------------------
