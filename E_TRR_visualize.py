import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
##################################################################################
def calc_NODE_DEPTH(DTR, root=None, overwrite=True):  # Computes node depth from parent/child topology and optionally writes it back to the tree.
    nNod  = int(DTR.nNod)
    ID_P  = np.asarray(DTR.NODE_ID_P)
    ID_L  = np.asarray(DTR.NODE_ID_L)
    ID_R  = np.asarray(DTR.NODE_ID_R)
    DEPTH = np.full(nNod, -1, dtype=np.int32)

    if root is None:
        roots = np.where(ID_P[:nNod] == -1)[0]  # Identifies root candidates as nodes with no parent.
        if len(roots) == 0: raise RuntimeError('No root node found: NODE_ID_P has no -1 value')
        root = int(roots[0])

    stack = [(int(root), 0)]
    seen  = set()

    while stack:
        idx, dep = stack.pop()
        if idx < 0 or idx >= nNod: continue
        if idx in seen: raise RuntimeError(f'Cycle detected while calculating depth at node {idx}')  # Rejects cyclic node graphs that cannot represent a valid tree.
        seen.add(idx)
        DEPTH[idx] = dep

        R = int(ID_R[idx])
        L = int(ID_L[idx])
        if R >= 0: stack.append((R, dep + 1))
        if L >= 0: stack.append((L, dep + 1))

    if overwrite: DTR.NODE_DEPTH[:] = DEPTH
    return DEPTH
##################################################################################
def _tree_positions(DTR, root=0):  # Assigns 2D plotting coordinates using recursive in-order traversal of the tree.
    ID_L  = np.asarray(DTR.NODE_ID_L)
    ID_R  = np.asarray(DTR.NODE_ID_R)
    DEPTH = np.asarray(DTR.NODE_DEPTH)

    pos      = {}
    next_x   = [0.0]
    visiting = set()

    def walk(idx):
        if idx < 0: return None
        if idx in visiting: raise RuntimeError(f'Cycle detected while placing node {idx}')
        visiting.add(idx)

        L  = int(ID_L[idx])
        R  = int(ID_R[idx])
        lx = walk(L) if L >= 0 else None
        rx = walk(R) if R >= 0 else None

        if lx is None and rx is None:
            x = next_x[0]  # Places leaf nodes sequentially along the horizontal axis.
            next_x[0] += 1.0
        elif lx is None: x = rx - 0.5
        elif rx is None: x = lx + 0.5
        else: x = (lx + rx) / 2.0  # Centers an internal node between its left and right subtrees.

        y = -float(DEPTH[idx])
        pos[int(idx)] = (x, y)
        visiting.remove(idx)
        return x

    walk(int(root))
    return pos
##################################################################################
def _node_label(DTR, idx, precision=3):  # Builds the multiline diagnostic label displayed inside each plotted node.
    ID_P = int(DTR.NODE_ID_P[idx])
    ID_L = int(DTR.NODE_ID_L[idx])
    ID_R = int(DTR.NODE_ID_R[idx])
    ID_F = int(DTR.NODE_ID_F[idx])
    TYP  = int(DTR.NODE_TYP [idx])
    THR  = float(DTR.NODE_THR[idx])

    DEPTH = int(DTR.NODE_DEPTH[idx])
    SCR   = float(DTR.NODE_SCR[idx]) if hasattr(DTR, 'NODE_SCR') else np.nan
    nL    = int(DTR.NODE_nL [idx]) if hasattr(DTR, 'NODE_nL')  else -1
    nR    = int(DTR.NODE_nR [idx]) if hasattr(DTR, 'NODE_nR')  else -1

    typ_s = 'B' if TYP == 1 else 'S'
    op_s  = '>=' if TYP == 1 else '<'
    thr_s = f'{THR:.{precision}f}'
    scr_s = f'{SCR:.{precision}f}' if np.isfinite(SCR) else 'nan'

    return (f'idx: {idx}\n'
            f'depth: {DEPTH}\n'
            f'F_id: {ID_F}\n'
            f'thr: {thr_s}\n'
            f'type: {typ_s}\n'
            f'x[{ID_F}] {op_s} {thr_s}\n'
            f'scr: {scr_s}\n'
            f'nL: {nL}   nR: {nR}\n'
            f'L: {ID_L if ID_L >= 0 else None}   R: {ID_R if ID_R >= 0 else None}\n'
            f'P: {ID_P}')
##################################################################################
def visualize_DTR(DTR, root=None, figsize=(16, 9), node_w=1.9, node_h=0.92,  # Renders the custom decision-tree topology with branch labels and node statistics.
                  precision=3, title='Decision Tree Structure', save_file=None,
                  show=True, overwrite_depth=True):
    '''

    DTR : cDTR_Classifier-like object Object with NODE_* arrays.
    root : int | None Root node index. If None, first NODE_ID_P == -1 is used.
    save_file : str | None If given, figure is saved to this path.
    show : bool If True, calls plt.show().
    overwrite_depth : bool If True, recalculates and overwrites DTR.NODE_DEPTH before plotting.
    '''
    nNod = int(DTR.nNod)
    if root is None:
        roots = np.where(np.asarray(DTR.NODE_ID_P[:nNod]) == -1)[0]
        if len(roots) == 0: raise RuntimeError('No root node found: NODE_ID_P has no -1 value')
        root = int(roots[0])

    calc_NODE_DEPTH(DTR, root=root, overwrite=overwrite_depth)  # Recomputes consistent depth values before layout.
    pos = _tree_positions(DTR, root=root)  # Computes plotting coordinates for every node reachable from the selected root.

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, fontsize=20)
    ax.axis('off')

    ID_L = np.asarray(DTR.NODE_ID_L)
    ID_R = np.asarray(DTR.NODE_ID_R)

    # Draw edges before node boxes so branch lines remain behind the nodes.
    for idx, (x0, y0) in pos.items():
        for side, child, color in (('L', int(ID_L[idx]), 'C0'), ('R', int(ID_R[idx]), 'C2')):
            if child < 0 or child not in pos: continue
            x1, y1 = pos[child]
            ax.plot([x0, x1], [y0, y1], linewidth=1.8, color=color, alpha=0.95)  # Draws the connection from a parent node to one child.
            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            ax.text(mx, my, side, ha='center', va='center', fontsize=13,
                    bbox=dict(boxstyle='round,pad=0.2', fc='C0', ec='black', alpha=0.85))

    # Draw one labeled rounded box for each reachable tree node.
    for idx, (x, y) in pos.items():
        patch = FancyBboxPatch((x - node_w / 2.0, y - node_h / 2.0), node_w, node_h,  # Creates the rounded rectangle representing one decision node.
                               boxstyle='round,pad=0.03', fc='C0', ec='black',
                               lw=1.5, alpha=0.85)
        ax.add_patch(patch)
        ax.text(x, y, _node_label(DTR, idx, precision=precision),
                ha='center', va='center', fontsize=9, linespacing=0.9)

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    if xs and ys:
        ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
        ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)

    fig.tight_layout()
    if save_file is not None: fig.savefig(save_file, dpi=150, bbox_inches='tight')
    if show: plt.show()
    return fig, ax


# Backward-compatible aliases retained for existing cDTR callers.
calc_depth     = calc_NODE_DEPTH
visualize_tree = visualize_DTR
##################################################################################
