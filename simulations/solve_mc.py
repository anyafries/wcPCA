import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from math import sqrt

def compute_objective(Us, V, observed_entries, observed_indices, type='wc'):
    """Computes the reconstruction error based on the chosen framework."""
    num_e = len(Us)
    errors = []
    nrow_pool = 0
    
    for s in range(num_e):
        nrow_s = Us[s].shape[0]
        nrow_pool += nrow_s
        rows, cols = observed_indices[s]
        
        # Reconstruct only the observed entries to save memory/compute
        recon = (Us[s] @ V.T)[rows, cols]
        diff = recon - observed_entries[s]
        
        if type == 'wc':
            # Frobenius norm of the difference scaled by sqrt(rows)
            errors.append(np.linalg.norm(diff) / sqrt(nrow_s))
        elif type == 'pool':
            # Keep raw differences to compute the global norm later
            errors.append(diff)
            
    if type == 'wc':
        return np.max(errors)
    elif type == 'pool':
        all_diffs = np.concatenate(errors)
        return np.linalg.norm(all_diffs) / sqrt(nrow_pool)
    

def init_U_svd_simple(observed_entries, observed_indices, nrow, ncol, rank):
    """
    Standard SVD initialization.
    Fills a zero-matrix with observed entries and takes the top 'rank' left 
    singular vectors.
    """
    num_e = len(observed_entries)
    Us = []
    
    for s in range(num_e):
        # Create a zero-filled projection matrix
        proj_matrix = np.zeros((nrow, ncol))
        
        # Populate with observed entries
        proj_matrix[observed_indices[s]] = observed_entries[s]
        
        # Compute SVD
        U, _, _ = np.linalg.svd(proj_matrix, full_matrices=False)
        
        # Keep only the top 'rank' components
        Us.append(U[:, :rank])
        
    return Us


# ************************************************************ #
#            Row-wise least squares (vectorised)               #
# ************************************************************ #

def _row_layout(rows, cols, nrow, rank):
    """
    check if data has exactly k entries in every row:
    generate_missing_entries picks exactly k columns in every row, and np.where 
    returns the entries row by row, so the entries reshape to (nrow, k).
    Returns 
    - the (nrow, k) array of column indices, or 
    - None if the mask is not laid out like that, or 
    - None if k < rank (then the per-row systems are underdetermined and need lstsq).
    """
    k = len(cols) // nrow
    if k < rank or k * nrow != len(cols):
        return None
    if not np.array_equal(rows, np.repeat(np.arange(nrow), k)):
        return None
    return cols.reshape(nrow, k)


def update_U(V, observed_entries, observed_indices, nrow, rank):
    """
    Universal U-update (same for pool and wc): for each env and row i,
    U[i] = argmin_u ||V[C_i] u - y_i||_2, where C_i are the columns observed
    in row i and y_i the observed values.
    """
    Us = []
    for s in range(len(observed_entries)):
        rows, cols = observed_indices[s]
        values = observed_entries[s]
        C = _row_layout(rows, cols, nrow, rank)

        if C is not None:
            # Fast path: solve all rows at once via each row's
            # (rank x rank) normal equations  A_i^T A_i u = A_i^T y_i.
            #
            # Note: minimiser of ||A_i u − y_i||^2 solves A_i^T A_i u = A_i^T y_i; 
            # which is a (rank x rank) linear system per row instead of a 
            # (k x rank) least-squares problem.
            Y = values.reshape(C.shape)                 # (nrow, k)
            A = V[C]                                    # (nrow, k, rank)
            G = np.einsum('nkr,nks->nrs', A, A)         # (nrow, rank, rank): G_i = A_i^T A_i
            b = np.einsum('nkr,nk->nr', A, Y)           # (nrow, rank): b_i = A_i^T y_i
            U = np.linalg.solve(G, b[..., None])[..., 0]
        else:
            # Fallback: row-by-row lstsq (irregular mask or k < rank)
            U = np.zeros((nrow, rank))
            for i in range(nrow):
                mask = (rows == i)
                item_indices = cols[mask]
                if len(item_indices) > 0:
                    U[i, :] = np.linalg.lstsq(V[item_indices], values[mask],
                                              rcond=None)[0]
        Us.append(U)
    return Us


def _col_normal_eqs(U, rows, cols, y, ncol, rank):
    """
    Per-column normal equations of one env, for all columns at once:
        G[j] = sum_{i: (i,j) observed} u_i u_i^T     (ncol, rank, rank)
        b[j] = sum_{i: (i,j) observed} y_ij u_i      (ncol, rank)
    np.bincount(cols, w) sums w over the observed entries of each column
    (a group-by-sum), so no loop over columns is needed. G is symmetric,
    so only its upper triangle is computed.
    """
    Ur = U[rows]                                    # (n_obs, rank): u_i per entry
    G = np.empty((ncol, rank, rank))
    b = np.empty((ncol, rank))
    for a in range(rank):
        b[:, a] = np.bincount(cols, Ur[:, a] * y, minlength=ncol)
        for c in range(a, rank):
            G[:, a, c] = G[:, c, a] = np.bincount(
                cols, Ur[:, a] * Ur[:, c], minlength=ncol)
    return G, b


def update_V_pool(Us, observed_entries, observed_indices, ncol, rank):
    """
    V-update for pooled framework: for each column j,
    V[j] = argmin_v sum_s sum_{i: (i,j) observed in env s} (u_{s,i}^T v - y_{s,ij})^2.
    """
    # Pool the per-column normal equations over envs
    G = np.zeros((ncol, rank, rank))
    b = np.zeros((ncol, rank))
    counts = np.zeros(ncol, dtype=int)
    for s in range(len(Us)):
        rows, cols = observed_indices[s]
        G_s, b_s = _col_normal_eqs(Us[s], rows, cols, observed_entries[s],
                                   ncol, rank)
        G += G_s
        b += b_s
        counts += np.bincount(cols, minlength=ncol)

    V = np.zeros((ncol, rank))      # columns never observed stay 0

    # Fast path: columns with >= rank observed entries, all at once
    ok = counts >= rank
    if ok.any():
        V[ok] = np.linalg.solve(G[ok], b[ok][..., None])[..., 0]

    # Fallback: columns with 0 < count < rank (G[j] singular), lstsq
    # gives the minimum-norm solution as before
    for j in np.flatnonzero((counts > 0) & ~ok):
        U_j, y_j = [], []
        for s in range(len(Us)):
            rows, cols = observed_indices[s]
            mask = (cols == j)
            U_j.append(Us[s][rows[mask]])
            y_j.append(observed_entries[s][mask])
        V[j] = np.linalg.lstsq(np.vstack(U_j), np.concatenate(y_j),
                               rcond=None)[0]
    return V


def update_V_wc(Us, observed_entries, observed_indices, nrow, ncol, rank,
                solver=cp.CLARABEL):
    """
    V-update for worst-case framework:
        min_V max_s ||P_Omega_s(U_s V^T) - y_s||_F / sqrt(nrow_s).

    Each observed entry lies in exactly one column, so with G[j], b[j] from
    _col_normal_eqs, Cholesky G[j] = L[j] L[j]^T and z[j] = L[j]^{-1} b[j]:
        ||P_Omega_s(U_s V^T) - y_s||^2 = sum_j ||L[j]^T V[j] - z[j]||^2 + r_s,
        r_s = ||y_s||^2 - sum_j ||z[j]||^2   (>= 0, does not depend on V).
    So env s's residual norm equals the norm of a vector of length
    ncol*rank + 1 instead of one entry per observed value: the same function
    of V, with much smaller cones.

    nrow is unused: each env is scaled by its own number of rows,
    Us[s].shape[0], as in compute_objective.
    """
    x = cp.Variable(ncol * rank)    # V row by row: x[j*rank:(j+1)*rank] = V[j]
    t = cp.Variable()               # epigraph variable for the max over envs
    try:
        cons = []
        for s in range(len(Us)):
            rows, cols = observed_indices[s]
            y = observed_entries[s]
            G, b = _col_normal_eqs(Us[s], rows, cols, y, ncol, rank)
            L = np.linalg.cholesky(G)                       # (ncol, rank, rank)
            z = np.linalg.solve(L, b[..., None])[..., 0]    # (ncol, rank)
            r = max(float(y @ y - np.sum(z * z)), 0.0)      # clip rounding below 0
            B = sp.block_diag(list(np.swapaxes(L, 1, 2)),   # blocks L[j]^T
                              format='csr')
            resid = cp.hstack([B @ x - z.ravel(), np.array([sqrt(r)])])
            cons.append(cp.SOC(t, resid / sqrt(Us[s].shape[0])))
    except np.linalg.LinAlgError:
        # Fallback: original formulation, used when some G[j] is singular
        # (a column with < rank observed entries in some env)
        V = cp.reshape(x, (ncol, rank), order='C')
        cons = [
            cp.norm((Us[s] @ V.T)[observed_indices[s]] - observed_entries[s],
                    'fro') / sqrt(Us[s].shape[0]) <= t
            for s in range(len(Us))
        ]

    prob = cp.Problem(cp.Minimize(t), cons)
    status = None
    try:
        prob.solve(solver=solver)
        status = prob.status
    except cp.SolverError:
        pass
    if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        print(f"\t({solver} status {status}; falling back to SCS)")
        prob.solve(solver=cp.SCS)
    return x.value.reshape(ncol, rank)


def solve_mcam_multienv(observed_entries, observed_indices, nrow, ncol, rank, 
                        max_iters=50, type='wc', optTol=1e-4, 
                        optCond=lambda x, y: np.abs(x - y), 
                        store_history=False):
    """
    Alternating minimization loop with early stopping and history tracking.
    """
    print("Initializing U via simple SVD...")
    Us = init_U_svd_simple(observed_entries, observed_indices, nrow, ncol, rank)
    V = None
    
    objPrevious = np.inf
    losses = [] if store_history else None

    for t in range(max_iters):
        # 1. Update V (Right step)
        if type == 'pool':
            V = update_V_pool(Us, observed_entries, observed_indices, ncol, rank)
        elif type == 'wc':
            V = update_V_wc(Us, observed_entries, observed_indices, nrow, ncol, rank)
            
        # 2. Update U (Left step)
        Us = update_U(V, observed_entries, observed_indices, nrow, rank)
        
        # 3. Compute Objective & Check Convergence
        objValue = compute_objective(Us, V, observed_entries, observed_indices, type=type)
        
        if store_history:
            losses.append(objValue)
            
        # Early stopping check
        if optCond(objValue, objPrevious) < optTol:
            print(f"\nOptimality conditions satisfied at iteration {t}.")
            print(f"Final Objective value = {objValue:5.3g}")
            break
            
        objPrevious = objValue
        print(f"Iteration {t}: Objective = {objValue:.5f}", end='\r')

    else:
        # Executes only if the loop doesn't hit the 'break' statement
        print(f"\nWarning: maximum number of iterations ({max_iters}) reached.")
        print(f"Final Objective value = {objValue:5.3g}")

    if store_history:
        return Us, V, losses
    else:
        return Us, V
    

# ************************************************************ #
#                         PCA solver                           #
# ************************************************************ #

def pca(cov):
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    # eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    return eigvecs


# ************************************************************ #
#                         OOS Solvers                          #
# ************************************************************ #

def impute_X_pinv(right_factor, observed_indices, Ms_true):
    """
    Left factor of each env by row-wise least squares on the observed
    entries, with the right factor held fixed: the same problem as update_U.
    """
    observed_entries = [M[idx] for M, idx in zip(Ms_true, observed_indices)]
    return update_U(right_factor, observed_entries, observed_indices,
                    nrow=Ms_true[0].shape[0], rank=right_factor.shape[1])


def get_Mhat_from_right_factor(right_factor, observed_indices_test, Ms_true):
    """
    Get the estimated matrices from the right factor and the test indices.
    The estimated matrices are obtained by using the impute_X_pinv function.
    """
    Us_hat = impute_X_pinv(right_factor, observed_indices_test, Ms_true)
    Ms_hat = [U @ right_factor.T for U in Us_hat]
    return Ms_hat
