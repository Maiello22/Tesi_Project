"""
Posa di un marker quadrato da una coppia stereo (senza ROS), usata da aruco_detector.py.

Perche': con una sola camera la posa si ricava dalla deformazione prospettica del quadrato
(IPPE). Vista frontale la deformazione e' quasi nulla e l'inclinazione e' mal determinata
(errore sulla normale 6-8 gradi, con due soluzioni quasi equivalenti). Con due camere la
profondita' di ogni angolo si misura dalla disparita': la normale non dipende piu' dalla
prospettiva e l'ambiguita' sparisce.

Metodo:
  1. triangolazione dei 4 angoli (immagine sinistra + destra, estrinseci tra le due camere noti)
  2. allineamento rigido (Kabsch) del quadrato modello sui 4 punti 3D -> posa iniziale
  3. raffinamento Gauss-Newton della posa minimizzando l'errore di riproiezione in ENTRAMBE
     le immagini (stima a massima verosimiglianza con rumore gaussiano sui pixel)

Convenzioni: punti nel frame ottico SINISTRO; X_R = R_RL X_L + t_RL porta un punto dal frame
ottico sinistro a quello destro.
"""

import cv2
import numpy as np


def triangulate(uv_l, uv_r, K_l, D_l, K_r, D_r, R_rl, t_rl):
    """Angoli (N, 2) in pixel -> punti 3D (N, 3) nel frame ottico sinistro."""
    n_l = cv2.undistortPoints(uv_l.reshape(-1, 1, 2).astype(np.float64), K_l, D_l).reshape(-1, 2)
    n_r = cv2.undistortPoints(uv_r.reshape(-1, 1, 2).astype(np.float64), K_r, D_r).reshape(-1, 2)
    P_l = np.hstack([np.eye(3), np.zeros((3, 1))])
    P_r = np.hstack([R_rl, t_rl.reshape(3, 1)])
    X = cv2.triangulatePoints(P_l, P_r, n_l.T, n_r.T)
    return (X[:3] / X[3]).T


def kabsch(A, B):
    """R, t che minimizzano |R A_i + t - B_i|^2 (A, B: (N, 3))."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def _residuals(x, obj, uv_l, uv_r, K_l, D_l, K_r, D_r, R_rl, t_rl):
    rv, tv = x[:3], x[3:]
    p_l, _ = cv2.projectPoints(obj, rv, tv, K_l, D_l)
    R, _ = cv2.Rodrigues(rv)
    rv_r, _ = cv2.Rodrigues(R_rl @ R)
    p_r, _ = cv2.projectPoints(obj, rv_r, R_rl @ tv + t_rl, K_r, D_r)
    return np.concatenate([(p_l.reshape(-1, 2) - uv_l).ravel(), (p_r.reshape(-1, 2) - uv_r).ravel()])


def stereo_marker_pose(obj, uv_l, uv_r, K_l, D_l, K_r, D_r, R_rl, t_rl, iters=10):
    """Posa del marker nel frame ottico sinistro.
    obj: (4, 3) angoli nel frame del marker; uv_l, uv_r: (4, 2) angoli in pixel (stesso ordine).
    Restituisce (R, t, errore di riproiezione rms [px], punti triangolati) oppure None."""
    obj = np.asarray(obj, np.float64)
    uv_l = np.asarray(uv_l, np.float64).reshape(-1, 2)
    uv_r = np.asarray(uv_r, np.float64).reshape(-1, 2)
    X = triangulate(uv_l, uv_r, K_l, D_l, K_r, D_r, R_rl, t_rl)
    if not np.all(np.isfinite(X)) or np.any(X[:, 2] <= 0.0):
        return None
    R0, t0 = kabsch(obj, X)
    rv0, _ = cv2.Rodrigues(R0)
    x = np.concatenate([rv0.ravel(), t0])
    args = (obj, uv_l, uv_r, K_l, D_l, K_r, D_r, R_rl, t_rl)
    r = _residuals(x, *args)
    lam = 1e-3
    for _ in range(iters):                      # Levenberg-Marquardt, jacobiano numerico
        J = np.empty((r.size, 6))
        for k in range(6):
            dx = np.zeros(6)
            dx[k] = 1e-6
            J[:, k] = (_residuals(x + dx, *args) - r) / 1e-6
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -J.T @ r)
        x_new = x + step
        r_new = _residuals(x_new, *args)
        if r_new @ r_new < r @ r:
            x, r, lam = x_new, r_new, lam * 0.3
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam *= 10.0
    R, _ = cv2.Rodrigues(x[:3])
    rms = float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))
    return R, x[3:].copy(), rms, X