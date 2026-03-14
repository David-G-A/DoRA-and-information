 #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 16:47:53 2025

@author: david
"""

import numpy as np



def mutual_information(P_X, P_Y, P_XY):
    """
    Calcula la información mutua I(X;Y).
    
    Parámetros:
    ----------
    
    P_X : dict
        Marginal distribution of X
        
            P_X = {X: P(X)}
        
    P_Y : dict
        Marginal distribution of Y
            
            P_Y = {Y: P(Y)}
        
    P_XY : dict
        Joint distribution P(X, Y)
        
            P_XY = {(X, Y): P(X, Y)}
            
    Retorna:
    -------
    
    mi : float
        Información mutua I(X;Y)
    """
    mi = 0
    for (x, y), p_xy in P_XY.items():
        if p_xy > 0:
            mi += p_xy * np.log2(p_xy / (P_X[x] * P_Y[y]))

    # Corregir valores negativos muy pequeños debidos a redondeo
    if mi < 0 and abs(mi) < 1e-12:
        mi = 0.0
    
    return mi
