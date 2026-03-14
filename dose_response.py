#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 24 14:15:41 2025

@author: david
"""

import numpy as np


def signal_space_limits(Rss_norm, S_interval):
    """
    Calcula los puntos S10 y S90 p/ establecer los
    límites del espacio de señales. Los puntos S10
    y S90 corresponden a las concentraciones de señal
    que producen el 10% y el 90% de la respuesta total,
    respectivamente.
    
    Parámetros:
    ----------
    
    Rss_norm: Curva de dosis-respuesta normalizada del
        receptor
    
    S_interval: Intervalo de dosis empleado para la curva
        dosis-respuesta
    
    """
    ten_percent = 0
    ninety_percent = 0
    for i in range(len(Rss_norm)):
        if Rss_norm[i] <= 0.10:
            ten_percent = i
        if Rss_norm[i] <= 0.90:
            ninety_percent = i
    S10 = S_interval[ten_percent]
    S90 = S_interval[ninety_percent]
    
    return (S10, S90)



def effective_doses(curve, dose_interval, percents):
    """
    Calcula las dosis efectivas (E10, E50, E90, etc.) de una curva dosis-respuesta.

    Parámetros:
    ---------

    curve : array-like
        Curva dosis-respuesta (no necesita estar normalizada)

    dose_interval : array-like
        Intervalo de dosis correspondiente

    percents : int, float o iterable
        Porcentaje(s) deseado(s), por ejemplo:
        10
        (10, 50, 90)
    """

    curve = np.asarray(curve)
    dose_interval = np.asarray(dose_interval)

    # convertir a iterable si es número
    single_value = False
    if np.isscalar(percents):
        percents = [percents]
        single_value = True

    # normalización
    cmin = curve.min()
    cmax = curve.max()
    curve_norm = (curve - cmin) / (cmax - cmin)

    doses = []

    for p in percents:
        target = p / 100
        idx = np.where(curve_norm <= target)[0][-1]
        doses.append(dose_interval[idx])

    if single_value:
        return doses[0]
    
    return tuple(doses)



def DoRA_metric(Yss_norm, Xss_norm):
    """
    Calcula la distancia (DoRA) entre dos curvas de dosis-respuesta

    Parámetros:
    ----------

    Yss_norm:

        Curva de dosis-respuesta normalizada de la respuesta

    Xss_norm:

        Curva de dosis-respuesta normalizada del receptor

    Retorna:
    -------

        1 - Distancia/0.5
    """
    return 1 - (np.trapz(abs(Yss_norm - Xss_norm), Xss_norm) / 0.5)
