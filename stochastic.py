#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Mar  1 18:14:21 2025

@author: david
"""

import numpy as np
import random as rnd
import math
import ast
from collections import Counter
from collections import defaultdict



class GillespieSSA(object):
    """
    Esta clase implementa el algoritmo de Gillespie para reproducir las
    treyectorias estocásticas de poblaciones discretas finitas en un tiempo
    contínuo. Su principal objetivo es simular la dinámica de las especies
    químicas que participan en una reacción, suejetas a fluctuaciones estocásticas
    en su medio.

    Parámetros
    ----------
    
    x0: dict[str, int]
    
        Estado inicial del sistema. La clave representa el nombre de la especie
        y el valor su número inicial de partículas.
    
    h: dict[str, str]
    
        Número de combinaciones posibles de las especies que participan en una reacción.
        La clave indica la reacción y el valor es una expresión que indica las
        combinaciones. Se evalúa de manera dinámica para determinar la propensión de la
        reacción j como: aj = hj * cj.
    
    c: dict[str, str]
    
        Tasas estocásticas de reacción. La clave indica la reacción y el valor es
        una expresión evaluable que depende de los parámetros "params" del modelo. Se evalúa
        de manera dinámica para determinar la propensión de la reacción j como: aj = hj * cj.
        
    sm: list[list[int]]
    
        Matriz estequiométrica que indica el cambio en las especies para cada reacción. Las
        filas indican la reacción y las columnas el balance estequiométrico de cada una de
        las especies después de que ocurre la reacción.
    
    params: dict[str, int or float]
    
        Parámetros del modelo. Contiene los parámetros y los valores que se emplean para
        evaluar 'h' y 'c', y así poder determinar la propensión de cada reacción.
        
    ft: int, opcional
        
        Tiempo final de simulación. Por defecto es 100.

    react_num: dict, opcional

        Número de reacciones. La simulación se detiene si el sistema alcanza el número de
        reacciones especificado para alguna de las especies químicas.

    sample_every_n_steps:

        Guardar cada n reacciones.

    sample_every_dt:

        Guardar cada delta*t unidades de tiempo.

    save_species:

        Lista de especies a guardar (opcional)
    """

    def __init__(self, x0, h, c, sm, params, ft=100, react_num=None, save_species=None,
    sample_every_n_steps=None, sample_every_dt=None):

        self.x0 = x0
        self.h = h
        self.c = c
        self.sm = np.array(sm, dtype=int)
        self.params = params.copy() if params is not None else {}
        self.ft = ft
        self.react_num = react_num
        self.save_species = save_species
        self.sample_every_n_steps = sample_every_n_steps
        self.sample_every_dt = sample_every_dt

        # Variables internas
        self.elements = None
        self.time = None
        self.results = None
        self.reactions = None

        # Precompilado de funciones
        self._prepare_callables()

        # Ejecuta la simulación
        self.run_simulation()

    def _names_in_expr(self, expr):
        """
        Devuelve el conjunto de variables en una expresión
        
            Ej. expr = "k1*x/(Km + x)"
        
        Retorna: {k1, x, Km}
        """
        try:
            tree = ast.parse(expr, mode='eval')
        except Exception:
            return set()
        return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

    def _prepare_callables(self):
        """
        Precompila las expresiones h y c en funciones lambda para que sean evaluadas
        más rápido. Detecta qué funciones dependen solo de parámetros (constantes)
        y cuáles no (variables). Las funciones constantes ya no se vuelven a evaluar y
        las que dependen de variables se ejecutan cada iteración.
        """
        self.x_keys = list(self.x0.keys())
        self.param_keys = list(self.params.keys())
        self.all_arg_names = self.x_keys + self.param_keys
        self.param_values = tuple(self.params[k] for k in self.param_keys)
        arglist = ','.join(self.all_arg_names) if self.all_arg_names else ''

        # h siempre depende del estado
        self.h_funcs = [
            eval('lambda ' + arglist + ': ' + expr, {})
            for expr in self.h.values()
        ]

        # c puede ser constante o dependiente
        self.c_funcs = []
        self.c_is_const = []
        self.c_const_vals = []
        for expr in self.c.values():
            # Obtiene nombres de las variables en c
            names = self._names_in_expr(expr)
            # Verifica si la expresión depende solo de parámetros (constantes)
            # Si es constante se guarda su valor
            if names and names.issubset(set(self.param_keys)):
                val = eval(expr, {}, self.params)
                self.c_is_const.append(True)
                self.c_const_vals.append(float(val))
                self.c_funcs.append(None)
            # Si no es constante se guarda la función para ser evaluada
            else:
                self.c_is_const.append(False)
                self.c_const_vals.append(0.0)
                self.c_funcs.append(eval('lambda ' + arglist + ': ' + expr, {}))

        self.c_const_vals = np.array(self.c_const_vals, dtype=float)

    def run_simulation(self):
        """Ejecución principal del algoritmo de Gillespie."""

        # Estado inicial x0 y tiempo inicial t0
        x_keys = self.x_keys
        x_current = np.array(list(self.x0.values()), dtype=int)
        t = 0.0
        param_vals = self.param_values

        # Guardado selectivo de especies
        if self.save_species is None:
            save_indices = list(range(len(x_keys)))
            save_names = x_keys.copy()
        else:
            save_names = list(self.save_species)
            save_indices = [x_keys.index(name) for name in save_names]

        n_reactions = len(self.h_funcs)
        h_eval = np.empty(n_reactions, dtype=float)
        c_eval = np.empty(n_reactions, dtype=float)

        # Inicialización de trayectorias
        trajectories = [np.array([x_current[idx] for idx in save_indices], dtype=int)]
        reaction_times = [0.0]
        reaction_counts = {key: 0 for key in x_keys}

        step_count = 0

        # Inicializa tiempo para el próximo muestreo por dt
        next_sample_time = self.sample_every_dt if self.sample_every_dt else None

        # Bucler principal de simulación
        while True:
            call_args = tuple(x_current) + param_vals

            # Evalúa h
            for i, f in enumerate(self.h_funcs):
                h_eval[i] = f(*call_args)

            # Evalúa c
            c_eval[:] = self.c_const_vals
            for i, f in enumerate(self.c_funcs):
                if f is not None:
                    c_eval[i] = f(*call_args)

            # Calcula las propensiones aj y a0
            # y verifica si no hay ninguna reacción
            ajs = h_eval * c_eval
            a0 = ajs.sum()
            if a0 <= 0.0:
                break

            # Generar números aleatorios r1,r2 ~ U[0,1]
            r1, r2 = rnd.uniform(0, 1), rnd.uniform(0, 1)

            # Determina tiempo de espera tau de siguiente reacción
            tau = (1.0 / a0) * math.log(1.0 / r1)
            t_new = t + tau
            if t_new > self.ft:
                break

            # Determina qué reacción ocurre
            ajs_cumsum = np.cumsum(ajs)
            j = np.searchsorted(ajs_cumsum, r2 * a0)

            # Actualiza estado y tiempo
            x_current = x_current + self.sm[j]
            t = t_new
            step_count += 1

            # Actualización contadores
            for idx, key in enumerate(x_keys):
                if self.sm[j][idx] != 0:
                    reaction_counts[key] += 1

            # Guardado por número de pasos
            if (self.sample_every_n_steps is None) or (step_count % self.sample_every_n_steps == 0):
                reaction_times.append(t)
                trajectories.append(np.array([x_current[idx] for idx in save_indices], dtype=int))

            # Guardado por intervalo de tiempo
            if self.sample_every_dt:
                while next_sample_time is not None and t >= next_sample_time:
                    reaction_times.append(next_sample_time)
                    trajectories.append(np.array([x_current[idx] for idx in save_indices], dtype=int))
                    next_sample_time += self.sample_every_dt

            # Parada por número de reacciones
            if self.react_num is not None:
                stop = any(reaction_counts.get(k, 0) >= v for k, v in self.react_num.items())
                if stop:
                    reaction_times.append(t)
                    trajectories.append(np.array([x_current[idx] for idx in save_indices], dtype=int))
                    break

        # Salida final
        self.results = np.vstack(trajectories)
        self.elements = save_names
        self.time = np.array(reaction_times)
        self.reactions = reaction_counts

    def to_table(self):
        import pandas as pd
        df = pd.DataFrame(self.results, columns=self.elements)
        df.insert(0, 'time', self.time)
        return df

    def plot(self):
        import matplotlib.pyplot as plt
        for i, name in enumerate(self.elements):
            plt.plot(self.time, self.results[:, i], label=name)
        plt.xlabel('Time')
        plt.ylabel('Number of particles')
        plt.title('Stochastic trajectories')
        plt.legend()
        plt.grid()
        plt.show()



def convert_to_particles(x, volume, Avog = 6.02e23):
    """
    Conversión de concentración a número de partículas.
    """
    
    x_ = np.array(x)
    
    return np.round(x_*volume*Avog)



def compute_state_probabilities(time_state_pairs):
    """
    Calcula la distribución de probabilidad de una trayectoria del sistema en el
    equilibrio. La probabilidad para cada estado es el tiempo que el sistema pasó
    en ese estado, dividido entre el tiempo total.
    La obtención de la distribución de probilidad se basa en la propiedad ergódica
    de un proceso estocástico

    Parámetros:
    -----------
    data : list of tuples or list of lists
        Lista de pares (tiempo, estado), donde:
        - El primer elemento representa el tiempo en que ocurre un evento (una reacción).
        - El segundo elemento representa el estado del sistema en ese instante.

    Retorna:
    --------
    dict
        Diccionario con los estados del sistema como claves y las probabilidades
        como valores.
        
    Ejemplo:
    --------
    >>> data = [(0.0, 5.0), (0.3, 6.0), (0.5, 7.0), (0.6, 6.0), (1.3, 7.0)]
    >>> compute_state_probabilities(data)
    {5.0: 0.23076923076923075, 6.0: 0.6923076923076924, 7.0: 0.0769230769230769}
    """
    
    # Caso especial: trayectoria constante
    if all(state == time_state_pairs[0][1] for _, state in time_state_pairs):
        return {time_state_pairs[0][1]: 1.0}

    # Acumular intervalos de tiempo por estado
    times_per_state = defaultdict(list)
    prev_time, prev_state = time_state_pairs[0]

    # Obtenemos los intervalos de tiempo para cada estado.
    # Un intervalo (t1, t2) representa los puntos en el tiempo en los que el
    # sistema entra (t1) y sale (t2) de un estado.
    for time, state in time_state_pairs[1:]: # Recorremos desde el segundo punto
        if state != prev_state:              # Cuando cambia el estado:
            times_per_state[prev_state].append((prev_time, time)) # Guardamos intervalo
            prev_time = time                 # Actualizamos el tiempo inicial para el nuevo estado
        prev_state = state                   # Actualizamos el estado previo

    # Último intervalo (por si el tiempo del bucle no coincide con tiempo final)
    total_time = time_state_pairs[-1][0]
    times_per_state[prev_state].append((prev_time, total_time))

    # Calcular probabilidades:
    # 1) Obtenemos los tiempos de permanencia en cada estado:
    #            (t1, t2) -> t2 - t1 (duración de cada intervalo)
    # 2) Sumamos los tiempos de permanencia de cada estado.
    # 3) Dividimos entre el tiempo total (desde que inicia hasta el último intervalo).
    prob = {state: sum(t1 - t0 for t0, t1 in intervals) / total_time
            for state, intervals in times_per_state.items()}

    # Normalización de seguridad (por si el total de tiempos no es exacto)
    total_prob = sum(prob.values())
    if abs(total_prob - 1) > 1e-8:
        prob = {s: p / total_prob for s, p in prob.items()}

    return prob



def joint_and_marginals_from_trajectories(trajectories_dict):
    """
    Convierte las trayectorias del sistema en distribuciones de
    respuesta, dada la señal
    
    Parámetros:
    -----------
    trajectories_dict : dict
    
        Diccionario con las trayectorias de la respuesta R para
        cada señal S. El formato del diccionario es:
            
            trajectories_dict = {'s1': data1,
                                 's2': data2,
                                 's3': data3
                                }
            
            y
            
            data = np.array([(t0, r0), (t1, r1), ..., (tn, rn)])
            
            donde tn es el tiempo y rn es el estado de la respuesta
            en ese instante.

    Retorna:
    --------
    P_S : dict
        Marginal distribution of S (signal)
        
            P_S = {s1: P(s1), ... , sn: P(sn)}
        
    P_R : dict
        Marginal distribution of R (response)
            
            P_R = {r1: P(r1), ..., rk: P(rk)}
        
    P_SR : dict
        Joint distribution P(S, R)
        
            P_SR = {(s1, r1): P(s1, r1), ..., (sn, rk): P(sn, rk)}
        
            
    """

    # Paso 1: Construir los pares (S, R, duración)
    pairs = []
    for signal, trajectory in trajectories_dict.items():
        for i in range(len(trajectory) - 1):
            t0, r0 = trajectory[i]
            t1, _ = trajectory[i + 1]
            duration = t1 - t0
            if duration > 0:
                pairs.append((signal, r0, duration))

    # Paso 2: Construir distribución conjunta normalizada
    joint_counts = defaultdict(float)
    total_duration = 0.0
    for s, r, duration in pairs:
        joint_counts[(s, r)] += duration
        total_duration += duration

    # Distribución conjunta P(S,R)
    P_SR = {k: v / total_duration for k, v in joint_counts.items()}

    # Paso 3: Calcular marginales
    P_S = defaultdict(float) # Distribución de la señal P(S)
    P_R = defaultdict(float) # Distribución de la respuesta P(R)
    for (s, r), p_sr in P_SR.items():
        P_S[s] += p_sr
        P_R[r] += p_sr
        
    return P_S, P_R, P_SR



def response_range_from_distributions(distributions_dictionary):
    """
    Calcula el rango de respuesta, definido como la diferencia entre el valor medio
    máximo y mínimo de todas las distribuciones de respuesta. En otras palabras:

                    R_out = max_i⟨Y_i⟩ - min_i⟨Y_i⟩

    donde ⟨Y_i⟩ representa el valor medio de la distribución de respuesta asociada
    a la condición o señal i.


    Parámetros
    -----------
    distributions_dictionary : dict[str, list[dict[float, float]]]
        Diccionario que contiene, para cada parámetro (param_i), una lista de 
        distribuciones de probabilidad correspondientes a diferentes condiciones
        de entrada o niveles de señal.

        Formato esperado:
            distributions_dictionary = {
                'param1': [ {state: prob}, {state: prob}, ... ],
                'param2': [ {state: prob}, {state: prob}, ... ],
                ...
            }

        donde `state` representa un posible estado del sistema y `prob` la
        probabilidad asociada a ese estado.


    Retorna
    --------
    resp_range_per_rate : dict[str, float]
        Diccionario que asocia a cada parámetro su rango de respuesta calculado:
        {param_i: R_out}


    Ejemplo
    --------
    >>> distributions_dictionary = {
    ...     'k1': [
    ...         {0: 0.1, 1: 0.9},   # distribución 1 (p. ej. baja señal)
    ...         {0: 0.8, 1: 0.2},   # distribución 2 (alta señal)
    ...     ],
    ...     'k2': [
    ...         {0: 0.3, 1: 0.7},
    ...         {0: 0.6, 1: 0.4},
    ...     ]
    ... }
    >>> response_range_from_distributions(distributions_dictionary)
    {'k1': 0.7, 'k2': 0.3}
    """
    
    # Rango de respuesta para cada tasa
    resp_range_per_rate = {}

    # Iteramos sobre todas las tasas
    for param in distributions_dictionary.keys():

        means = []

        # Iteramos sobre cada señal o distrib
        for idx, distr in enumerate(distributions_dictionary[param]):
            # Media
            mean = sum(value * prob for value, prob in distr.items())
            means.append(mean)

        max_mean = max(means)
        min_mean = min(means)

        resp_range_per_rate[param] = max_mean - min_mean
        #print(f"Rango de respuesta para tasa={rate}: {max_mean - min_mean}\n")
        
    return resp_range_per_rate



def average_fano_from_distributions(distributions_dictionary):
    """
    Calcula el factor de Fano promedio asociado a cada parámetro sobre el cual
    se esté obteniendo un conjunto de trayectorias.
    """

    # Valores de Fano promedio para cada tasa
    fano_aver_per_rate = {}

    # Iteramos sobre todas las tasas
    for param in distributions_dictionary.keys():

        # Valores de fano por distribución
        distribution_fano_values = []

        # Iteramos sobre cada señal o distrib
        for idx, distr in enumerate(distributions_dictionary[param]):
            # Media y varianza
            mean = sum(value * prob for value, prob in distr.items())
            var = sum(((value - mean) ** 2) * prob for value, prob in distr.items())

            # Chequeo de valores inválidos
            if not np.isfinite(mean) or not np.isfinite(var) or mean == 0:
                #print(f'Valor inválido en param={rate}, idx={idx}')
                #print(f'mean={mean}, var={var}')
                fano = np.nan
            else:

                # Fano de la distrib
                fano = var / mean

            distribution_fano_values.append(fano)

        # Promedio de valores Fano de todas las distribs
        avg_fano = np.nanmean(distribution_fano_values)

        fano_aver_per_rate[param] = avg_fano

    return fano_aver_per_rate



def average_cv2_from_distributions(distributions_dictionary):
    """
    Calcula el coeficiente de variación al cuadrado (CV^2) promedio 
    asociado a cada parámetro sobre el cual se esté obteniendo un conjunto de trayectorias.
    
    CV^2 = Var(Y*) / <Y*>^2
    """

    CV2_aver_per_rate = {}

    # Iteramos sobre todas las tasas o parámetros
    for param in distributions_dictionary.keys():

        # Valores de CV^2 por distribución
        distribution_CV2_values = []

        # Iteramos sobre cada señal o distribución
        for idx, distr in enumerate(distributions_dictionary[param]):
            # Media y varianza
            mean = sum(value * prob for value, prob in distr.items())
            var = sum(((value - mean) ** 2) * prob for value, prob in distr.items())

            # Chequeo de valores inválidos
            if not np.isfinite(mean) or not np.isfinite(var) or mean == 0:
                CV2 = np.nan
            else:
                CV2 = var / mean**2

            distribution_CV2_values.append(CV2)

        # Promedio de CV^2 de todas las distribuciones
        avg_CV2 = np.nanmean(distribution_CV2_values)
        CV2_aver_per_rate[param] = avg_CV2

    return CV2_aver_per_rate
