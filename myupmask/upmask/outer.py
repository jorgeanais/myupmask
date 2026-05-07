"""
Module for the outer loop of the UPMASK algorithm.
"""

from functools import partial
import numpy as np
import numpy.typing as npt
import multiprocessing as mp

from .kernel import Kernel


def outer_loop(
    data: npt.ArrayLike,
    spatial_data: npt.ArrayLike,
    kernel: Kernel,
    kernel_params: dict,
):
    """
    Outer loop of the UPMASK algorithm.
    Returns the probability of each data point to be selected.
    """

    MAX_ITERATIONS_OUTER = 20
    N_PROCESSES = 3

    # Add data and spatial data to the kernel parameters
    kernel_params |= {"data": data, "spatial_data": spatial_data}
    params = (
        kernel_params["data"],
        kernel_params["spatial_data"], 
        kernel_params["dimred_func"], 
        kernel_params["clustering_algorithm"], 
        kernel_params["spatial_test_runner"]
    )

    # surviving_indxs = np.array([], dtype=int)
    # for i in range(MAX_ITERATIONS_OUTER):
    #     print(f"outer loop iteration: {i}")
    #     temp_surviving = partial(kernel, **kernel_params)()
    #     surviving_indxs = np.concatenate((surviving_indxs, temp_surviving))


    with mp.Pool(processes=N_PROCESSES) as pool:
        output = pool.starmap(kernel, [params for _ in range(MAX_ITERATIONS_OUTER)])

    surviving_indxs = np.concatenate(output)
    indxs, counts = np.unique(surviving_indxs, return_counts=True)
    probs = counts / MAX_ITERATIONS_OUTER
    results = np.zeros(len(data))
    results[indxs] = probs

    return results




