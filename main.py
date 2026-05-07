import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import multiprocessing as mp

from myupmask.data.loader import load_test_data, load_real_test_data
from myupmask.upmask.dimred import pca_dimred
from myupmask.upmask.clustering import kmeans, kmeans_ncl, gmm
from myupmask.upmask.spatialtest import sp_test_runner
from myupmask.upmask.kernel import default_kernel
from myupmask.upmask.outer import outer_loop
from myupmask.reports.basic import print_classification_report


def main():
    # spatial_pos, data, label, df = load_test_data()
    spatial_pos, data, df = load_real_test_data()
    kernel_params = {
        "dimred_func": pca_dimred,    
        "clustering_algorithm": gmm,
        "spatial_test_runner": sp_test_runner
    }

    results = outer_loop(data, spatial_pos, default_kernel, kernel_params)

    print_classification_report(results, df)


if __name__ == "__main__":
    main()