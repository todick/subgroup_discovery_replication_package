import src.loaders.distance_based as distance_based
import src.loaders.workload as workload

datasets = {
    "distance_based": distance_based,
    "workload": workload
}

def load(dataset, casestudy, kwargs=None, one_hot=False):
    """Load a case study, optionally returning one-hot encoded features.

    Targets are unchanged. Loader-specific options can be supplied in kwargs.
    """
    kwargs = {} if kwargs is None else kwargs.copy()
    if one_hot:
        kwargs["one_hot"] = True
    return datasets[dataset].loaders[casestudy](**kwargs)

def get_casestudy_names(dataset):
    return datasets[dataset].loaders.keys()
