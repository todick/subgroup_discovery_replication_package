import pandas as pd 
from src.loaders.generic import encode_features, enum_to_numeric

datapath = "./data/workload"

def get_workload_names(name):
    df = pd.read_csv(datapath + f"/{name}/measurements.csv")
    workload = df['workload'].unique().tolist()
    return workload

def load(name, target, workload=None, one_hot=False):
    sample = pd.read_csv(datapath + f"/{name}/sample.csv")
    for col in sample.columns:
        if sample[col].dtype == bool:
            sample[col] = sample[col].astype(int)
    measurements = pd.read_csv(datapath + f"/{name}/measurements.csv")
    measurements = measurements[[target, 'workload', 'config_id']]

    if workload is None or type(workload) == int:
        workloads = measurements['workload'].unique().tolist()
        if workload is not None:
            workloads = [workloads[workload]]
    else:
        workloads = [workload]    
    
    df = pd.merge(sample, measurements, on='config_id')
    df = df.loc[:,df.nunique() > 1]
    df = df.drop('config_id', axis=1)
    df = df[df['workload'].isin(workloads)]
    output = {}
    if not one_hot:
        df["workload"] = enum_to_numeric(df["workload"])
    features = encode_features(df.drop(target, axis=1), one_hot)
    output["target"] = df[target].to_numpy()
    output["feature_names"] = features.columns.tolist()
    output["data"] = features.to_numpy()
    output["target_name"] = target
    output["workloads"] = workloads
    output["df"] = pd.concat([features, df[[target]]], axis=1) if one_hot else df
    return output

selected_workloads = {
    "batik": "karte",
    "dconvert": "psd-large",
    "h2": "voter-2",
    "jump3r": "helix.wav",
    "kanzi": "ambivert",
    "lrzip": "vmlinux-5.10.tar",
    "x264": "Netflix_Crosswalk_4096x2160_60fps_10bit_420_short.y4m",
    "xz": "fannie_mae_500k.tar",
    "z3": "LRA_formula_277.smt2"
}

loaders = {
    "batik": lambda workload=selected_workloads["batik"], one_hot=False: load("batik", "time", workload, one_hot),
    "dconvert": lambda workload=selected_workloads["dconvert"], one_hot=False: load("dconvert", "time", workload, one_hot),
    "h2": lambda workload=selected_workloads["h2"], one_hot=False: load("h2", "throughput", workload, one_hot),
    "jump3r": lambda workload=selected_workloads["jump3r"], one_hot=False: load("jump3r", "time", workload, one_hot),
    "kanzi": lambda workload=selected_workloads["kanzi"], one_hot=False: load("kanzi", "time", workload, one_hot),
    "lrzip": lambda workload=selected_workloads["lrzip"], one_hot=False: load("lrzip", "time", workload, one_hot),
    "x264": lambda workload=selected_workloads["x264"], one_hot=False: load("x264", "time", workload, one_hot),
    "xz": lambda workload=selected_workloads["xz"], one_hot=False: load("xz", "time", workload, one_hot),
    "z3": lambda workload=selected_workloads["z3"], one_hot=False: load("z3", "time", workload, one_hot)
}
