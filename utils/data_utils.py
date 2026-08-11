from data.data_loader import DATASET_CONFIG, ArrayDataset


CustomDataset = ArrayDataset
DATASETS = DATASET_CONFIG


def get_datasets(*args, **kwargs):
    raise RuntimeError("旧三分数据接口已停用，请使用 main.py 的 lower/meta/tune/test 四分入口")
