#data.py in protonets/utils
import protonets.data

def load(opt, splits):
    if opt['data.dataset'] == 'omniglot':
        ds = protonets.data.omniglot.load(opt, splits)
    if opt['data.dataset'] == 'landmark':
        ds = protonets.data.landmark.load(opt,splits)
    else:
        raise ValueError("Unknown dataset: {:s}".format(opt['data.dataset']))

    return ds