import math
import torch.nn as nn
GAINS = dict(qk=0.60, vo=0.80, final=0.50, other=0.75)

def _role_gain(name):
    if name.endswith(("query_projection", "key_projection")):
        return GAINS["qk"]
    if name.endswith(("value_projection", "out_projection")):
        return GAINS["vo"]
    if name == "projection":
        return GAINS["final"]
    return GAINS["other"]


def _sigma(name, weight):
    f_in, f_out = nn.init._calculate_fan_in_and_fan_out(weight)
    return math.sqrt(2.0 / max(1, f_in)) if "downConv" in name else math.sqrt(2.0 / max(1, f_in + f_out))


def direct_scale(role, rows, cols):
    fan = rows if role.startswith("recurrent") else cols
    return math.sqrt(1.0 / (3.0 * fan))
