import torch
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from main import *
from _utils import *
from config import *
import time


simi = SimIterator()
name = simi.savename_parse([Star([2,3],20), Star([10.01, 0.2], 16)])
print(name)

# print(number2title(12.2138))