# # test_env.py
# import torch
# import timm
# import numpy as np
# import pandas as pd
# import cv2
# import matplotlib.pyplot as plt
# import skimage
#
# print("torch:", torch.__version__)
# print("timm:", timm.__version__)
# print("numpy:", np.__version__)
# print("opencv:", cv2.__version__)
# print("torch test:", torch.rand(2, 3))

import torch
print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())
