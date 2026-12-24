import os
DAPHNET_ROOT = os.environ.get("FOG_DAPHNET", os.path.join("daphnet", "dataset"))               
LI_RAW_ROOT = os.environ.get("FOG_LI_RAW", os.path.join("multimodal", "Filtered Data"))                 
LI_CONVERTED = os.environ.get("FOG_LI_CONVERTED", os.path.join("multimodal", "daphnet_format"))    