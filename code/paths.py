"""Where the chain finds its data.  Every location is an environment variable whose default is the layout of the
machine the chain was developed on; set the variables to run somewhere else.  The model files ship with this package."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _p(var, default):
    return Path(os.environ[var]) if os.environ.get(var) else Path(default)


CHAIN_HOME = _p("MISR_CHAIN_HOME", "/mnt/ssd2/minx_auto")                                                # results (results_auto/), caches (det/rgb, det/scan), training sets
PROJECT = _p("MISR_PROJECT", "/mnt/nas/16T/jupyter/MISR_smoke_high/PlumeHeightProject")                  # the official MINX library (evaluation only) and its index
L1B2 = _p("MISR_L1B2", "/mnt/nas/16T_new/MISR_smoke_high/misr_9cam_all")                                # <orbit>/MISR_AM1_GRP_TERRAIN_GM_P*_O<orbit>_<camera>_F03_0024.hdf, agp/
FIRES = _p("MISR_FIRES", "/mnt/nas/16T/wildfire")                                                        # MODIS/<year>.csv, VIIRS/<year>.csv (MODIS Collection of active fires)
CALIPSO = _p("CALIPSO_DIR", "/mnt/nas/16TA")                                                              # <year>/Apr/CAL_LID_L2_05kmAPro-Standard-V4-51.*.hdf (independent reference only)
MODELS = _p("MISR_MODELS", "/mnt/ssd2/models")                                                            # earlier chains only (SAM, U-Net)
TERRAIN = _p("MISR_TERRAIN", "/mnt/ssd2/MISR_smoke_high/minx_test/TERRAIN")                              # earlier chains only
MINXPY = _p("MISR_MINXPY", str(HERE / "minx_python"))                                                     # the replica of MINX's stereo core
WEIGHTS = _p("MISR_WEIGHTS", str(HERE.parent / "weights"))                                                # det_rcnn_best_v2.pt, verifier.pkl
OUT = CHAIN_HOME / "results_auto"                                                                         # products, chain outputs, evaluation tables
