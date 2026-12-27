"""Local and Kaggle paths for NFL Big Data Bowl 2027."""
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_DATA_DIR = PROJECT_ROOT / "nfl-big-data-bowl-2027"
KAGGLE_DATA_DIR = Path("/kaggle/input/nfl-big-data-bowl-2027")
DATA_DIR = Path(os.getenv("NFL_BDB_DATA_DIR", str(KAGGLE_DATA_DIR if KAGGLE_DATA_DIR.is_dir() else LOCAL_DATA_DIR)))