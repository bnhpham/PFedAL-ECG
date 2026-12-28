"""All settings in one place, plus small helpers for paths, JSON files and the random seed."""
import glob
import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# ---------- fixed facts about the data ----------
CLASSES = ["N", "S", "V", "F"]
CLASS_NAMES = {"N": "normal", "S": "supraventricular (extra beat from the upper heart)",
               "V": "ventricular (extra beat from the lower heart)", "F": "fusion (mix of N and V)"}
CLASS_COLORS = {"N": "#1f77b4", "S": "#ff7f0e", "V": "#2ca02c", "F": "#d62728"}

# first_record is used to find the folder of a database
DATABASES = {
    "mitdb": {"first_record": "100", "lead": "MLII"},
    "incartdb": {"first_record": "I01", "lead": "II"},
    "svdb": {"first_record": "800", "lead": "ECG1"},
}
PACED_RECORDS = ["102", "104", "107", "217"]      # pacemaker patients, excluded as in the paper
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]    # server
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]    # one client per record


@dataclass
class Config:
    seed: int = 42
    smoke_test: bool = False              # True: few clients, epochs and rounds for a quick test

    # data and split
    client_db: str = "mitdb"              # "mitdb" (clients = DS2), "incartdb" or "svdb" (server = all of mitdb)
    exclude_202: bool = True              # 202 (DS2) and 201 (DS1) are the same person
    split_mode: str = "chronological"     # "chronological" or "random" (random: overlapping beats leak into the test data)
    pool_fraction: float = 0.5            # first part of every client recording, used for active learning
    val_records: list = field(default_factory=lambda: ["114", "118", "124", "223"])   # DS1 patients for early stopping

    # training (values from the paper unless marked with *)
    batch_size: int = 32
    lr: float = 0.0015
    lr_decay: float = 0.997               # the learning rate is multiplied by this after every epoch
    weight_decay: float = 0.0001
    momentum: float = 0.9                 # *
    dropout: float = 0.5                  # *
    pretrain_max_epochs: int = 100        # *
    pretrain_patience: int = 10           # * stop if the validation score did not improve for this many epochs
    num_rounds: int = 30
    local_epochs: int = 10

    # active learning and improved Softmax
    label_budget: int = 80                # maximum number of labelled beats per client
    queries_per_round: int = 10           # *
    alpha: float = 0.5                    # * 1 = standard Softmax, 0 = missing classes are ignored

    # hardware share of one simulated client
    client_cpus: int = 1
    client_gpus: float = 0.25             # only used if a GPU is available. 0 = clients use the CPU

    def __post_init__(self):
        assert self.client_db in DATABASES, f"unknown client_db: {self.client_db}"
        assert self.split_mode in ("chronological", "random"), f"unknown split_mode: {self.split_mode}"
        assert 0 < self.pool_fraction < 1 and 0 <= self.alpha <= 1
        if self.smoke_test:
            self.pretrain_max_epochs, self.num_rounds, self.local_epochs = 2, 2, 2

    @property
    def classes(self):
        # svdb has only 23 F beats, so the paper removes this class there
        return CLASSES[:3] if self.client_db == "svdb" else CLASSES

    def save(self, path):
        save_json(asdict(self), path)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


# ---------- paths ----------
ON_KAGGLE = Path("/kaggle/input").exists()
PROJECT_DIR = Path(__file__).resolve().parent.parent


def output_dir(name):
    """Folder for results: /kaggle/working on Kaggle, outputs/<name>/ locally."""
    out = Path("/kaggle/working") if ON_KAGGLE else PROJECT_DIR / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def find_input(filename):
    """Find a file saved by an earlier notebook (Kaggle: attached inputs, locally: outputs/)."""
    root = "/kaggle/input" if ON_KAGGLE else str(PROJECT_DIR / "outputs")
    matches = sorted(glob.glob(f"{root}/**/{filename}", recursive=True))
    if not matches:
        raise FileNotFoundError(f"'{filename}' not found in {root}. Run the earlier notebook first and attach its output.")
    return Path(matches[0])


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


# ---------- reproducibility ----------
def seed_everything(seed):
    """Fix all random number generators so that every run gives the same result."""
    import torch
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"      # needed for deterministic results on the GPU
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                                # also seeds the GPU
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
