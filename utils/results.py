from pathlib import Path
import pandas as pd
from utils.environment import OUTPUTS_DIR

def saveTable(name, rows, outputsDir=OUTPUTS_DIR):
    table = pd.DataFrame(rows)
    Path(outputsDir).mkdir(parents=True, exist_ok=True)
    table.to_csv(Path(outputsDir) / name, index=False)

    return table
