import os
import pandas as pd
from pathlib import Path
from typing import List, Tuple
from src.utils import get_logger
from tqdm import tqdm

logger = get_logger(__name__)

class DataLoader:
    """Class responsible for loading attendance data from CSV files."""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.session_files: List[Path] = []

    def find_files(self) -> List[Path]:
        """Finds all session CSV files in the data directory."""
        self.session_files = list(self.data_dir.glob("Day_*_*.csv"))

        # Sort files by Day number to ensure S1, S2, ..., S40 order
        def extract_day(path: Path):
            base = path.name
            try:
                # Assuming format "Day_X_..."
                return int(base.split('_')[1])
            except (IndexError, ValueError):
                return 0

        self.session_files.sort(key=extract_day)
        logger.info(f"Found {len(self.session_files)} session files.")
        return self.session_files

    def load_all_sessions(self) -> List[Tuple[int, pd.DataFrame]]:
        """Loads all session files and returns a list of (session_id, DataFrame) tuples."""
        if not self.session_files:
            self.find_files()

        all_data = []
        for i, file_path in enumerate(tqdm(self.session_files, desc="Loading Sessions")):
            try:
                # Extract session number from filename if possible, otherwise use index + 1
                base = file_path.name
                parts = base.split('_')
                if len(parts) > 1 and parts[1].isdigit():
                    session_id = int(parts[1])
                else:
                    session_id = i + 1

                df = pd.read_csv(file_path)
                all_data.append((session_id, df))
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")

        return all_data
