import pandas as pd
import re
from src.utils import get_logger

logger = get_logger(__name__)

class Preprocessor:
    """Class responsible for cleaning and validating student attendance data."""

    def __init__(self):
        # Standard regex for email validation
        self.email_regex = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'

    def clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardizes column names to focus on Email and Duration."""
        email_col = None
        duration_col = None

        # Priority for email: 'Email' over 'Host email'
        for col in df.columns:
            if 'email' in col.lower():
                if col.lower() == 'email':
                    email_col = col
                    break
                if email_col is None:
                    email_col = col

        # Priority for duration: 'Duration (minutes).1' or containing 'participant'
        # In Zoom CSVs, 'Duration (minutes)' is often meeting duration,
        # while '.1' or others are participant durations.
        for col in df.columns:
            if 'duration' in col.lower():
                if '.1' in col or 'participant' in col.lower():
                    duration_col = col
                    break
                if duration_col is None:
                    duration_col = col

        rename_map = {}
        if email_col:
            rename_map[email_col] = 'Email'
        if duration_col:
            rename_map[duration_col] = 'Duration'

        df = df.rename(columns=rename_map)

        # Keep only the standardized columns
        cols_to_keep = [c for c in ['Email', 'Duration'] if c in df.columns]
        return df[cols_to_keep]

    def preprocess_session(self, df: pd.DataFrame) -> pd.DataFrame:
        """Performs cleaning and validation on a single session DataFrame."""
        try:
            # 1. Exact Duplicate Removal
            df = df.drop_duplicates()

            # 2. Clean Column Names
            df = self.clean_column_names(df)

            if 'Email' not in df.columns or 'Duration' not in df.columns:
                logger.warning("Missing 'Email' or 'Duration' columns after cleaning.")
                return pd.DataFrame(columns=['Email', 'Duration'])

            # 2. Email Cleaning
            df["Email"] = (
                df["Email"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            # 3. Missing Values
            df = df.dropna(subset=['Email', 'Duration'])

            # 4. Email Validation
            def is_valid_email(email: str) -> bool:
                return bool(re.match(self.email_regex, email))

            df = df[df['Email'].apply(is_valid_email)]

            # 5. Duration Validation (0 <= Duration <= 120)
            df['Duration'] = pd.to_numeric(df['Duration'], errors='coerce')
            df = df.dropna(subset=['Duration'])
            # Filter out invalid durations per record
            df = df[(df['Duration'] >= 0) & (df['Duration'] <= 120)]

            # 6. Reconnect Handling (Aggregate by Email)
            df = df.groupby("Email")["Duration"].sum().reset_index()

            # Ensure aggregated duration doesn't exceed 120
            df['Duration'] = df['Duration'].clip(upper=120)

            return df

        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            return pd.DataFrame(columns=['Email', 'Duration'])
