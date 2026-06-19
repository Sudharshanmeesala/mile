import pandas as pd
from typing import List, Tuple
from src.utils import get_logger

logger = get_logger(__name__)

class AttendanceBuilder:
    """Class responsible for building the attendance matrix and applying business rules."""

    def __init__(self, attendance_threshold_mins: int = 60, certification_threshold_pct: float = 80.0):
        self.attendance_threshold_mins = attendance_threshold_mins
        self.certification_threshold_pct = certification_threshold_pct

    def build_matrix(self, processed_sessions: List[Tuple[int, pd.DataFrame]]) -> pd.DataFrame:
        """
        Builds the student attendance matrix.
        X-axis: Sessions (S1, S2, ..., S40)
        Y-axis: Student Emails
        """
        all_emails = set()
        for _, df in processed_sessions:
            all_emails.update(df['Email'].tolist())

        logger.info(f"Total unique students found: {len(all_emails)}")

        # Initialize matrix with 0s
        matrix = pd.DataFrame(index=sorted(list(all_emails)))

        for session_id, df in processed_sessions:
            session_col = f"S{session_id}"
            # Mark attendance based on threshold
            # rule: If Total Duration >= 60 minutes Present = 1, else 0
            session_attendance = df.set_index('Email')['Duration'] >= self.attendance_threshold_mins
            matrix[session_col] = session_attendance.astype(int)

        # Fill missing students (who didn't join at all in a session) with 0
        matrix = matrix.fillna(0).astype(int)

        # Identify and fill sessions that might be missing from files (up to 40)
        for i in range(1, 41):
            col = f"S{i}"
            if col not in matrix.columns:
                matrix[col] = 0

        # Reorder columns to S1, S2, ..., S40
        cols = [f"S{i}" for i in range(1, 41)]
        matrix = matrix[cols]

        return matrix.reset_index().rename(columns={'index': 'Email'})

    def calculate_certification(self, matrix_df: pd.DataFrame) -> pd.DataFrame:
        """Calculates Present_Count, Attendance_Percentage, and Certification_Status."""
        session_cols = [f"S{i}" for i in range(1, 41)]

        # Calculate Present_Count
        matrix_df['Present_Count'] = matrix_df[session_cols].sum(axis=1)

        # Calculate Attendance_Percentage
        matrix_df['Attendance_Percentage'] = (matrix_df['Present_Count'] / 40) * 100

        # Apply Certification Rule
        # 80% of 40 = 32 sessions
        matrix_df['Certification_Status'] = matrix_df['Present_Count'].apply(
            lambda x: 'Certified' if x >= 32 else 'Not Certified'
        )

        return matrix_df
