import pandas as pd
from src.utils import get_logger

logger = get_logger(__name__)

class EDA:
    """Class responsible for Exploratory Data Analysis."""

    def __init__(self, attendance_df: pd.DataFrame):
        self.df = attendance_df

    def generate_summary_stats(self) -> dict:
        """Calculates detailed summary statistics for the internship."""
        total_students = len(self.df)
        certified_count = len(self.df[self.df['Certification_Status'] == 'Certified'])
        not_certified_count = total_students - certified_count

        avg_attendance = self.df['Attendance_Percentage'].mean()
        max_attendance = self.df['Attendance_Percentage'].max()
        min_attendance = self.df['Attendance_Percentage'].min()
        median_attendance = self.df['Attendance_Percentage'].median()

        certification_pct = (certified_count / total_students) * 100 if total_students > 0 else 0

        stats = {
            "Total Students": total_students,
            "Certified Students": certified_count,
            "Not Certified Students": not_certified_count,
            "Average Attendance Percentage": avg_attendance,
            "Maximum Attendance Percentage": max_attendance,
            "Minimum Attendance Percentage": min_attendance,
            "Median Attendance Percentage": median_attendance,
            "Certification Percentage": certification_pct
        }

        logger.info("EDA statistics generated.")
        return stats

    def save_summary_to_excel(self, stats: dict, output_path: str) -> None:
        """Saves the summary statistics to an Excel file."""
        df_stats = pd.DataFrame(list(stats.items()), columns=['Metric', 'Value'])
        df_stats.to_excel(output_path, index=False)
        logger.info(f"Summary stats saved to {output_path}")
