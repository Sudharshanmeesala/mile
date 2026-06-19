import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.utils import get_logger

logger = get_logger(__name__)

class Visualizer:
    """Class responsible for generating project visualizations."""

    def __init__(self, attendance_df: pd.DataFrame, output_dir: str):
        self.df = attendance_df
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        # Set aesthetic parameters for Seaborn
        sns.set_theme(style="whitegrid")

    def plot_certification_status(self) -> str:
        """Plot 1: Certified vs Not Certified (Bar Chart)"""
        plt.figure(figsize=(8, 6))
        sns.countplot(x='Certification_Status', data=self.df, hue='Certification_Status', palette='viridis', legend=False)
        plt.title('Certified vs Not Certified Students')
        plt.xlabel('Certification Status')
        plt.ylabel('Count')

        path = os.path.join(self.output_dir, 'certification_status_bar.png')
        plt.savefig(path)
        plt.close()
        return path

    def plot_attendance_distribution(self) -> str:
        """Plot 2: Attendance Percentage Distribution (Histogram)"""
        plt.figure(figsize=(10, 6))
        sns.histplot(self.df['Attendance_Percentage'], bins=20, color='skyblue', edgecolor='black')
        plt.title('Distribution of Attendance Percentage')
        plt.xlabel('Attendance Percentage')
        plt.ylabel('Frequency')

        path = os.path.join(self.output_dir, 'attendance_dist_hist.png')
        plt.savefig(path)
        plt.close()
        return path

    def plot_attendance_kde(self) -> str:
        """Plot 3: Attendance Percentage Distribution (KDE Plot)"""
        plt.figure(figsize=(10, 6))
        sns.kdeplot(self.df['Attendance_Percentage'], fill=True, color='purple')
        plt.title('KDE of Attendance Percentage')
        plt.xlabel('Attendance Percentage')
        plt.ylabel('Density')

        path = os.path.join(self.output_dir, 'attendance_dist_kde.png')
        plt.savefig(path)
        plt.close()
        return path

    def plot_scatter_attendance(self) -> str:
        """Plot 4: Scatter Plot (Student Index vs Attendance Percentage)"""
        plt.figure(figsize=(12, 7))
        # Create a student index for the x-axis
        plot_df = self.df.reset_index().rename(columns={'index': 'Student_Index'})

        sns.scatterplot(
            x='Student_Index',
            y='Attendance_Percentage',
            hue='Certification_Status',
            palette={'Certified': 'green', 'Not Certified': 'red'},
            data=plot_df
        )
        plt.axhline(y=80, color='blue', linestyle='--', label='80% Threshold')
        plt.title('Student Attendance Distribution')
        plt.xlabel('Student Index')
        plt.ylabel('Attendance Percentage')
        plt.legend()

        path = os.path.join(self.output_dir, 'attendance_scatter.png')
        plt.savefig(path)
        plt.close()
        return path

    def plot_attendance_boxplot(self) -> str:
        """Plot 5: Box Plot (Attendance Percentage)"""
        plt.figure(figsize=(8, 6))
        sns.boxplot(y=self.df['Attendance_Percentage'], color='orange')
        plt.title('Box Plot of Attendance Percentage')
        plt.ylabel('Attendance Percentage')

        path = os.path.join(self.output_dir, 'attendance_boxplot.png')
        plt.savefig(path)
        plt.close()
        return path

    def plot_correlation_heatmap(self) -> str:
        """Plot 6: Correlation Heatmap (Sessions S1-S40)"""
        session_cols = [f"S{i}" for i in range(1, 41)]
        corr_matrix = self.df[session_cols].corr()

        plt.figure(figsize=(16, 12))
        sns.heatmap(corr_matrix, cmap='coolwarm', annot=False)
        plt.title('Correlation Heatmap of Sessions S1-S40')

        path = os.path.join(self.output_dir, 'sessions_correlation_heatmap.png')
        plt.savefig(path)
        plt.close()
        return path

    def generate_all_plots(self) -> None:
        """Generates and saves all requested plots."""
        self.plot_certification_status()
        self.plot_attendance_distribution()
        self.plot_attendance_kde()
        self.plot_scatter_attendance()
        self.plot_attendance_boxplot()
        self.plot_correlation_heatmap()
        logger.info(f"All plots generated and saved to {self.output_dir}")
