import os
import sys
import pandas as pd
from src.utils import setup_logging, ensure_directories, get_logger
from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.attendance_builder import AttendanceBuilder
from src.eda import EDA
from src.visualization import Visualizer
from src.machine_learning import MachineLearning

def main():
    # 1. Initialization
    setup_logging()
    logger = get_logger("Main")

    ensure_directories([
        "data",
        "outputs/plots",
        "outputs/reports",
        "outputs/excel",
        "models"
    ])

    logger.info("Starting Attendance Certification System")

    try:
        # 2. Data Collection
        loader = DataLoader("data")
        raw_sessions = loader.load_all_sessions()

        if not raw_sessions:
            logger.error("No session files found. Please check the data/ directory.")
            return

        # 3. Preprocessing
        preprocessor = Preprocessor()
        processed_sessions = []
        for session_id, df in raw_sessions:
            clean_df = preprocessor.preprocess_session(df)
            processed_sessions.append((session_id, clean_df))

        # 4. Attendance Matrix Building
        builder = AttendanceBuilder()
        matrix_df = builder.build_matrix(processed_sessions)
        final_df = builder.calculate_certification(matrix_df)

        # Save Excel outputs
        final_df.to_excel("outputs/excel/attendance_matrix.xlsx", index=False)

        certified_students = final_df[final_df['Certification_Status'] == 'Certified']
        certified_students.to_excel("outputs/excel/certified_students.xlsx", index=False)

        uncertified_students = final_df[final_df['Certification_Status'] == 'Not Certified']
        uncertified_students.to_excel("outputs/excel/uncertified_students.xlsx", index=False)

        # 5. EDA
        eda_engine = EDA(final_df)
        stats = eda_engine.generate_summary_stats()
        eda_engine.save_summary_to_excel(stats, "outputs/excel/project_summary.xlsx")

        # 6. Visualization
        visualizer = Visualizer(final_df, "outputs/plots")
        visualizer.generate_all_plots()

        # 7. Machine Learning
        ml_engine = MachineLearning(final_df, "outputs/plots")
        ml_results = ml_engine.run_training()
        ml_engine.save_comparison("outputs/excel/model_comparison.xlsx")

        # 8. Final Console Report
        best_model_metrics = ml_results[ml_results['Model'] == ml_engine.best_model_name].iloc[0]

        print("\n" + "="*50)
        print("         ATTENDANCE CERTIFICATION SYSTEM")
        print("="*50)
        print(f"Total Students:                {stats['Total Students']}")
        print(f"Certified Students:            {stats['Certified Students']}")
        print(f"Not Certified Students:        {stats['Not Certified Students']}")
        print(f"Certification Percentage:      {stats['Certification Percentage']:.2f}%")
        print(f"Average Attendance Percentage: {stats['Average Attendance Percentage']:.2f}%")
        print("-"*50)
        print(f"Best Model:                    {ml_engine.best_model_name}")
        print(f"Best Model Accuracy:           {best_model_metrics['Accuracy']:.4f}")
        print(f"Best Model Precision:          {best_model_metrics['Precision']:.4f}")
        print(f"Best Model Recall:             {best_model_metrics['Recall']:.4f}")
        print(f"Best Model F1 Score:           {best_model_metrics['F1 Score']:.4f}")
        print(f"Best Model ROC-AUC:            {best_model_metrics['ROC-AUC']:.4f}")
        print("="*50 + "\n")

        logger.info("Project execution completed successfully.")

    except Exception as e:
        logger.exception(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
