# excel_reuse_manager.py
import os
from typing import Dict, List

import pandas as pd


class ExcelReuseManager:
    """Cache metrics reused from a previous Excel report."""

    def __init__(self):
        self.first_excel_file = None
        self.cached_data = {}

    def set_first_experiment_file(self, excel_path: str):
        """Set the path to the first experiment workbook."""
        if os.path.exists(excel_path):
            self.first_excel_file = excel_path
            print(f"Set the first experiment workbook: {excel_path}")
        else:
            print(f"Warning: workbook not found: {excel_path}")

    def has_cached_data(self) -> bool:
        """Check whether workbook metrics are cached."""
        return self.first_excel_file is not None and os.path.exists(self.first_excel_file)

    def load_cached_data(self, data_distribution: str = 'iid') -> Dict:
        """Load data from the cached workbook."""
        if not self.has_cached_data():
            return {}

        try:
            print(f"\nLoading metrics from workbook: {self.first_excel_file}")

            data = {
                'validation_metrics': [],
                'test_results': []
            }

            main_df = pd.read_excel(self.first_excel_file, sheet_name='Main_Results')
            for model_type in ['Original', 'Retrained']:
                model_data = main_df[main_df['Model_Type'] == model_type]
                for _, row in model_data.iterrows():
                    data['validation_metrics'].append(row.to_dict())

            test_df = pd.read_excel(self.first_excel_file, sheet_name='Test_Results')
            for model_type in ['Original', 'Retrained']:
                model_data = test_df[test_df['Model_Type'] == model_type]
                for _, row in model_data.iterrows():
                    data['test_results'].append(row.to_dict())

            print(f"Loaded {len(data['validation_metrics'])} validation rows")
            print(f"Loaded {len(data['test_results'])} test rows")

            config_df = pd.read_excel(self.first_excel_file, sheet_name='Configuration')
            config_data = {}
            if {'Parameter', 'Value'}.issubset(config_df.columns):
                has_section = 'Section' in config_df.columns
                for _, row in config_df.iterrows():
                    param = row.get('Parameter')
                    value = row.get('Value')
                    if pd.isna(param):
                        continue
                    param = str(param).strip()
                    if not param:
                        continue
                    if has_section:
                        section = row.get('Section')
                        if pd.notna(section) and str(section).strip() and str(section).strip() != 'CONFIG':
                            key = f"{str(section).strip()}.{param}"
                        else:
                            key = param
                    else:
                        key = param
                    config_data[key] = value
            else:
                for _, row in config_df.iterrows():
                    if len(row) >= 2:
                        config_data[str(row.iloc[0])] = row.iloc[1]

            data['config'] = config_data
            data['data_distribution'] = data_distribution
            self.cached_data = data
            return data

        except Exception as e:
            print(f"Could not load cached metrics: {e}")
            return {}

    def get_cached_validation_metrics(self) -> List[Dict]:
        return self.cached_data.get('validation_metrics', [])

    def get_cached_test_results(self) -> List[Dict]:
        return self.cached_data.get('test_results', [])

    def clear_cache(self):
        self.first_excel_file = None
        self.cached_data = {}
        print("Cleared the workbook metrics cache")


excel_reuse_manager = ExcelReuseManager()
