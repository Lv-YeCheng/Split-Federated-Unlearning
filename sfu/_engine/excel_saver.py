# excel_saver.py
"""Save three sheets: validation results (Main_Results), test results (Test_Results), and configuration and timing (Configuration)."""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


class ExperimentExcelSaver:
    """Write the experiment workbook."""

    def __init__(self, experiment_config):
        """Initialize the workbook writer with the experiment configuration."""
        self.experiment_config = experiment_config or {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create the output directory.
        dataset_name = self.experiment_config.get('dataset', self.experiment_config.get('data_name', 'experiment'))
        self.output_dir = f"./sfl_results/{dataset_name}"
        os.makedirs(self.output_dir, exist_ok=True)

        # Initialize the row collections.
        self.validation_metrics = []
        self.test_results = []
        self.time_statistics = {}

        # Read the data distribution configuration.
        self.data_distribution = self.experiment_config.get('data_distribution')
        self.forget_class = self.experiment_config.get('forget_class', -1)

        # Number of classes (10 for MNIST and CIFAR-10).
        self.num_classes = int(self.experiment_config.get('num_classes', 10) or 10)

    def _is_valid_value(self, value):
        """Check whether a value read from a workbook is a valid number or string."""
        if value is None:
            return False
        try:
            if pd.isna(value):
                return False
        except (TypeError, ValueError):
            pass
        if isinstance(value, str) and value.strip().lower() in ['', 'nan', 'none', 'null']:
            return False
        return True

    def _to_float_or_none(self, value):
        """Convert to float, returning None on failure."""
        if not self._is_valid_value(value):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _get_first_valid_value(self, data_dict, keys, default=0.0):
        """Return the first valid value found under the given keys."""
        if not isinstance(data_dict, dict):
            return default
        for key in keys:
            if key in data_dict:
                value = data_dict.get(key)
                if self._is_valid_value(value):
                    return value
        return default

    def _normalize_class_accuracy_dict(self, class_accuracies):
        """Normalize class IDs from integer keys, string keys, or serialized JSON."""
        if isinstance(class_accuracies, str):
            try:
                class_accuracies = json.loads(class_accuracies)
            except Exception:
                class_accuracies = {}

        normalized = {}
        if not isinstance(class_accuracies, dict):
            return normalized

        for class_key, class_value in class_accuracies.items():
            try:
                class_idx = int(class_key)
            except (TypeError, ValueError):
                continue
            if not (0 <= class_idx < self.num_classes):
                continue
            float_value = self._to_float_or_none(class_value)
            if float_value is not None:
                normalized[class_idx] = float_value
        return normalized

    def _extract_class_accuracies_from_metric(self, metric_dict):
        """Extract per-class accuracy from training metrics or workbook rows."""
        class_accuracies = {}

        nested_candidates = [
            'Class_Accuracies',
            'class_accuracies',
            'val_class_accuracies',
            'test_class_accuracies',
        ]
        for nested_key in nested_candidates:
            if nested_key in metric_dict:
                class_accuracies.update(self._normalize_class_accuracy_dict(metric_dict.get(nested_key)))

        for class_idx in range(self.num_classes):
            possible_keys = [
                f'Class_{class_idx}_Acc(%)',
                f'Class_{class_idx}(%)',
                f'Class_{class_idx}_Acc',
                f'Class_{class_idx}',
                f'Class_{class_idx}(%)_1',
                f'Class_{class_idx}_Acc(%)_1',
            ]
            value = self._get_first_valid_value(metric_dict, possible_keys, default=None)
            float_value = self._to_float_or_none(value)
            if float_value is not None:
                class_accuracies[class_idx] = float_value

        return class_accuracies

    def _get_other_class_accuracy(self, class_accuracies, fallback_value=None):
        """Average the per-class accuracies excluding the forgotten class."""
        explicit_keys = ['other_class', 'other-class']
        if isinstance(fallback_value, dict):
            for key in explicit_keys:
                if key in fallback_value:
                    value = self._to_float_or_none(fallback_value.get(key))
                    if value is not None:
                        return self._format_value(value, 2)
        elif fallback_value is not None:
            value = self._to_float_or_none(fallback_value)
            if value is not None:
                return self._format_value(value, 2)

        class_accuracies = self._normalize_class_accuracy_dict(class_accuracies)
        if not class_accuracies:
            return None

        included_values = []
        for class_idx, class_acc in class_accuracies.items():
            if self.forget_class is not None and self.forget_class >= 0 and class_idx == self.forget_class:
                continue
            included_values.append(float(class_acc))

        if not included_values:
            included_values = [float(v) for v in class_accuracies.values()]

        if not included_values:
            return None

        return self._format_value(sum(included_values) / len(included_values), 2)

    def add_validation_metric(self, metric_dict):
        """Add validation metrics, including per-class accuracy."""
        formatted_metric = {
            'Model_Type': metric_dict.get('Model_Type', 'Unknown'),
            'Epoch': int(metric_dict.get('Epoch', 0)),
            'Accuracy(%)': self._format_value(metric_dict.get('Accuracy(%)', 0), 2),
            'Loss': self._format_value(metric_dict.get('Loss', 0), 4),
            'MIA_Precision': self._format_value(metric_dict.get('MIA_Precision', 0), 2),
            'MIA_Recall': self._format_value(metric_dict.get('MIA_Recall', 0), 2),
            'Info_Leakage_Risk': self._format_value(metric_dict.get('Info_Leakage_Risk', 0), 2),
            'Output_Entropy': self._format_value(metric_dict.get('Output_Entropy', 0), 2)
        }

        if self.data_distribution != "iid" and 'Forget_Class_Acc(%)' in metric_dict:
            formatted_metric['Forget_Class_Acc(%)'] = self._format_value(metric_dict['Forget_Class_Acc(%)'], 2)

        class_accuracies = self._extract_class_accuracies_from_metric(metric_dict)
        for class_idx in range(self.num_classes):
            formatted_metric[f'Class_{class_idx}(%)'] = self._format_value(class_accuracies.get(class_idx, 0.0), 2)

        other_class_acc = self._get_other_class_accuracy(class_accuracies, metric_dict)
        if other_class_acc is not None:
            formatted_metric['other_class'] = other_class_acc

        self.validation_metrics.append(formatted_metric)
        return formatted_metric

    def load_from_excel(self, excel_path):
        """Reuse Original and Retrained results from an existing workbook."""
        if not os.path.exists(excel_path):
            print(f"Warning: workbook not found: {excel_path}")
            return False

        try:
            print(f"\nLoading results from workbook: {excel_path}")

            main_df = pd.read_excel(excel_path, sheet_name='Main_Results')
            print(f"\nMain_Results columns: {list(main_df.columns)}")

            original_data = main_df[main_df['Model_Type'] == 'Original'].to_dict('records')
            retrained_data = main_df[main_df['Model_Type'] == 'Retrained'].to_dict('records')

            print(f"\nValidation results:")
            print(f"Original rows: {len(original_data)}")
            print(f"Retrained rows: {len(retrained_data)}")

            for record in original_data:
                self._add_validation_record(record, 'Original')
            for record in retrained_data:
                self._add_validation_record(record, 'Retrained')

            print(f"Loaded {len(original_data)} Original validation rows")
            print(f"Loaded {len(retrained_data)} Retrained validation rows")

            test_df = pd.read_excel(excel_path, sheet_name='Test_Results')
            print(f"\nTest_Results columns: {list(test_df.columns)}")

            original_test_data = test_df[test_df['Model_Type'] == 'Original'].to_dict('records')
            retrained_test_data = test_df[test_df['Model_Type'] == 'Retrained'].to_dict('records')

            print(f"\nTest results:")
            print(f"Original test rows: {len(original_test_data)}")
            print(f"Retrained test rows: {len(retrained_test_data)}")

            for record in original_test_data:
                self._add_test_record(record, 'Original')
            for record in retrained_test_data:
                self._add_test_record(record, 'Retrained')

            print(f"Loaded {len(original_test_data)} Original test rows")
            print(f"Loaded {len(retrained_test_data)} Retrained test rows")
            return True

        except Exception as e:
            print(f"Could not load results from the workbook: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _add_validation_record(self, record, model_type):
        """Add a validation row read from Excel."""
        metric_dict = {
            'Model_Type': model_type,
            'Epoch': int(record.get('Epoch', 0)),
            'Accuracy(%)': self._format_value(record.get('Accuracy(%)', 0), 2),
            'Loss': self._format_value(record.get('Loss', 0), 4),
            'MIA_Precision': self._format_value(record.get('MIA_Precision', 0), 2),
            'MIA_Recall': self._format_value(record.get('MIA_Recall', 0), 2),
            'Info_Leakage_Risk': self._format_value(record.get('Info_Leakage_Risk', 0), 2),
            'Output_Entropy': self._format_value(record.get('Output_Entropy', 0), 2),
        }

        if self.data_distribution != "iid":
            forget_keys = ['Forget_Class_Acc(%)', 'Forget_Class_Acc', 'Forget_Acc(%)']
            for key in forget_keys:
                if key in record:
                    metric_dict['Forget_Class_Acc(%)'] = self._format_value(record[key], 2)
                    break

        class_accuracies = {}
        for class_idx in range(self.num_classes):
            possible_keys = [
                f'Class_{class_idx}(%)',
                f'Class_{class_idx}_Acc(%)',
                f'Class_{class_idx}_Acc',
                f'Class_{class_idx}',
                f'Class_{class_idx}(%)_1',
                f'Class_{class_idx}_Acc(%)_1'
            ]
            class_acc = None
            for key in possible_keys:
                if key in record:
                    value = record[key]
                    if pd.notna(value) and value != '' and str(value).strip() != 'nan':
                        try:
                            class_acc = float(value)
                            break
                        except (ValueError, TypeError):
                            continue
            if class_acc is not None:
                class_accuracies[class_idx] = class_acc
                metric_dict[f'Class_{class_idx}(%)'] = self._format_value(class_acc, 2)

        if class_accuracies:
            metric_dict['Class_Accuracies'] = class_accuracies

        other_class_acc = self._get_other_class_accuracy(class_accuracies, record)
        if other_class_acc is not None:
            metric_dict['other_class'] = other_class_acc

        self.validation_metrics.append(metric_dict)

    def _add_test_record(self, record, model_type):
        """Add a test row read from Excel."""
        test_dict = {
            'Model_Type': model_type,
            'Best_Epoch': int(record.get('Best_Epoch', 0)),
        }

        val_acc_keys = ['Val_Accuracy(%)', 'Val_Accuracy', 'Val_Acc(%)', 'Val_Acc']
        test_acc_keys = ['Test_Accuracy(%)', 'Test_Accuracy', 'Test_Acc(%)', 'Test_Acc']
        test_loss_keys = ['Test_Loss', 'Loss']

        val_acc = 0
        for key in val_acc_keys:
            if key in record:
                value = record[key]
                if pd.notna(value) and str(value).strip() != 'nan':
                    try:
                        val_acc = float(value)
                    except (ValueError, TypeError):
                        pass
                break
        test_dict['Val_Accuracy(%)'] = self._format_value(val_acc, 2)

        test_acc = 0
        for key in test_acc_keys:
            if key in record:
                value = record[key]
                if pd.notna(value) and str(value).strip() != 'nan':
                    try:
                        test_acc = float(value)
                    except (ValueError, TypeError):
                        pass
                break
        test_dict['Test_Accuracy(%)'] = self._format_value(test_acc, 2)

        test_loss = 0
        for key in test_loss_keys:
            if key in record:
                value = record[key]
                if pd.notna(value) and str(value).strip() != 'nan':
                    try:
                        test_loss = float(value)
                    except (ValueError, TypeError):
                        pass
                break
        test_dict['Test_Loss'] = self._format_value(test_loss, 4)

        for key in ['MIA_Precision', 'MIA_Recall', 'Info_Leakage_Risk', 'Output_Entropy']:
            if key in record:
                value = record[key]
                if pd.notna(value) and str(value).strip() != 'nan':
                    test_dict[key] = self._format_value(float(value), 2)
            else:
                test_dict[key] = 0.0

        if self.data_distribution != "iid":
            forget_keys = ['Forget_Class_Acc(%)', 'Forget_Class_Acc', 'Forget_Acc(%)']
            for key in forget_keys:
                if key in record:
                    value = record[key]
                    if pd.notna(value) and str(value).strip() != 'nan':
                        test_dict['Forget_Class_Acc(%)'] = self._format_value(float(value), 2)
                    break

        class_accuracies = {}
        for class_idx in range(self.num_classes):
            possible_keys = [
                f'Class_{class_idx}(%)',
                f'Class_{class_idx}_Acc(%)',
                f'Class_{class_idx}_Acc',
                f'Class_{class_idx}',
                f'Class_{class_idx}(%)_1',
                f'Class_{class_idx}_Acc(%)_1'
            ]
            for key in possible_keys:
                if key in record:
                    value = record[key]
                    if pd.notna(value) and value != '' and str(value).strip() != 'nan':
                        try:
                            class_acc = float(value)
                            class_accuracies[class_idx] = class_acc
                            test_dict[f'Class_{class_idx}(%)'] = self._format_value(class_acc, 2)
                            break
                        except (ValueError, TypeError):
                            continue

        if class_accuracies:
            test_dict['Class_Accuracies'] = class_accuracies

        other_class_acc = self._get_other_class_accuracy(class_accuracies, record)
        if other_class_acc is not None:
            test_dict['other_class'] = other_class_acc

        self.test_results.append(test_dict)

    def add_test_result(self, test_dict):
        """Add test results, including per-class accuracy."""
        val_acc = self._get_first_valid_value(
            test_dict,
            ['Val_Accuracy(%)', 'Val_Accuracy', 'Val_Acc(%)', 'Val_Acc'],
            default=0.0
        )
        test_acc = self._get_first_valid_value(
            test_dict,
            ['Test_Accuracy(%)', 'Test_Accuracy', 'Test_Acc(%)', 'Test_Acc'],
            default=0.0
        )
        test_loss = self._get_first_valid_value(
            test_dict,
            ['Test_Loss', 'Loss'],
            default=0.0
        )

        formatted_test = {
            'Model_Type': test_dict.get('Model_Type', 'Unknown'),
            'Best_Epoch': int(self._get_first_valid_value(test_dict, ['Best_Epoch', 'Epoch'], default=0) or 0),
            'Val_Accuracy(%)': self._format_value(val_acc, 2),
            'Test_Accuracy(%)': self._format_value(test_acc, 2),
            'Test_Loss': self._format_value(test_loss, 4),
            'MIA_Precision': self._format_value(test_dict.get('MIA_Precision', 0), 2),
            'MIA_Recall': self._format_value(test_dict.get('MIA_Recall', 0), 2),
            'Info_Leakage_Risk': self._format_value(test_dict.get('Info_Leakage_Risk', 0), 2),
            'Output_Entropy': self._format_value(test_dict.get('Output_Entropy', 0), 2)
        }

        class_accuracies = self._extract_class_accuracies_from_metric(test_dict)
        if not class_accuracies:
            class_accuracies = self._normalize_class_accuracy_dict(test_dict.get('Class_Accuracies', {}))

        if self.data_distribution != "iid":
            forget_acc = self._get_first_valid_value(
                test_dict,
                ['Forget_Class_Acc(%)', 'Forget_Class_Acc', 'Forget_Acc(%)', 'Forget_Acc'],
                default=None
            )
            if forget_acc is None and self.forget_class is not None and self.forget_class >= 0:
                forget_acc = class_accuracies.get(self.forget_class, 0.0)
            formatted_test['Forget_Class_Acc(%)'] = self._format_value(forget_acc if forget_acc is not None else 0.0, 2)

        for class_idx in range(self.num_classes):
            class_acc = class_accuracies.get(class_idx, 0.0)
            formatted_test[f'Class_{class_idx}(%)'] = self._format_value(class_acc, 2)

        other_class_acc = self._get_other_class_accuracy(class_accuracies, test_dict)
        if other_class_acc is not None:
            formatted_test['other_class'] = other_class_acc

        self.test_results.append(formatted_test)
        return formatted_test

    def set_time_statistics(self, time_stats):
        """Accept a duration dictionary, full time logger export, or TimeLogger instance."""
        self.time_statistics = self._normalize_time_statistics(time_stats)

    def _normalize_time_statistics(self, time_stats):
        normalized = {
            'timestamps': {},
            'durations': {},
            'phases': {},
            'summary': {}
        }

        if not time_stats:
            return normalized

        if isinstance(time_stats, dict):
            if any(key in time_stats for key in ['timestamps', 'durations', 'phases', 'summary']):
                normalized['timestamps'] = dict(time_stats.get('timestamps', {}) or {})
                normalized['durations'] = dict(time_stats.get('durations', {}) or {})
                normalized['phases'] = dict(time_stats.get('phases', {}) or {})
                normalized['summary'] = dict(time_stats.get('summary', {}) or {})
            else:
                normalized['durations'] = dict(time_stats)
        else:
            normalized['timestamps'] = dict(getattr(time_stats, 'timestamps', {}) or {})
            normalized['durations'] = dict(getattr(time_stats, 'durations', {}) or {})
            normalized['phases'] = dict(getattr(time_stats, 'phases', {}) or {})
            if hasattr(time_stats, 'export_data'):
                exported = time_stats.export_data()
                normalized['timestamps'] = dict(exported.get('timestamps', normalized['timestamps']) or {})
                normalized['durations'] = dict(exported.get('durations', normalized['durations']) or {})
                normalized['phases'] = dict(exported.get('phases', normalized['phases']) or {})
                normalized['summary'] = dict(exported.get('summary', {}) or {})

        if not normalized['summary']:
            normalized['summary'] = self._build_time_summary(normalized['durations'])

        return normalized

    def _build_time_summary(self, durations):
        durations = dict(durations or {})
        summary = {}
        if not durations:
            return summary

        total = 0.0
        for key, value in durations.items():
            try:
                if key != 'total_experiment':
                    total += float(value)
            except (ValueError, TypeError):
                pass

        if 'total_experiment' in durations:
            try:
                total = float(durations['total_experiment'])
            except (ValueError, TypeError):
                pass

        summary['total_experiment_time_seconds'] = round(total, 4)
        summary['total_experiment_time_minutes'] = round(total / 60.0, 4) if total else 0.0
        summary['total_experiment_time_hours'] = round(total / 3600.0, 4) if total else 0.0

        duration_items = []
        for key, value in durations.items():
            if key == 'total_experiment':
                continue
            try:
                duration_items.append((key, float(value)))
            except (ValueError, TypeError):
                continue

        if duration_items:
            longest = max(duration_items, key=lambda item: item[1])
            shortest = min(duration_items, key=lambda item: item[1])
            summary['longest_phase_name'] = longest[0]
            summary['longest_phase_seconds'] = round(longest[1], 4)
            summary['shortest_phase_name'] = shortest[0]
            summary['shortest_phase_seconds'] = round(shortest[1], 4)

        return summary

    def save_to_excel(self, filename=None):
        """Save the three workbook sheets."""
        if filename is None:
            filename = f"sfl_experiment_{self.timestamp}.xlsx"

        filepath = os.path.join(self.output_dir, filename)

        print(f"\nSaving workbook: {filepath}")
        print(f"Validation rows: {len(self.validation_metrics)}")
        print(f"Test rows: {len(self.test_results)}")

        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            self._create_main_results_sheet(writer)
            self._create_test_results_sheet(writer)
            self._create_configuration_sheet(writer)

        print(f"Saved workbook: {filepath}")
        print("Sheets: Main_Results, Test_Results, Configuration")
        return filepath

    def _format_value(self, value, decimals=2):
        """Format a number using the given decimal precision."""
        if value is None:
            return 0.0
        try:
            if isinstance(value, (int, float, np.integer, np.floating)):
                if pd.isna(value):
                    return 0.0
                return round(float(value), decimals)
            return value
        except (ValueError, TypeError):
            return value

    def _serialize_value(self, value):
        """Serialize a configuration value for Excel."""
        if value is None:
            return 'None'
        if isinstance(value, (str, int, float, bool, np.integer, np.floating)):
            return str(value)
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(value, (list, tuple, set)):
            return json.dumps(list(value), ensure_ascii=False)
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, default=str)
        return str(value)

    def _flatten_items(self, data, prefix=''):
        """Flatten a nested configuration into (parameter, value, type) rows."""
        rows = []
        if isinstance(data, dict):
            for key, value in data.items():
                new_prefix = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(value, dict):
                    rows.extend(self._flatten_items(value, new_prefix))
                else:
                    rows.append({
                        'Parameter': new_prefix,
                        'Value': self._serialize_value(value),
                        'Type': type(value).__name__ if value is not None else 'None'
                    })
        else:
            rows.append({
                'Parameter': prefix or 'value',
                'Value': self._serialize_value(data),
                'Type': type(data).__name__ if data is not None else 'None'
            })
        return rows

    def _create_main_results_sheet(self, writer):
        """Write the validation sheet, including per-class accuracy."""
        if not self.validation_metrics:
            print("Warning: no validation results")
            return

        main_df = pd.DataFrame(self.validation_metrics)

        if 'other-class' in main_df.columns and 'other_class' not in main_df.columns:
            main_df = main_df.rename(columns={'other-class': 'other_class'})
        elif 'other-class' in main_df.columns and 'other_class' in main_df.columns:
            main_df = main_df.drop(columns=['other-class'])

        model_order = ['Original', 'Retrained', 'Unlearned']
        main_df['Model_Order'] = main_df['Model_Type'].apply(
            lambda x: model_order.index(x) if x in model_order else len(model_order))
        main_df = main_df.sort_values(['Model_Order', 'Epoch'])
        main_df = main_df.drop(['Model_Order'], axis=1)

        base_columns = ['Model_Type', 'Epoch', 'Accuracy(%)', 'Loss',
                        'MIA_Precision', 'MIA_Recall',
                        'Info_Leakage_Risk', 'Output_Entropy']
        if self.data_distribution != "iid":
            base_columns.append('Forget_Class_Acc(%)')
        class_columns = [f'Class_{i}(%)' for i in range(self.num_classes)]
        trailing_columns = ['other_class']

        all_columns = base_columns + class_columns + trailing_columns
        existing_columns = [col for col in all_columns if col in main_df.columns]
        main_df = main_df[existing_columns]
        main_df.to_excel(writer, sheet_name='Main_Results', index=False)
        print(f"Wrote {len(main_df)} validation rows")

    def _create_test_results_sheet(self, writer):
        """Write the test sheet, including per-class accuracy."""
        if not self.test_results:
            print("Warning: no test results")
            return

        test_df = pd.DataFrame(self.test_results)

        if 'other-class' in test_df.columns and 'other_class' not in test_df.columns:
            test_df = test_df.rename(columns={'other-class': 'other_class'})
        elif 'other-class' in test_df.columns and 'other_class' in test_df.columns:
            test_df = test_df.drop(columns=['other-class'])

        model_order = ['Original', 'Retrained', 'Unlearned']
        test_df['Model_Order'] = test_df['Model_Type'].apply(
            lambda x: model_order.index(x) if x in model_order else len(model_order))
        test_df = test_df.sort_values(['Model_Order'])
        test_df = test_df.drop(['Model_Order'], axis=1)

        base_columns = ['Model_Type', 'Best_Epoch',
                        'Val_Accuracy(%)', 'Test_Accuracy(%)', 'Test_Loss',
                        'MIA_Precision', 'MIA_Recall',
                        'Info_Leakage_Risk', 'Output_Entropy']
        if self.data_distribution != "iid":
            base_columns.append('Forget_Class_Acc(%)')
        class_columns = [f'Class_{i}(%)' for i in range(self.num_classes)]
        trailing_columns = ['other_class']
        all_columns = base_columns + class_columns + trailing_columns
        existing_columns = [col for col in all_columns if col in test_df.columns]
        test_df = test_df[existing_columns]
        test_df.to_excel(writer, sheet_name='Test_Results', index=False)
        print(f"Wrote {len(test_df)} test rows")

    def _create_configuration_sheet(self, writer):
        """Write the configuration and stage timings."""
        config_rows = []

        if self.experiment_config:
            for item in self._flatten_items(self.experiment_config):
                item['Section'] = 'CONFIG'
                item['Description'] = 'Experiment configuration'
                config_rows.append(item)

        normalized_time_stats = self._normalize_time_statistics(self.time_statistics)

        durations = normalized_time_stats.get('durations', {}) or {}
        for name, duration in durations.items():
            config_rows.append({
                'Section': 'TIME_DURATION',
                'Parameter': name,
                'Value': self._serialize_value(self._format_value(duration, 4)),
                'Type': type(duration).__name__ if duration is not None else 'None',
                'Description': 'Training-stage durations (seconds)'
            })

        phases = normalized_time_stats.get('phases', {}) or {}
        for phase_name, phase_info in phases.items():
            if not isinstance(phase_info, dict):
                config_rows.append({
                    'Section': 'TIME_PHASE',
                    'Parameter': phase_name,
                    'Value': self._serialize_value(phase_info),
                    'Type': type(phase_info).__name__,
                    'Description': 'Stage details'
                })
                continue
            for field in ['start', 'end', 'duration']:
                if field in phase_info:
                    value = phase_info[field]
                    if field == 'duration':
                        value = self._format_value(value, 4)
                    config_rows.append({
                        'Section': 'TIME_PHASE',
                        'Parameter': f'{phase_name}.{field}',
                        'Value': self._serialize_value(value),
                        'Type': type(phase_info[field]).__name__ if phase_info[field] is not None else 'None',
                        'Description': 'Stage start, end, and elapsed times'
                    })

        timestamps = normalized_time_stats.get('timestamps', {}) or {}
        for name, value in timestamps.items():
            config_rows.append({
                'Section': 'TIME_TIMESTAMP',
                'Parameter': name,
                'Value': self._serialize_value(value),
                'Type': type(value).__name__ if value is not None else 'None',
                'Description': 'Timestamps'
            })

        summary = normalized_time_stats.get('summary', {}) or {}
        for name, value in summary.items():
            config_rows.append({
                'Section': 'TIME_SUMMARY',
                'Parameter': name,
                'Value': self._serialize_value(value),
                'Type': type(value).__name__ if value is not None else 'None',
                'Description': 'Timing summary'
            })

        if not config_rows:
            print("Warning: no configuration or timing data")
            return

        config_df = pd.DataFrame(config_rows, columns=['Section', 'Parameter', 'Value', 'Type', 'Description'])
        section_order = {
            'CONFIG': 0,
            'TIME_DURATION': 1,
            'TIME_PHASE': 2,
            'TIME_TIMESTAMP': 3,
            'TIME_SUMMARY': 4,
        }
        config_df['Section_Order'] = config_df['Section'].map(lambda x: section_order.get(x, 99))
        config_df = config_df.sort_values(['Section_Order', 'Parameter']).drop(columns=['Section_Order'])
        config_df.to_excel(writer, sheet_name='Configuration', index=False)
        print(f"Wrote {len(config_df)} configuration and timing rows")
