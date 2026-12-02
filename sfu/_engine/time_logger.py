# time_logger.py
import json
import os
import time
from datetime import datetime


class TimeLogger:
    """Record training and experiment stage durations."""

    def __init__(self, experiment_name, log_dir="./time_logs"):
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        self.start_time = time.time()
        self.timestamps = {}
        self.durations = {}
        self.phases = {}

        os.makedirs(log_dir, exist_ok=True)
        self.timestamps['experiment_start'] = self.start_time
        self.timestamps['experiment_start_human'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def start_phase(self, phase_name):
        self.phases[phase_name] = {
            'start': time.time(),
            'end': None,
            'duration': None
        }
        print(f"[TimeLogger] Phase '{phase_name}' started at {time.strftime('%H:%M:%S')}")

    def end_phase(self, phase_name):
        if phase_name in self.phases:
            end_time = time.time()
            self.phases[phase_name]['end'] = end_time
            duration = end_time - self.phases[phase_name]['start']
            self.phases[phase_name]['duration'] = duration
            self.durations[phase_name] = duration
            print(f"[TimeLogger] Phase '{phase_name}' ended. Duration: {duration:.2f} seconds")
            return duration
        print(f"[TimeLogger] Warning: Phase '{phase_name}' was not started")
        return 0

    def record_duration(self, name, duration):
        self.durations[name] = duration

    def get_total_duration(self):
        total = sum(v for k, v in self.durations.items() if k != 'total_experiment')
        self.durations['total_experiment'] = total
        return total

    def export_data(self):
        """Export timing statistics for Excel or JSON."""
        total = self.get_total_duration()
        return {
            'experiment_name': self.experiment_name,
            'timestamps': dict(self.timestamps),
            'durations': {k: round(v, 4) for k, v in self.durations.items()},
            'phases': {
                k: {
                    'start': datetime.fromtimestamp(v['start']).strftime("%Y-%m-%d %H:%M:%S") if v['start'] else None,
                    'end': datetime.fromtimestamp(v['end']).strftime("%Y-%m-%d %H:%M:%S") if v['end'] else None,
                    'duration': round(v['duration'], 4) if v['duration'] is not None else None
                }
                for k, v in self.phases.items()
            },
            'summary': {
                'total_experiment_time_seconds': round(total, 4),
                'total_experiment_time_minutes': round(total / 60, 4) if total else 0.0,
                'total_experiment_time_hours': round(total / 3600, 4) if total else 0.0,
                'phases_count': len(self.phases),
            }
        }

    def save_to_file(self, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"time_log_{self.experiment_name}_{timestamp}.json"

        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.export_data(), f, indent=2, ensure_ascii=False)

        print(f"[TimeLogger] Time log saved to: {filepath}")
        return filepath

    def print_summary(self):
        total = self.get_total_duration()
        print("\n" + "=" * 60)
        print("TIME LOG SUMMARY")
        print("=" * 60)
        print(f"Experiment: {self.experiment_name}")
        print(f"Total Time: {total:.2f} seconds ({total / 60:.2f} minutes)")
        print("\nPhase Breakdown:")
        print("-" * 60)
        for phase, duration in sorted(self.durations.items(), key=lambda x: x[1], reverse=True):
            if phase != 'total_experiment':
                percentage = (duration / total) * 100 if total > 0 else 0
                print(f"  {phase:30s}: {duration:8.2f}s ({percentage:5.1f}%)")
        print("=" * 60)
