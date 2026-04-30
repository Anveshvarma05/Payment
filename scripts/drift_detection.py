from scipy.stats import ks_2samp
import pandas as pd


class DataDriftDetector:

    def __init__(self, reference_df, p_value_threshold=0.05):

        # ensure numeric reference data
        self.reference_df = reference_df.apply(pd.to_numeric, errors="coerce")

        self.p_value_threshold = p_value_threshold

        print("Drift detector initialized with multi-feature monitoring")


    def check_drift(self, new_data_df):

        # convert new data to numeric
        new_data_df = new_data_df.apply(pd.to_numeric, errors="coerce")

        drift_results = {}

        drift_count = 0

        for column in self.reference_df.columns:

            ref_data = self.reference_df[column].dropna()
            new_data = new_data_df[column].dropna()

            ks_stat, p_value = ks_2samp(ref_data, new_data)

            drift = p_value < self.p_value_threshold

            drift_results[column] = {
                "ks_stat": ks_stat,
                "p_value": p_value,
                "drift": drift
            }

            if drift:
                drift_count += 1

        overall_drift = drift_count >= 2

        return overall_drift, drift_results