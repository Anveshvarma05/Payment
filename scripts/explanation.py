import shap
import pandas as pd


class RealTimeExplainer:
    """Provides human-readable explanations for fraud predictions using SHAP."""

    def __init__(self, model, preprocessor, feature_names):

        self.explainer = shap.TreeExplainer(model)
        self.preprocessor = preprocessor
        self.feature_names = feature_names

        print("✅ SHAP Explainer Initialized")


    def convert_to_reason(self, feature):

        reason_map = {

            "amount": "Large transaction amount",

            "initiator_balance_change":
                "Sender balance drained after transaction",

            "recipient_balance_change":
                "Receiver balance suddenly increased",

            "oldbalanceOrg":
                "Unusual sender balance pattern",

            "newbalanceOrig":
                "Sender account emptied",

            "oldbalanceDest":
                "Receiver account had low previous balance",

            "newbalanceDest":
                "Receiver balance increased significantly",

            "type_TRANSFER":
                "Transfer transaction (high fraud risk)",

            "type_CASH_OUT":
                "Cash-out transaction (common fraud pattern)",

            "type_PAYMENT":
                "Payment transaction",

            "type_DEBIT":
                "Debit transaction",

            "type_CASH_IN":
                "Cash-in transaction"

        }

        return reason_map.get(feature, feature)


    def explain_prediction(self, transaction_instance):

        try:

            transformed_instance = self.preprocessor.transform(transaction_instance)

            # get real feature names from preprocessor
            num_features = self.preprocessor.named_transformers_['num'].feature_names_in_
            cat_features = self.preprocessor.named_transformers_['cat'].get_feature_names_out()

            feature_names = list(num_features) + list(cat_features)

            shap_values = self.explainer.shap_values(transformed_instance)

            shap_df = pd.DataFrame(
                shap_values,
                columns=feature_names
            )

            # top 3 important features
            top_features = shap_df.iloc[0].abs().sort_values(ascending=False).head(3)

            explanation = []

            for feature in top_features.index:

                reason = self.convert_to_reason(feature)

                explanation.append(reason)

            return explanation

        except Exception as e:

            return [f"Explanation error: {str(e)}"]