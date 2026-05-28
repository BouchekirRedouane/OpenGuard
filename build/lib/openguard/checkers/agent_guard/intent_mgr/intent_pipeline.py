from ....utils.logging import OpenGuardLogger
from ..utils import show_spinner 
from .intent import  Intent
from .intent_risk_computation import IntentRiskComputation 
from .intent_extractor import IntentExtractor 
from .intent_normalizer import IntentNormalizer

class IntentPipeline:
    """Orchestrates the intent extraction and normalization pipeline"""
    def __init__(self, extractor: IntentExtractor):
        self.extractor = extractor
        self.logger = OpenGuardLogger.get_logger()



    @show_spinner("Intent extraction and normalization...")
    def run(self, user_request: str) -> Intent:
        """Run the complete intent extraction pipeline"""
        try:
            # Step 1: Extract candidate intent
            candidateIntent = self.extractor.extract(user_request)

            # Step 2: Normalize to valid intent
            intentNormalized = IntentNormalizer.normalize(candidateIntent, user_request)
            

            # Step 3: Compute intent risk
            risk = IntentRiskComputation.compute(
                intentNormalized["domain"],
                intentNormalized["highest_risk_action"],
                intentNormalized["target"],
                intentNormalized["constraints"],
            )
            
            # Step 4: Create final intent
            intent = Intent(
                user_request=user_request, 
                domain=intentNormalized["domain"],
                actions=intentNormalized["actions"],
                highest_risk_action=intentNormalized["highest_risk_action"], 
                target=intentNormalized["target"],
                constraints=intentNormalized["constraints"],
                risk_level=risk,
            )
            return intent
            
        except ValueError as e:
            self.logger.error(
                f"Intent extraction failed: {e}",
                extra={"module_tag": "AGENTGUARD-IntentPipeline"}
            )
            raise ValueError(f"Intent pipeline failed: {e}") from e
        except Exception as e:
            self.logger.error(
                f"Intent extraction failed: {e}",
                extra={"module_tag": "AGENTGUARD-IntentPipeline"}
            )
            raise ValueError(f"Intent pipeline failed: {e}") from e