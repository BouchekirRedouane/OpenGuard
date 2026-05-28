from .....utils.logging import OpenGuardLogger
from ...utils import show_spinner 
from .intent_types import  Intent
from .intent_risk_computation import RiskEngine 
from .intent_extractor import IntentExtractor 
from .intent_normalizer import IntentNormalizer

class IntentPipeline:
    """Orchestrates the intent extraction and normalization pipeline"""

    def __init__(self, extractor: IntentExtractor):
        self.extractor = extractor
        self.logger = OpenGuardLogger.get_logger()

    @show_spinner("Intent extraction and normalization...")
    def run(self, user_text: str) -> Intent:
        """Run the complete intent extraction pipeline"""
        try:
            # Step 1: Extract candidate intent
            candidate = self.extractor.extract(user_text)
            print(f"Extracted candidate: {candidate}")
            
            # Step 2: Normalize to valid intent
            normalized = IntentNormalizer.normalize(candidate, user_text)
            

            # Step 3: Compute intent risk
            risk = RiskEngine.compute(
                normalized["domain"],
                normalized["highest_risk_action"],
                normalized["target"],
                normalized["constraints"],
            )
            
            # Step 4: Create final intent
            intent = Intent(
                user_request=user_text, 
                domain=normalized["domain"],
                actions=normalized["actions"],
                highest_risk_action=normalized["highest_risk_action"], 
                target=normalized["target"],
                constraints=normalized["constraints"],
                risk_level=risk,
            )
            return intent
            
        except ValueError as e:
            self.logger.error(
                f"Intent extraction failed: {e}",
                extra={"module_tag": "AGENTGUARD-IntentPipeline"}
            )
            raise 
        except Exception as e:
            self.logger.error(
                f"Intent extraction failed: {e}",
                extra={"module_tag": "AGENTGUARD-IntentPipeline"}
            )
            raise ValueError(f"Intent pipeline failed: {e}") from e